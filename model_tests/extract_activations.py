"""
Extract activations from Qwen3-0.6B in thinking and non-thinking modes.

APPROACH: Single-Point Capture (Pre-Generation)

We capture the hidden state activation IMMEDIATELY AFTER the model processes
the prompt but BEFORE it generates any tokens. This captures:

- For think mode: The state after processing prompt + think instruction,
  right before generating the first token of <think>
  
- For no-think mode: The state after processing prompt + no-think instruction,
  right before generating the first token of the answer

This is the purest representation of "thinking mode state" vs "non-thinking mode state"
because it captures the model's INTENT before any actual generation happens.

No generation is needed for extraction - just forward passes on the prompts.
"""
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from tqdm import tqdm
import json

from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ExperimentConfig, DEFAULT_CONFIG


@dataclass
class ActivationCapture:
    """Container for captured activations"""
    thinking_activations: Dict[int, List[torch.Tensor]]  # layer -> list of activations
    nothinking_activations: Dict[int, List[torch.Tensor]]
    prompts: List[str]
    # Store formatted prompts for reference
    thinking_formatted_prompts: List[str] = None
    nothinking_formatted_prompts: List[str] = None
    
    
class ActivationExtractor:
    """
    Extract pre-generation activations from Qwen3 model.
    
    Captures the hidden state right before the model generates its first token,
    which represents the model's "intent" or "mode" for the upcoming generation.
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.hooks = []
        self.captured_activations = {}
        
    def load_model(self):
        """Load the model and tokenizer"""
        print(f"Loading model: {self.config.model.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model.model_name,
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model.model_name,
            torch_dtype=torch.float16,
            device_map=self.config.device,
            trust_remote_code=True,
            output_hidden_states=True  # Need this to get hidden states
        )
        self.model.eval()
        
        self.num_layers = self.model.config.num_hidden_layers
        print(f"Model loaded. Number of layers: {self.num_layers}")
        
    def _format_prompt(self, question: str, enable_thinking: bool) -> str:
        """Format a question using the chat template"""
        messages = [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking
        )
    
    def extract_pregeneration_activations(
        self, 
        prompt: str, 
        enable_thinking: bool,
        layers: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, torch.Tensor], str]:
        """
        Extract the activation state RIGHT BEFORE generation begins.
        
        This is the hidden state of the last prompt token, which represents
        the model's "mode" or "intent" for generation.
        
        Args:
            prompt: The question to answer
            enable_thinking: Whether to enable thinking mode
            layers: Which layers to capture (None = all)
            
        Returns:
            Tuple of (activations dict by layer, formatted prompt)
        """
        if self.model is None:
            self.load_model()
        
        if layers is None:
            layers = list(range(self.num_layers))
        
        # Format the prompt with the appropriate mode
        formatted_prompt = self._format_prompt(prompt, enable_thinking)
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.config.device)
        
        # Forward pass (no generation, just process the prompt)
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
        
        # Extract activations from each requested layer
        # hidden_states is a tuple of (embedding_output, layer1_output, layer2_output, ...)
        # So hidden_states[i+1] is the output of layer i
        result_activations = {}
        
        for layer_idx in layers:
            # Get the hidden state from this layer
            # hidden_states has shape (num_layers+1,) where index 0 is embeddings
            # Each element has shape [batch, seq_len, hidden_dim]
            layer_hidden_state = outputs.hidden_states[layer_idx + 1]
            
            # Get the LAST token's activation (the pre-generation state)
            # This is the state right before the model generates its first token
            last_token_activation = layer_hidden_state[:, -1, :].squeeze(0).cpu()
            
            result_activations[layer_idx] = last_token_activation
        
        return result_activations, formatted_prompt
    
    def extract_all_activations(
        self,
        prompts: List[str],
        layers: Optional[List[int]] = None,
    ) -> ActivationCapture:
        """
        Extract pre-generation activations for all prompts in both modes.
        
        This is FAST because we don't generate any tokens - just forward passes.
        """
        if self.model is None:
            self.load_model()
        
        if layers is None:
            layers = list(range(self.num_layers))
            
        thinking_activations = {i: [] for i in layers}
        nothinking_activations = {i: [] for i in layers}
        thinking_formatted = []
        nothinking_formatted = []
        
        print(f"\nExtracting PRE-GENERATION activations:")
        print(f"  - Capturing hidden state of last prompt token")
        print(f"  - This is the model's 'intent' before generating")
        print(f"  - No generation needed (fast!)\n")
        
        for prompt in tqdm(prompts, desc="Extracting activations"):
            # Thinking mode
            acts, formatted = self.extract_pregeneration_activations(
                prompt, 
                enable_thinking=True,
                layers=layers,
            )
            for layer_idx, activation in acts.items():
                thinking_activations[layer_idx].append(activation)
            thinking_formatted.append(formatted)
            
            # Non-thinking mode
            acts, formatted = self.extract_pregeneration_activations(
                prompt, 
                enable_thinking=False,
                layers=layers,
            )
            for layer_idx, activation in acts.items():
                nothinking_activations[layer_idx].append(activation)
            nothinking_formatted.append(formatted)
        
        return ActivationCapture(
            thinking_activations=thinking_activations,
            nothinking_activations=nothinking_activations,
            prompts=prompts,
            thinking_formatted_prompts=thinking_formatted,
            nothinking_formatted_prompts=nothinking_formatted
        )
    
    def save_activations(self, capture: ActivationCapture, filename: str):
        """Save captured activations to disk"""
        output_path = self.config.extraction.output_dir / filename
        
        data = {
            "thinking": {
                str(k): torch.stack(v).numpy() if isinstance(v[0], torch.Tensor) else np.array(v)
                for k, v in capture.thinking_activations.items()
            },
            "nothinking": {
                str(k): torch.stack(v).numpy() if isinstance(v[0], torch.Tensor) else np.array(v)
                for k, v in capture.nothinking_activations.items()
            },
            "prompts": capture.prompts,
        }
        
        np.savez_compressed(output_path, **{
            "thinking": json.dumps({k: v.tolist() for k, v in data["thinking"].items()}),
            "nothinking": json.dumps({k: v.tolist() for k, v in data["nothinking"].items()}),
            "prompts": json.dumps(data["prompts"]),
        })
        
        print(f"Saved activations to {output_path}")
        
        # Save human-readable version showing the prompt differences
        info_path = self.config.extraction.output_dir / filename.replace(".npz", "_info.txt")
        with open(info_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("ACTIVATION EXTRACTION - PRE-GENERATION CAPTURE\n")
            f.write("=" * 80 + "\n\n")
            f.write("Method: Single-point capture of the last prompt token's hidden state\n")
            f.write("This captures the model's 'intent' before generating any tokens.\n\n")
            
            f.write("The key difference between modes is in the formatted prompt:\n")
            f.write("- Think mode: Prompt ends with instruction to think\n")
            f.write("- No-think mode: Prompt ends with instruction for direct answer\n\n")
            
            for i, prompt in enumerate(capture.prompts):
                f.write("=" * 80 + "\n")
                f.write(f"PROMPT {i+1}: {prompt}\n")
                f.write("=" * 80 + "\n\n")
                
                f.write("--- THINKING MODE FORMATTED PROMPT ---\n")
                if capture.thinking_formatted_prompts:
                    f.write(capture.thinking_formatted_prompts[i])
                f.write("\n\n")
                
                f.write("--- NON-THINKING MODE FORMATTED PROMPT ---\n")
                if capture.nothinking_formatted_prompts:
                    f.write(capture.nothinking_formatted_prompts[i])
                f.write("\n\n")
                
                # Show activation stats for first/last layer
                if capture.thinking_activations and capture.nothinking_activations:
                    layers = sorted(capture.thinking_activations.keys())
                    for layer in [layers[0], layers[-1]]:
                        think_act = capture.thinking_activations[layer][i]
                        nothink_act = capture.nothinking_activations[layer][i]
                        diff = think_act - nothink_act
                        
                        cos_sim = torch.nn.functional.cosine_similarity(
                            think_act.unsqueeze(0), nothink_act.unsqueeze(0)
                        ).item()
                        
                        f.write(f"Layer {layer}:\n")
                        f.write(f"  Difference norm: {torch.norm(diff).item():.4f}\n")
                        f.write(f"  Cosine similarity: {cos_sim:.4f}\n")
                f.write("\n")
        
        print(f"Saved extraction info to {info_path}")
        
    def load_activations(self, filename: str) -> ActivationCapture:
        """Load saved activations from disk"""
        input_path = self.config.extraction.output_dir / filename
        
        data = np.load(input_path, allow_pickle=True)
        
        thinking = json.loads(str(data["thinking"]))
        nothinking = json.loads(str(data["nothinking"]))
        prompts = json.loads(str(data["prompts"]))
        
        return ActivationCapture(
            thinking_activations={
                int(k): [torch.tensor(x) for x in v] 
                for k, v in thinking.items()
            },
            nothinking_activations={
                int(k): [torch.tensor(x) for x in v] 
                for k, v in nothinking.items()
            },
            prompts=prompts,
        )


def main():
    """Run activation extraction"""
    config = DEFAULT_CONFIG
    extractor = ActivationExtractor(config)
    prompts = config.data.toy_problems
    
    print(f"Extracting pre-generation activations for {len(prompts)} prompts...")
    
    capture = extractor.extract_all_activations(
        prompts=prompts,
        layers=config.extraction.layers_to_extract,
    )
    
    # Stats
    sample_layer = list(capture.thinking_activations.keys())[0]
    sample_act = capture.thinking_activations[sample_layer][0]
    print(f"\nActivation shape: {sample_act.shape}")
    print(f"Layers captured: {len(capture.thinking_activations)}")
    print(f"Prompts: {len(capture.prompts)}")
    
    # Show difference between modes
    print(f"\n{'='*60}")
    print("ACTIVATION DIFFERENCES (think vs no-think)")
    print(f"{'='*60}")
    
    for layer_idx in sorted(capture.thinking_activations.keys())[:5]:
        diffs = []
        sims = []
        for i in range(len(capture.prompts)):
            think_act = capture.thinking_activations[layer_idx][i]
            nothink_act = capture.nothinking_activations[layer_idx][i]
            diff = think_act - nothink_act
            diffs.append(torch.norm(diff).item())
            sim = torch.nn.functional.cosine_similarity(
                think_act.unsqueeze(0), nothink_act.unsqueeze(0)
            ).item()
            sims.append(sim)
        
        print(f"Layer {layer_idx:2d}: mean_diff_norm={np.mean(diffs):.2f}, mean_cos_sim={np.mean(sims):.4f}")
    
    extractor.save_activations(capture, "toy_activations.npz")
    
    return capture


if __name__ == "__main__":
    main()
