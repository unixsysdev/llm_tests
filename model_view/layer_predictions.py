"""
Layer-by-Layer Token Prediction Viewer

This experiment visualizes how the model "shapes thought" through its layers.

For each token generated, we capture the hidden state at every layer and run it
through the unembedding (lm_head) to see what token each layer would predict.

This shows the progression of the model's "thought" from early layers (which
might predict more general/common tokens) to later layers (which produce
the actual output).

The goal is to understand:
1. At which layers does the model "decide" on the final token?
2. How does the prediction distribution change layer-by-layer?
3. Are there interesting patterns in how predictions evolve?
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
import json

from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ModelViewConfig, DEFAULT_CONFIG


@dataclass
class LayerPrediction:
    """Predictions from a single layer for a single token position"""
    layer_idx: int
    top_tokens: List[str]  # Top-k predicted tokens
    top_probs: List[float]  # Their probabilities
    top_token_ids: List[int]  # Their token IDs
    hidden_state_norm: float  # Norm of the hidden state at this layer
    
    
@dataclass
class TokenGeneration:
    """All layer predictions for a single generated token"""
    token_position: int  # Position in the generation (0 = first generated token)
    actual_token: str  # The token that was actually generated
    actual_token_id: int
    layer_predictions: List[LayerPrediction]  # One per layer
    
    
@dataclass
class PromptAnalysis:
    """Complete analysis for one prompt"""
    prompt: str
    formatted_prompt: str
    token_generations: List[TokenGeneration]


class LayerByLayerViewer:
    """
    Analyzes how the model's predictions evolve through layers.
    
    For each generated token:
    1. Capture the hidden state at every layer (at the last token position)
    2. Run each hidden state through the unembedding layer (lm_head)
    3. Get the top-k predictions from each layer
    4. Compare how predictions evolve from early to late layers
    """
    
    def __init__(self, config: ModelViewConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.num_layers = None
        
    def load_model(self):
        """Load model and tokenizer"""
        print(f"Loading model: {self.config.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16,
            device_map=self.config.device,
            trust_remote_code=True,
        )
        self.model.eval()
        
        self.num_layers = self.model.config.num_hidden_layers
        print(f"Model loaded. Number of layers: {self.num_layers}")
        print(f"Hidden size: {self.model.config.hidden_size}")
        print(f"Vocabulary size: {self.model.config.vocab_size}")
        
    def _format_prompt(self, question: str) -> str:
        """Format prompt based on thinking mode configuration"""
        messages = [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking
        )
    
    def _get_layer_predictions(
        self, 
        hidden_state: torch.Tensor,
        top_k: int = 10
    ) -> Tuple[List[str], List[float], List[int]]:
        """
        Run a hidden state through unembedding to get token predictions.
        
        Args:
            hidden_state: Shape [hidden_dim] - the hidden state from one layer
            top_k: Number of top predictions to return
            
        Returns:
            Tuple of (top_tokens, top_probs, top_token_ids)
        """
        # The lm_head is the unembedding layer
        # It projects from hidden_dim to vocab_size
        with torch.no_grad():
            # hidden_state shape: [hidden_dim]
            # lm_head expects [..., hidden_dim] and outputs [..., vocab_size]
            logits = self.model.lm_head(hidden_state.unsqueeze(0))  # [1, vocab_size]
            probs = F.softmax(logits, dim=-1).squeeze(0)  # [vocab_size]
            
            # Get top-k
            top_probs, top_ids = torch.topk(probs, k=top_k)
            
            top_tokens = [
                self.tokenizer.decode([tid.item()]) 
                for tid in top_ids
            ]
            
            return (
                top_tokens,
                top_probs.cpu().tolist(),
                top_ids.cpu().tolist()
            )
    
    def analyze_single_forward(
        self,
        input_ids: torch.Tensor,
    ) -> List[LayerPrediction]:
        """
        Do a single forward pass and get predictions from each layer.
        
        Args:
            input_ids: Shape [1, seq_len]
            
        Returns:
            List of LayerPrediction, one per layer
        """
        with torch.no_grad():
            outputs = self.model(
                input_ids,
                output_hidden_states=True,
                return_dict=True
            )
        
        # outputs.hidden_states is a tuple of (num_layers + 1) tensors
        # Index 0 is the embedding output
        # Index i+1 is the output of layer i
        # Each tensor has shape [batch, seq_len, hidden_dim]
        
        layer_predictions = []
        
        for layer_idx in range(self.num_layers):
            # Get hidden state at the last token position from this layer
            hidden_state = outputs.hidden_states[layer_idx + 1][0, -1, :]  # [hidden_dim]
            
            # Get predictions from this layer's hidden state
            top_tokens, top_probs, top_ids = self._get_layer_predictions(
                hidden_state, 
                top_k=self.config.top_k_predictions
            )
            
            layer_predictions.append(LayerPrediction(
                layer_idx=layer_idx,
                top_tokens=top_tokens,
                top_probs=top_probs,
                top_token_ids=top_ids,
                hidden_state_norm=torch.norm(hidden_state).item()
            ))
            
        return layer_predictions
    
    def analyze_prompt(self, prompt: str) -> PromptAnalysis:
        """
        Analyze a prompt by generating tokens and tracking layer predictions.
        
        For each generated token, we capture how each layer would have
        predicted the next token.
        """
        if self.model is None:
            self.load_model()
            
        formatted_prompt = self._format_prompt(prompt)
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
        ).to(self.config.device)
        
        input_ids = inputs["input_ids"]
        prompt_length = input_ids.shape[1]
        
        print(f"\nPrompt: {prompt}")
        print(f"Formatted prompt length: {prompt_length} tokens")
        print(f"Generating {self.config.num_tokens_to_analyze} tokens for analysis...")
        
        token_generations = []
        
        # Generate tokens one at a time
        for token_idx in range(self.config.num_tokens_to_analyze):
            # Get layer predictions for current sequence
            layer_predictions = self.analyze_single_forward(input_ids)
            
            # Sample next token (using the actual model output, not layer predictions)
            with torch.no_grad():
                outputs = self.model(input_ids, return_dict=True)
                next_logits = outputs.logits[0, -1, :]  # [vocab_size]
                
                # Apply temperature and sample
                next_logits = next_logits / self.config.temperature
                probs = F.softmax(next_logits, dim=-1)
                
                # Top-p sampling
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=0)
                mask = cumsum <= self.config.top_p
                mask[0] = True  # Always keep at least one
                filtered_probs = sorted_probs * mask.float()
                filtered_probs = filtered_probs / filtered_probs.sum()
                
                # Sample
                sampled_idx = torch.multinomial(filtered_probs, 1)
                next_token_id = sorted_indices[sampled_idx].item()
            
            actual_token = self.tokenizer.decode([next_token_id])
            
            token_generations.append(TokenGeneration(
                token_position=token_idx,
                actual_token=actual_token,
                actual_token_id=next_token_id,
                layer_predictions=layer_predictions
            ))
            
            # Append token for next iteration
            input_ids = torch.cat([
                input_ids, 
                torch.tensor([[next_token_id]], device=self.config.device)
            ], dim=1)
            
            print(f"  Token {token_idx}: '{actual_token}' (id={next_token_id})")
        
        return PromptAnalysis(
            prompt=prompt,
            formatted_prompt=formatted_prompt,
            token_generations=token_generations
        )
    
    def analyze_all_prompts(self) -> List[PromptAnalysis]:
        """Analyze all configured sample prompts"""
        results = []
        
        for prompt in self.config.sample_questions:
            analysis = self.analyze_prompt(prompt)
            results.append(analysis)
            
        return results
    
    def print_analysis(self, analysis: PromptAnalysis):
        """Pretty print the analysis results"""
        print("\n" + "=" * 80)
        print(f"PROMPT: {analysis.prompt}")
        print("=" * 80)
        
        for token_gen in analysis.token_generations:
            print(f"\n--- Token {token_gen.token_position}: '{token_gen.actual_token}' ---")
            print(f"{'Layer':<6} {'Top-1 Pred':<15} {'Prob':<8} {'Top-2 Pred':<15} {'Prob':<8} {'H-Norm':<10}")
            print("-" * 70)
            
            for lp in token_gen.layer_predictions:
                # Check if actual token is in top predictions
                is_correct = token_gen.actual_token_id in lp.top_token_ids[:1]
                marker = "✓" if is_correct else " "
                
                top1 = lp.top_tokens[0].replace('\n', '\\n')[:12]
                top2 = lp.top_tokens[1].replace('\n', '\\n')[:12] if len(lp.top_tokens) > 1 else ""
                
                print(f"L{lp.layer_idx:<4} {marker}{top1:<14} {lp.top_probs[0]:<8.3f} {top2:<15} {lp.top_probs[1] if len(lp.top_probs) > 1 else 0:<8.3f} {lp.hidden_state_norm:<10.1f}")
    
    def save_results(self, analyses: List[PromptAnalysis], filename: str = "layer_predictions.json"):
        """Save analysis results to JSON"""
        output_path = self.config.output_dir / filename
        
        data = []
        for analysis in analyses:
            prompt_data = {
                "prompt": analysis.prompt,
                "formatted_prompt": analysis.formatted_prompt,
                "token_generations": []
            }
            
            for token_gen in analysis.token_generations:
                token_data = {
                    "position": token_gen.token_position,
                    "actual_token": token_gen.actual_token,
                    "actual_token_id": token_gen.actual_token_id,
                    "layers": []
                }
                
                for lp in token_gen.layer_predictions:
                    token_data["layers"].append({
                        "layer": lp.layer_idx,
                        "top_tokens": lp.top_tokens,
                        "top_probs": lp.top_probs,
                        "top_token_ids": lp.top_token_ids,
                        "hidden_state_norm": lp.hidden_state_norm
                    })
                
                prompt_data["token_generations"].append(token_data)
            
            data.append(prompt_data)
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"\nSaved results to {output_path}")
        
    def generate_report(self, analyses: List[PromptAnalysis], filename: str = "layer_analysis_report.txt"):
        """Generate a human-readable report"""
        output_path = self.config.output_dir / filename
        
        with open(output_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("LAYER-BY-LAYER TOKEN PREDICTION ANALYSIS\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("EXPERIMENT DESCRIPTION:\n")
            f.write("-" * 40 + "\n")
            f.write("For each generated token, we capture the hidden state at every layer\n")
            f.write("and run it through the unembedding (lm_head) to see what token each\n")
            f.write("layer would predict.\n\n")
            f.write(f"Model: {self.config.model_name}\n")
            f.write(f"Number of layers: {self.num_layers}\n")
            mode_str = "Thinking (reasoning enabled)" if self.config.enable_thinking else "Non-thinking (direct answer)"
            f.write(f"Mode: {mode_str}\n\n")
            
            for analysis in analyses:
                f.write("=" * 80 + "\n")
                f.write(f"PROMPT: {analysis.prompt}\n")
                f.write("=" * 80 + "\n\n")
                
                for token_gen in analysis.token_generations:
                    f.write(f"--- Token {token_gen.token_position}: '{token_gen.actual_token}' (id={token_gen.actual_token_id}) ---\n\n")
                    
                    # Find first layer that predicts correct token as top-1
                    first_correct_layer = None
                    for lp in token_gen.layer_predictions:
                        if lp.top_token_ids[0] == token_gen.actual_token_id:
                            first_correct_layer = lp.layer_idx
                            break
                    
                    if first_correct_layer is not None:
                        f.write(f"First layer to predict correct token as top-1: Layer {first_correct_layer}\n\n")
                    else:
                        f.write("Note: Correct token never appeared as top-1 prediction in any layer\n\n")
                    
                    # Show evolution through layers
                    f.write("Layer-by-layer predictions:\n")
                    for lp in token_gen.layer_predictions:
                        is_correct = lp.top_token_ids[0] == token_gen.actual_token_id
                        marker = "✓" if is_correct else " "
                        top_token = lp.top_tokens[0].replace('\n', '\\n')
                        f.write(f"  L{lp.layer_idx:2d}: {marker} '{top_token}' (p={lp.top_probs[0]:.3f})\n")
                    
                    f.write("\n")
                
                f.write("\n")
        
        print(f"Saved report to {output_path}")


def main():
    """Run the layer-by-layer analysis"""
    config = DEFAULT_CONFIG
    viewer = LayerByLayerViewer(config)
    
    print("=" * 60)
    print("LAYER-BY-LAYER TOKEN PREDICTION VIEWER")
    mode_str = "REASONING MODE" if config.enable_thinking else "NON-REASONING MODE"
    print(f"Mode: {mode_str}")
    print(f"Output: {config.output_dir}")
    print("=" * 60)
    print("\nThis experiment shows how the model's predictions evolve")
    print("through its layers for each generated token.\n")
    
    analyses = viewer.analyze_all_prompts()
    
    # Print results
    for analysis in analyses:
        viewer.print_analysis(analysis)
    
    # Save results
    viewer.save_results(analyses)
    viewer.generate_report(analyses)
    
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    
    return analyses


if __name__ == "__main__":
    main()
