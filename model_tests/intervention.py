"""
Apply interventions to the model using the computed reasoning direction.

EXPERIMENTS (following R1D1 paper):
1. Add direction to THINKING model → Should enhance/alter reasoning
2. Subtract direction from THINKING model → Should suppress reasoning  
3. Add direction to NON-THINKING model → Paper found this didn't work
4. Subtract direction from NON-THINKING model → Control

The paper found that subtracting the direction from the reasoning model
could suppress thinking, but adding it to non-reasoning model didn't induce thinking.
"""
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from tqdm import tqdm
import re

from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ExperimentConfig, DEFAULT_CONFIG
from calculate_direction import DirectionCalculator, ReasoningDirection


@dataclass
class GenerationResult:
    """Container for a single generation result"""
    prompt: str
    response: str
    
    # Parsed components
    thinking_content: Optional[str] = None
    answer_content: Optional[str] = None
    
    # Metrics
    total_tokens: int = 0
    thinking_tokens: int = 0
    answer_tokens: int = 0
    has_thinking: bool = False
    
    # Intervention info
    intervention_layer: Optional[int] = None
    intervention_strength: float = 0.0
    base_mode: str = "thinking"  # "thinking" or "nothinking"


@dataclass
class InterventionResults:
    """Container for all intervention experiment results"""
    # Baselines (no intervention)
    thinking_baseline: List[GenerationResult] = field(default_factory=list)
    nothinking_baseline: List[GenerationResult] = field(default_factory=list)
    
    # Interventions on thinking mode
    thinking_interventions: Dict[Tuple[int, float], List[GenerationResult]] = field(
        default_factory=dict
    )
    
    # Interventions on non-thinking mode  
    nothinking_interventions: Dict[Tuple[int, float], List[GenerationResult]] = field(
        default_factory=dict
    )


class ReasoningIntervenor:
    """
    Apply reasoning direction interventions during model generation.
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.hooks = []
        self.current_direction = None
        self.current_strength = 0.0
        self.current_layer = None
        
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
            trust_remote_code=True
        )
        
        self.num_layers = self.model.config.num_hidden_layers
        print(f"Model loaded. Number of layers: {self.num_layers}")
        
    def _create_intervention_hook(self, layer_idx: int) -> Callable:
        """Create a pre-hook that modifies input activations."""
        def hook(module, args):
            if self.current_direction is None:
                return args
                
            if layer_idx != self.current_layer:
                return args
            
            hidden_states = args[0]
            
            direction = self.current_direction.get_direction(layer_idx)
            direction = direction.to(hidden_states.device).to(hidden_states.dtype)
            
            # Add direction * strength to activations
            modified = hidden_states + (self.current_strength * direction)
            
            return (modified,) + args[1:]
            
        return hook
    
    def _register_intervention_hooks(self, layers: List[int]):
        """Register intervention hooks on specified layers"""
        self._remove_hooks()
        
        for layer_idx in layers:
            layer = self.model.model.layers[layer_idx]
            hook = layer.register_forward_pre_hook(self._create_intervention_hook(layer_idx))
            self.hooks.append(hook)
            
    def _remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        
    def _format_prompt(self, question: str, enable_thinking: bool) -> str:
        """Format a question using the chat template"""
        messages = [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking
        )
    
    def _parse_response(self, response: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse thinking and answer content from response"""
        start_tag = self.config.evaluation.think_start_tag
        end_tag = self.config.evaluation.think_end_tag
        
        thinking_content = None
        answer_content = response
        
        pattern = f"{re.escape(start_tag)}(.*?){re.escape(end_tag)}"
        match = re.search(pattern, response, re.DOTALL)
        
        if match:
            thinking_content = match.group(1).strip()
            answer_content = response[match.end():].strip()
            
        return thinking_content, answer_content
    
    def generate_with_intervention(
        self,
        prompt: str,
        direction: Optional[ReasoningDirection] = None,
        layer: Optional[int] = None,
        strength: float = 0.0,
        enable_thinking: bool = True
    ) -> GenerationResult:
        """
        Generate a response with optional intervention.
        """
        if self.model is None:
            self.load_model()
            
        # Set up intervention
        self.current_direction = direction
        self.current_strength = strength
        self.current_layer = layer
        
        if direction is not None and layer is not None:
            self._register_intervention_hooks([layer])
        
        formatted_prompt = self._format_prompt(prompt, enable_thinking)
        
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.config.device)
        
        if enable_thinking:
            temperature = self.config.model.thinking_temperature
            top_p = self.config.model.thinking_top_p
            top_k = self.config.model.thinking_top_k
        else:
            temperature = self.config.model.nothinking_temperature
            top_p = self.config.model.nothinking_top_p
            top_k = self.config.model.nothinking_top_k
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.model.max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        
        self._remove_hooks()
        self.current_direction = None
        
        # Parse response
        thinking_content, answer_content = self._parse_response(response)
        
        # Compute metrics
        total_tokens = len(self.tokenizer.encode(response))
        thinking_tokens = len(self.tokenizer.encode(thinking_content)) if thinking_content else 0
        answer_tokens = len(self.tokenizer.encode(answer_content)) if answer_content else 0
        
        return GenerationResult(
            prompt=prompt,
            response=response,
            thinking_content=thinking_content,
            answer_content=answer_content,
            total_tokens=total_tokens,
            thinking_tokens=thinking_tokens,
            answer_tokens=answer_tokens,
            has_thinking=thinking_content is not None and len(thinking_content) > 0,
            intervention_layer=layer,
            intervention_strength=strength,
            base_mode="thinking" if enable_thinking else "nothinking"
        )
    
    def run_full_experiment(
        self,
        prompts: List[str],
        direction: ReasoningDirection,
        layers: List[int],
        strengths: List[float]
    ) -> InterventionResults:
        """
        Run the full experiment as described in R1D1 paper:
        
        1. Baseline: thinking mode, no intervention
        2. Baseline: non-thinking mode, no intervention
        3. Interventions on thinking mode (add/subtract direction)
        4. Interventions on non-thinking mode (add/subtract direction)
        """
        results = InterventionResults()
        
        # ===== BASELINES =====
        print("\n" + "="*60)
        print("BASELINE: Thinking mode (no intervention)")
        print("="*60)
        for prompt in tqdm(prompts, desc="Thinking baseline"):
            result = self.generate_with_intervention(
                prompt=prompt,
                direction=None,
                layer=None,
                strength=0.0,
                enable_thinking=True
            )
            results.thinking_baseline.append(result)
        
        print("\n" + "="*60)
        print("BASELINE: Non-thinking mode (no intervention)")
        print("="*60)
        for prompt in tqdm(prompts, desc="Non-thinking baseline"):
            result = self.generate_with_intervention(
                prompt=prompt,
                direction=None,
                layer=None,
                strength=0.0,
                enable_thinking=False
            )
            results.nothinking_baseline.append(result)
        
        # ===== INTERVENTIONS ON THINKING MODE =====
        print("\n" + "="*60)
        print("INTERVENTIONS: On thinking mode")
        print("="*60)
        print("Testing if we can enhance or suppress reasoning in thinking mode")
        
        total_conditions = len(layers) * len(strengths)
        print(f"Running {total_conditions} conditions...")
        
        for layer in layers:
            for strength in strengths:
                key = (layer, strength)
                results.thinking_interventions[key] = []
                
                for prompt in tqdm(prompts, desc=f"Think L{layer} s={strength:+.2f}"):
                    result = self.generate_with_intervention(
                        prompt=prompt,
                        direction=direction,
                        layer=layer,
                        strength=strength,
                        enable_thinking=True
                    )
                    results.thinking_interventions[key].append(result)
        
        # ===== INTERVENTIONS ON NON-THINKING MODE =====
        print("\n" + "="*60)
        print("INTERVENTIONS: On non-thinking mode")
        print("="*60)
        print("Testing if we can INDUCE reasoning in non-thinking mode")
        print("(R1D1 paper found this generally doesn't work)")
        
        for layer in layers:
            for strength in strengths:
                key = (layer, strength)
                results.nothinking_interventions[key] = []
                
                for prompt in tqdm(prompts, desc=f"NoThink L{layer} s={strength:+.2f}"):
                    result = self.generate_with_intervention(
                        prompt=prompt,
                        direction=direction,
                        layer=layer,
                        strength=strength,
                        enable_thinking=False
                    )
                    results.nothinking_interventions[key].append(result)
        
        return results


def print_sample_results(results: InterventionResults, num_samples: int = 2):
    """Print sample results for inspection"""
    print("\n" + "="*60)
    print("SAMPLE RESULTS")
    print("="*60)
    
    print("\n--- THINKING BASELINE ---")
    for i, result in enumerate(results.thinking_baseline[:num_samples]):
        print(f"\nPrompt: {result.prompt}")
        print(f"Has thinking: {result.has_thinking}, Thinking tokens: {result.thinking_tokens}")
        print(f"Response preview: {result.response[:200]}...")
    
    print("\n--- NON-THINKING BASELINE ---")
    for i, result in enumerate(results.nothinking_baseline[:num_samples]):
        print(f"\nPrompt: {result.prompt}")
        print(f"Has thinking: {result.has_thinking}, Total tokens: {result.total_tokens}")
        print(f"Response preview: {result.response[:200]}...")
    
    print("\n--- THINKING MODE INTERVENTION SAMPLES ---")
    for (layer, strength), layer_results in list(results.thinking_interventions.items())[:2]:
        print(f"\n[Layer {layer}, Strength {strength:+.2f}]")
        result = layer_results[0]
        print(f"Has thinking: {result.has_thinking}, Thinking tokens: {result.thinking_tokens}")
        print(f"Response preview: {result.response[:200]}...")
    
    print("\n--- NON-THINKING MODE INTERVENTION SAMPLES ---")
    for (layer, strength), layer_results in list(results.nothinking_interventions.items())[:2]:
        print(f"\n[Layer {layer}, Strength {strength:+.2f}]")
        result = layer_results[0]
        print(f"Has thinking: {result.has_thinking}, Total tokens: {result.total_tokens}")
        print(f"Response preview: {result.response[:200]}...")


def main():
    """Run intervention experiments"""
    config = DEFAULT_CONFIG
    
    calculator = DirectionCalculator(config)
    
    try:
        direction = calculator.load_directions("reasoning_direction.json")
        print(f"Loaded reasoning directions")
    except FileNotFoundError:
        print("Directions not found. Run extraction and direction calculation first.")
        return
    
    intervenor = ReasoningIntervenor(config)
    
    # Quick test
    prompts = config.data.toy_problems[:5]
    layers = config.intervention.quick_layers
    strengths = config.intervention.quick_strengths
    
    results = intervenor.run_full_experiment(
        prompts=prompts,
        direction=direction,
        layers=layers,
        strengths=strengths
    )
    
    print_sample_results(results)
    
    return results


if __name__ == "__main__":
    main()
