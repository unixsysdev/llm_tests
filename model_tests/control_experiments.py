"""
Control experiments for the reasoning direction study.

This module implements additional experiments from the R1D1 paper:
1. Original activations only (non-thinking model's activations)
2. Reasoning activations only (thinking model's activations)  
3. Random activations (control)

This helps verify that the DIFFERENCE direction is special,
not just any activation vector.
"""
import torch
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from pathlib import Path
from tqdm import tqdm

from config import ExperimentConfig, DEFAULT_CONFIG
from calculate_direction import DirectionCalculator, ReasoningDirection
from intervention import ReasoningIntervenor, InterventionResults, GenerationResult


@dataclass
class ControlDirection:
    """Direction for control experiments"""
    directions: Dict[int, torch.Tensor]
    direction_type: str  # "original", "reasoning", "random", "difference"
    hidden_dim: int
    
    def get_direction(self, layer: int) -> torch.Tensor:
        return self.directions[layer]


class ControlExperiments:
    """
    Run control experiments to validate the reasoning direction.
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.intervenor = ReasoningIntervenor(config)
        
    def create_original_direction(self, reasoning_dir: ReasoningDirection) -> ControlDirection:
        """
        Create direction using only the original (non-thinking) activations.
        Normalized to unit vector.
        """
        directions = {}
        for layer_idx, mean_act in reasoning_dir.nothinking_means.items():
            norm = torch.norm(mean_act)
            if norm > 0:
                directions[layer_idx] = mean_act / norm
            else:
                directions[layer_idx] = mean_act
        
        return ControlDirection(
            directions=directions,
            direction_type="original",
            hidden_dim=reasoning_dir.hidden_dim
        )
    
    def create_reasoning_direction(self, reasoning_dir: ReasoningDirection) -> ControlDirection:
        """
        Create direction using only the reasoning (thinking) activations.
        Normalized to unit vector.
        """
        directions = {}
        for layer_idx, mean_act in reasoning_dir.thinking_means.items():
            norm = torch.norm(mean_act)
            if norm > 0:
                directions[layer_idx] = mean_act / norm
            else:
                directions[layer_idx] = mean_act
        
        return ControlDirection(
            directions=directions,
            direction_type="reasoning",
            hidden_dim=reasoning_dir.hidden_dim
        )
    
    def create_random_direction(self, reasoning_dir: ReasoningDirection, seed: int = 42) -> ControlDirection:
        """
        Create random direction (control).
        Same shape as the real direction, but random values.
        """
        torch.manual_seed(seed)
        
        directions = {}
        for layer_idx in reasoning_dir.directions.keys():
            random_vec = torch.randn(reasoning_dir.hidden_dim)
            # Normalize to unit vector
            directions[layer_idx] = random_vec / torch.norm(random_vec)
        
        return ControlDirection(
            directions=directions,
            direction_type="random",
            hidden_dim=reasoning_dir.hidden_dim
        )
    
    def run_control_experiment(
        self,
        prompts: List[str],
        control_dir: ControlDirection,
        layers: List[int],
        strengths: List[float]
    ) -> InterventionResults:
        """
        Run intervention experiment with a control direction.
        """
        # Create a fake ReasoningDirection wrapper for the intervenor
        fake_reasoning_dir = ReasoningDirection(
            directions=control_dir.directions,
            thinking_means={},
            nothinking_means={},
            num_samples=0,
            hidden_dim=control_dir.hidden_dim
        )
        
        return self.intervenor.run_intervention_experiment(
            prompts=prompts,
            direction=fake_reasoning_dir,
            layers=layers,
            strengths=strengths
        )
    
    def run_all_controls(
        self,
        prompts: List[str],
        reasoning_dir: ReasoningDirection,
        layers: List[int],
        strengths: List[float]
    ) -> Dict[str, InterventionResults]:
        """
        Run all control experiments.
        
        Returns dict with keys: "difference", "original", "reasoning", "random"
        """
        results = {}
        
        # 1. Difference direction (main experiment)
        print("\n" + "="*60)
        print("CONTROL: Difference Direction (main)")
        print("="*60)
        results["difference"] = self.intervenor.run_intervention_experiment(
            prompts=prompts,
            direction=reasoning_dir,
            layers=layers,
            strengths=strengths
        )
        
        # 2. Original (non-thinking) activations only
        print("\n" + "="*60)
        print("CONTROL: Original (non-thinking) activations only")
        print("="*60)
        original_dir = self.create_original_direction(reasoning_dir)
        results["original"] = self.run_control_experiment(
            prompts=prompts,
            control_dir=original_dir,
            layers=layers,
            strengths=strengths
        )
        
        # 3. Reasoning (thinking) activations only
        print("\n" + "="*60)
        print("CONTROL: Reasoning (thinking) activations only")
        print("="*60)
        reasoning_only_dir = self.create_reasoning_direction(reasoning_dir)
        results["reasoning"] = self.run_control_experiment(
            prompts=prompts,
            control_dir=reasoning_only_dir,
            layers=layers,
            strengths=strengths
        )
        
        # 4. Random direction
        print("\n" + "="*60)
        print("CONTROL: Random direction")
        print("="*60)
        random_dir = self.create_random_direction(reasoning_dir)
        results["random"] = self.run_control_experiment(
            prompts=prompts,
            control_dir=random_dir,
            layers=layers,
            strengths=strengths
        )
        
        return results
    
    def save_control_comparison(
        self,
        all_results: Dict[str, InterventionResults],
        output_dir: Path
    ):
        """Save comparison of all control experiments."""
        from evaluate import ResultsEvaluator
        
        evaluator = ResultsEvaluator(self.config)
        
        comparison_lines = [
            "=" * 80,
            "CONTROL EXPERIMENTS COMPARISON",
            "=" * 80,
            "",
        ]
        
        for direction_type, results in all_results.items():
            comparison_lines.append(f"\n{'='*60}")
            comparison_lines.append(f"DIRECTION TYPE: {direction_type.upper()}")
            comparison_lines.append("="*60)
            
            report = evaluator.generate_report(results)
            comparison_lines.append(report)
            
            # Save individual generations
            gen_subdir = output_dir / "generations" / direction_type
            gen_subdir.mkdir(parents=True, exist_ok=True)
            evaluator.save_all_generations(results, gen_subdir.parent.parent / direction_type)
        
        # Write comparison report
        comparison_path = output_dir / "control_comparison.txt"
        with open(comparison_path, "w") as f:
            f.write("\n".join(comparison_lines))
        
        print(f"Saved control comparison to {comparison_path}")


def save_activation_samples(
    config: ExperimentConfig,
    output_dir: Path
):
    """
    Save sample activations for both thinking and non-thinking modes
    so you can inspect what they look like.
    """
    from extract_activations import ActivationExtractor
    
    extractor = ActivationExtractor(config)
    
    # Just use first 3 prompts for samples
    prompts = config.data.toy_problems[:3]
    
    print("Extracting sample activations for inspection...")
    capture = extractor.extract_all_activations(prompts, layers=[0, 1, 2, 14, 27])
    
    samples_dir = output_dir / "activation_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as readable text
    with open(samples_dir / "activation_samples.txt", "w") as f:
        f.write("ACTIVATION SAMPLES\n")
        f.write("="*80 + "\n\n")
        
        for i, prompt in enumerate(prompts):
            f.write(f"PROMPT {i+1}: {prompt}\n")
            f.write("-"*60 + "\n\n")
            
            for layer_idx in capture.thinking_activations.keys():
                think_act = capture.thinking_activations[layer_idx][i].squeeze()
                nothink_act = capture.nothinking_activations[layer_idx][i].squeeze()
                diff = think_act - nothink_act
                
                f.write(f"Layer {layer_idx}:\n")
                f.write(f"  Thinking activation:\n")
                f.write(f"    shape: {think_act.shape}\n")
                f.write(f"    mean: {think_act.mean().item():.6f}\n")
                f.write(f"    std: {think_act.std().item():.6f}\n")
                f.write(f"    min: {think_act.min().item():.6f}\n")
                f.write(f"    max: {think_act.max().item():.6f}\n")
                f.write(f"    norm: {torch.norm(think_act).item():.6f}\n")
                f.write(f"    first 10 values: {think_act[:10].tolist()}\n")
                
                f.write(f"  Non-thinking activation:\n")
                f.write(f"    shape: {nothink_act.shape}\n")
                f.write(f"    mean: {nothink_act.mean().item():.6f}\n")
                f.write(f"    std: {nothink_act.std().item():.6f}\n")
                f.write(f"    min: {nothink_act.min().item():.6f}\n")
                f.write(f"    max: {nothink_act.max().item():.6f}\n")
                f.write(f"    norm: {torch.norm(nothink_act).item():.6f}\n")
                f.write(f"    first 10 values: {nothink_act[:10].tolist()}\n")
                
                f.write(f"  Difference (think - nothink):\n")
                f.write(f"    mean: {diff.mean().item():.6f}\n")
                f.write(f"    std: {diff.std().item():.6f}\n")
                f.write(f"    norm: {torch.norm(diff).item():.6f}\n")
                
                # Cosine similarity
                cos_sim = torch.nn.functional.cosine_similarity(
                    think_act.unsqueeze(0), nothink_act.unsqueeze(0)
                ).item()
                f.write(f"  Cosine similarity: {cos_sim:.6f}\n")
                f.write("\n")
            
            f.write("\n" + "="*80 + "\n\n")
    
    print(f"Saved activation samples to {samples_dir}")


def main():
    """Run control experiments"""
    config = DEFAULT_CONFIG
    
    # Load reasoning direction
    calculator = DirectionCalculator(config)
    
    try:
        direction = calculator.load_directions("reasoning_direction.json")
        print(f"Loaded reasoning directions")
    except FileNotFoundError:
        print("Directions not found. Run main experiment first.")
        return
    
    # Save activation samples first
    save_activation_samples(config, config.output_dir)
    
    # Run control experiments (smaller scale for speed)
    controls = ControlExperiments(config)
    
    prompts = config.data.toy_problems[:3]  # Just 3 prompts
    layers = [0, 1, 2]  # Just early layers
    strengths = [-0.1, 0.1]  # Just 2 strengths
    
    all_results = controls.run_all_controls(
        prompts=prompts,
        reasoning_dir=direction,
        layers=layers,
        strengths=strengths
    )
    
    # Save comparison
    controls.save_control_comparison(all_results, config.output_dir)
    
    return all_results


if __name__ == "__main__":
    main()
