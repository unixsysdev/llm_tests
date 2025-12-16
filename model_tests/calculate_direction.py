"""
Calculate the "reasoning direction" from extracted activations.

This module computes the difference between thinking and non-thinking mode
activations to identify a potential direction in activation space that
corresponds to reasoning behavior.
"""
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import json

from config import ExperimentConfig, DEFAULT_CONFIG
from extract_activations import ActivationExtractor, ActivationCapture


@dataclass
class ReasoningDirection:
    """Container for computed reasoning directions"""
    # Direction vector per layer: layer_idx -> unit vector
    directions: Dict[int, torch.Tensor]
    
    # Mean activations for reference
    thinking_means: Dict[int, torch.Tensor]
    nothinking_means: Dict[int, torch.Tensor]
    
    # Metadata
    num_samples: int
    hidden_dim: int
    
    def get_direction(self, layer: int) -> torch.Tensor:
        """Get the reasoning direction for a specific layer"""
        return self.directions[layer]
    
    def get_all_layers(self) -> List[int]:
        """Get all layers with computed directions"""
        return sorted(self.directions.keys())


class DirectionCalculator:
    """
    Calculate reasoning direction from activation differences.
    
    Following the methodology from the R1D1 paper:
    1. Compute mean activations for thinking and non-thinking modes
    2. Calculate difference vector
    3. Normalize to unit vector
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        
    def compute_mean_activations(
        self,
        activations: Dict[int, List[torch.Tensor]]
    ) -> Dict[int, torch.Tensor]:
        """Compute mean activation across all samples for each layer"""
        means = {}
        for layer_idx, acts in activations.items():
            # Stack all activations: [num_samples, hidden_dim]
            stacked = torch.stack([a.squeeze(0) for a in acts])
            means[layer_idx] = stacked.mean(dim=0)
        return means
    
    def compute_direction(
        self,
        capture: ActivationCapture,
        normalize: bool = True
    ) -> ReasoningDirection:
        """
        Compute the reasoning direction from activation differences.
        
        Args:
            capture: Captured activations from both modes
            normalize: Whether to normalize to unit vector
            
        Returns:
            ReasoningDirection containing direction vectors for each layer
        """
        # Compute means
        thinking_means = self.compute_mean_activations(capture.thinking_activations)
        nothinking_means = self.compute_mean_activations(capture.nothinking_activations)
        
        # Compute difference vectors
        directions = {}
        for layer_idx in thinking_means.keys():
            diff = thinking_means[layer_idx] - nothinking_means[layer_idx]
            
            if normalize:
                # Normalize to unit vector
                norm = torch.norm(diff)
                if norm > 0:
                    diff = diff / norm
                    
            directions[layer_idx] = diff
            
        # Get metadata from first layer
        first_layer = list(directions.keys())[0]
        hidden_dim = directions[first_layer].shape[0]
        
        return ReasoningDirection(
            directions=directions,
            thinking_means=thinking_means,
            nothinking_means=nothinking_means,
            num_samples=len(capture.prompts),
            hidden_dim=hidden_dim
        )
    
    def analyze_direction(self, direction: ReasoningDirection):
        """Print analysis of the computed directions"""
        print("\n" + "="*60)
        print("REASONING DIRECTION ANALYSIS")
        print("="*60)
        
        print(f"\nNumber of samples used: {direction.num_samples}")
        print(f"Hidden dimension: {direction.hidden_dim}")
        print(f"Layers with directions: {direction.get_all_layers()}")
        
        print("\nDirection magnitudes (before normalization):")
        for layer_idx in direction.get_all_layers():
            think_mean = direction.thinking_means[layer_idx]
            nothink_mean = direction.nothinking_means[layer_idx]
            diff = think_mean - nothink_mean
            magnitude = torch.norm(diff).item()
            
            # Also compute cosine similarity between means
            cos_sim = torch.nn.functional.cosine_similarity(
                think_mean.unsqueeze(0), 
                nothink_mean.unsqueeze(0)
            ).item()
            
            print(f"  Layer {layer_idx:2d}: magnitude={magnitude:.4f}, "
                  f"cosine_sim={cos_sim:.4f}")
        
        print("\nDirection statistics:")
        for layer_idx in direction.get_all_layers():
            d = direction.directions[layer_idx]
            print(f"  Layer {layer_idx:2d}: "
                  f"mean={d.mean().item():.6f}, "
                  f"std={d.std().item():.6f}, "
                  f"max={d.max().item():.6f}, "
                  f"min={d.min().item():.6f}")
    
    def save_directions(self, direction: ReasoningDirection, filename: str):
        """Save computed directions to disk"""
        output_path = self.config.output_dir / filename
        
        data = {
            "directions": {
                str(k): v.numpy().tolist() 
                for k, v in direction.directions.items()
            },
            "thinking_means": {
                str(k): v.numpy().tolist() 
                for k, v in direction.thinking_means.items()
            },
            "nothinking_means": {
                str(k): v.numpy().tolist() 
                for k, v in direction.nothinking_means.items()
            },
            "num_samples": direction.num_samples,
            "hidden_dim": direction.hidden_dim
        }
        
        with open(output_path, "w") as f:
            json.dump(data, f)
            
        print(f"Saved directions to {output_path}")
        
    def load_directions(self, filename: str) -> ReasoningDirection:
        """Load saved directions from disk"""
        input_path = self.config.output_dir / filename
        
        with open(input_path, "r") as f:
            data = json.load(f)
            
        return ReasoningDirection(
            directions={
                int(k): torch.tensor(v) 
                for k, v in data["directions"].items()
            },
            thinking_means={
                int(k): torch.tensor(v) 
                for k, v in data["thinking_means"].items()
            },
            nothinking_means={
                int(k): torch.tensor(v) 
                for k, v in data["nothinking_means"].items()
            },
            num_samples=data["num_samples"],
            hidden_dim=data["hidden_dim"]
        )


def main():
    """Run direction calculation"""
    config = DEFAULT_CONFIG
    
    # Load activations
    extractor = ActivationExtractor(config)
    
    try:
        capture = extractor.load_activations("toy_activations.npz")
        print(f"Loaded activations for {len(capture.prompts)} prompts")
    except FileNotFoundError:
        print("Activations not found. Running extraction first...")
        from extract_activations import main as extract_main
        capture = extract_main()
    
    # Calculate directions
    calculator = DirectionCalculator(config)
    direction = calculator.compute_direction(capture)
    
    # Analyze
    calculator.analyze_direction(direction)
    
    # Save
    calculator.save_directions(direction, "reasoning_direction.json")
    
    return direction


if __name__ == "__main__":
    main()
