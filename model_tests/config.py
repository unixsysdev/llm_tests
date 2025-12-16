"""
Configuration for Qwen3 Reasoning Direction Experiments

QUICK MODE (--quick flag):
  - 5 prompts
  - 4 layers [0, 1, 7, 25] (early, early-mid, mid, late)
  - 4 strengths [-0.1, -0.05, 0.05, 0.1]
  
FULL MODE (default):
  - All 10 toy prompts
  - 10 layers [0, 1, 2, 3, 7, 14, 21, 25, 26, 27]
  - 6 strengths [-0.2, -0.1, -0.05, 0.05, 0.1, 0.2]
"""
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class ModelConfig:
    """Model configuration"""
    model_name: str = "Qwen/Qwen3-0.6B"
    
    # Generation parameters (from Qwen3 docs)
    thinking_temperature: float = 0.6
    thinking_top_p: float = 0.95
    thinking_top_k: int = 20
    
    nothinking_temperature: float = 0.7
    nothinking_top_p: float = 0.8
    nothinking_top_k: int = 20
    
    # Max tokens - let model finish naturally
    max_new_tokens: int = 1024
    

@dataclass
class DataConfig:
    """Data configuration"""
    dataset_name: str = "gsm8k"
    dataset_split: str = "train"
    num_samples: int = 50
    
    toy_problems: List[str] = field(default_factory=lambda: [
        "What is 2 + 2?",
        "What is 15 - 7?",
        "What is 6 * 8?",
        "What is 100 / 4?",
        "What is 3 + 5 * 2?",
        "If I have 10 apples and give away 3, how many do I have left?",
        "What is 25% of 80?",
        "A train travels 60 miles in 2 hours. What is its speed?",
        "What is the square root of 144?",
        "If x + 5 = 12, what is x?",
    ])


@dataclass
class ExtractionConfig:
    """Activation extraction configuration"""
    layers_to_extract: Optional[List[int]] = None  # None = all layers
    batch_size: int = 1
    output_dir: Path = Path("model_tests/activations")
    
    # How many tokens into generation to capture activations
    # This is when the model has "committed" to thinking or not thinking
    capture_at_token: int = 10


@dataclass
class InterventionConfig:
    """Intervention experiment configuration"""
    
    # FULL MODE: layers to test
    intervention_layers: List[int] = field(default_factory=lambda: [
        0, 1, 2, 3,  # Early layers
        7, 14, 21,   # Middle layers
        25, 26, 27,  # Late layers
    ])
    
    # QUICK MODE: fewer layers (early, early-mid, mid, late)
    quick_layers: List[int] = field(default_factory=lambda: [0, 1, 7, 25])
    
    # FULL MODE: strength values
    strengths: List[float] = field(default_factory=lambda: [
        -0.2, -0.1, -0.05,
        0.05, 0.1, 0.2,
    ])
    
    # QUICK MODE: fewer strengths
    quick_strengths: List[float] = field(default_factory=lambda: [
        -0.1, -0.05, 0.05, 0.1
    ])
    
    # Number of prompts for quick mode
    quick_num_prompts: int = 5


@dataclass
class EvaluationConfig:
    """Evaluation metrics configuration"""
    compute_accuracy: bool = True
    think_start_tag: str = "<think>"
    think_end_tag: str = "</think>"


@dataclass 
class ExperimentConfig:
    """Main experiment configuration"""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    intervention: InterventionConfig = field(default_factory=InterventionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    seed: int = 42
    device: str = "mps"
    output_dir: Path = Path("model_tests/results")
    
    def __post_init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.extraction.output_dir.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG = ExperimentConfig()
