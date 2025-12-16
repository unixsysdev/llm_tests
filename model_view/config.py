"""
Configuration for Model View experiments
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path


@dataclass
class SamplingPreset:
    """A preset configuration for sampling parameters"""
    name: str
    temperature: float
    top_p: float
    top_k: int
    description: str = ""


# Pre-defined sampling presets
SAMPLING_PRESETS: Dict[str, SamplingPreset] = {
    "deterministic": SamplingPreset(
        name="deterministic",
        temperature=0.1,
        top_p=0.5,
        top_k=10,
        description="Almost deterministic, very confident outputs"
    ),
    "balanced": SamplingPreset(
        name="balanced",
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        description="Balanced randomness (default)"
    ),
    "creative": SamplingPreset(
        name="creative",
        temperature=1.2,
        top_p=0.95,
        top_k=50,
        description="Higher creativity and variation"
    ),
    "chaotic": SamplingPreset(
        name="chaotic",
        temperature=1.5,
        top_p=1.0,
        top_k=100,
        description="Maximum randomness and diversity"
    ),
}


@dataclass
class ModelViewConfig:
    """Configuration for layer-by-layer token prediction viewing"""
    
    # Model settings
    model_name: str = "Qwen/Qwen3-0.6B"
    device: str = "mps"
    
    # Reasoning mode - when True, model uses thinking/reasoning before answering
    enable_thinking: bool = True  # Default to reasoning mode
    
    # Generation parameters (can be overridden by preset)
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    
    # Multi-run settings
    num_runs: int = 1  # Number of runs per question
    preset_name: Optional[str] = None  # If set, use this preset's parameters
    
    # Sample questions (simple ones for clear interpretability)
    sample_questions: List[str] = field(default_factory=lambda: [
        "What is 2 + 2?",
        "What is the capital of France?",
        "What color is the sky?",
        "What is 10 - 3?",
    ])
    
    # Output directory - will be set based on enable_thinking in __post_init__
    output_dir: Path = None
    
    # Number of tokens to generate for analysis
    num_tokens_to_analyze: int = 4
    
    # Top-k predictions to show per layer
    top_k_predictions: int = 10
    
    # Max tokens to generate
    max_generation_tokens: int = 50
    
    def __post_init__(self):
        # Apply preset if specified
        if self.preset_name and self.preset_name in SAMPLING_PRESETS:
            preset = SAMPLING_PRESETS[self.preset_name]
            self.temperature = preset.temperature
            self.top_p = preset.top_p
            self.top_k = preset.top_k
        
        # Set output directory based on reasoning mode
        if self.output_dir is None:
            base_dir = Path(__file__).parent
            if self.enable_thinking:
                self.output_dir = base_dir / "results_reasoning"
            else:
                self.output_dir = base_dir / "results_no_reasoning"
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def get_params_str(self) -> str:
        """Get a string representation of current sampling parameters"""
        preset_str = f" ({self.preset_name})" if self.preset_name else ""
        return f"temp={self.temperature}, top_p={self.top_p}, top_k={self.top_k}{preset_str}"


DEFAULT_CONFIG = ModelViewConfig()
