# Qwen3 Reasoning Direction Experiments

Replication of the R1D1 paper "Is Reasoning in Language Models Mediated by a Single Direction?" using Qwen3-0.6B.

## Key Difference from Original Paper

The R1D1 paper compared two **different models**:
- Llama-3 8B (non-reasoning)
- DeepSeek R1 Distill Llama-8B (reasoning)

We use the **same model** with different modes:
- Qwen3-0.6B with `enable_thinking=True`
- Qwen3-0.6B with `enable_thinking=False`

This should give a cleaner signal since the architecture is identical.

## Method: Single-Point Pre-Generation Capture

We capture activations **right before the model generates its first token**:

```
Think mode:     [prompt] + [think instruction] → CAPTURE HERE → <think>...
No-think mode:  [prompt] + [no-think instruction] → CAPTURE HERE → answer...
```

This captures the model's "intent" or "mode" without noise from generation.

## Experiments

Following the R1D1 paper, we test:

| Experiment | Description |
|------------|-------------|
| Add direction to thinking model | Does reasoning become more verbose/hesitant? |
| Subtract direction from thinking model | Can we suppress reasoning? |
| Add direction to non-thinking model | Can we induce reasoning? (Paper says no) |
| Subtract direction from non-thinking model | Control |

## Quick Start

```bash
cd model_tests

# Install dependencies
pip install -r requirements.txt

# Run quick test (5 prompts, 4 layers, 4 strengths)
python run_experiment.py --quick --device mps

# Run full experiment
python run_experiment.py --device mps
```

## Quick Mode Settings

| Setting | Quick | Full |
|---------|-------|------|
| Prompts | 5 | 10 |
| Layers | [0, 1, 7, 25] | [0, 1, 2, 3, 7, 14, 21, 25, 26, 27] |
| Strengths | [-0.1, -0.05, 0.05, 0.1] | [-0.2, -0.1, -0.05, 0.05, 0.1, 0.2] |

## Output Files

```
results/
├── experiment_report.txt           # Summary
├── evaluation_results.json         # Full metrics
├── generations/                    # All text outputs
│   ├── baseline_thinking.txt
│   ├── baseline_nothinking.txt
│   ├── thinking_L0_s+0.10.txt     # Interventions on think mode
│   ├── nothinking_L0_s+0.10.txt   # Interventions on no-think mode
│   └── ...
├── effects_thinking_mode.png       # Plots
├── effects_nothinking_mode.png
├── heatmap_thinking.png
└── heatmap_nothinking.png

activations/
├── toy_activations.npz             # Cached activations
└── toy_activations_info.txt        # Prompt formatting details
```

## What to Look For

Based on R1D1 paper findings:

1. **Subtracting direction from thinking model** → Should suppress `<think>`
2. **Adding direction to thinking model** → May make reasoning more verbose
3. **Adding direction to non-thinking model** → Probably won't induce thinking
4. **Early layers (0-3)** → Should show strongest effects

## Files

| File | Description |
|------|-------------|
| `config.py` | Configuration |
| `extract_activations.py` | Pre-generation activation capture |
| `calculate_direction.py` | Compute reasoning direction |
| `intervention.py` | Apply interventions during generation |
| `evaluate.py` | Metrics and visualization |
| `run_experiment.py` | Main runner |
