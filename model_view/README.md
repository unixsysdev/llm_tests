# Model View Experiments

This folder contains experiments for visualizing and understanding model internals.

## Quick Start

```bash
cd model_view
python layer_full_generation.py
```

## Experiments

### 1. Layer-by-Layer Full Generation (`layer_full_generation.py`)

**The main experiment.** For each question, generates a complete response and shows what EACH LAYER would have predicted as the token sequence.

**Output format**: One file per question with each line showing a layer's predictions:

```
Layer 00: 하겠다 → nd → 靺 → 恁 → nd → ...
Layer 01: 하겠다 → админист → modx → админист → ...
...
Layer 27: 2 → + → ␣ → 2 → = → ␣ → 4 → . → [EOS]
```

**Key findings:**
- Early layers (0-17) predict random multilingual tokens (garbage)
- Middle layers (18-22) start showing relevant content but often in wrong languages
- Final layer (27) produces the correct answer

### 2. Layer Predictions Analysis (`layer_predictions.py`)

Alternative view: For each generated token, shows a table of what all layers would predict.

```bash
python layer_predictions.py
```

## Output Files

Results are saved to `results/`:
- `q1_What_is_2__2.txt` - Layer predictions for question 1
- `q2_*.txt`, `q3_*.txt`, `q4_*.txt` - Other questions
- `summary.txt` - Overview statistics

## Configuration

Edit `config.py` to change:
- `enable_thinking` - Enable/disable reasoning mode (default: `True`)
  - When `True`: Model uses thinking/reasoning before answering, results go to `results_reasoning/`
  - When `False`: Model gives direct answers, results go to `results_no_reasoning/`
- `sample_questions` - The prompts to analyze  
- `max_generation_tokens` - Max tokens to generate
- `model_name` - Model to use (default: Qwen/Qwen3-0.6B)

### Running Different Modes

To run with reasoning (default):
```bash
python layer_full_generation.py
# Output goes to results_reasoning/
```

To run without reasoning, edit `config.py`:
```python
enable_thinking: bool = False
```
Then run the script - output goes to `results_no_reasoning/`

## What This Shows

This experiment visualizes how the model "shapes thought" through its 28 layers:

1. **How information flows**: Raw embeddings → transformed representations → final predictions
2. **When the model "knows" the answer**: Often earlier than it outputs it
3. **Multilingual internal representations**: The model may "think" in one language before outputting another
4. **Layer specialization**: Different layers seem to handle different aspects of generation

## Example Output

For "What is the capital of France?":

```
Layer 21: France → 蛘 → of → France → 是中国 → France → Paris → **, → [EOS]
Layer 22: France → 蛘 → مدينة → France → 是韩国 → Paris → Paris → **, → [EOS]  
Layer 27: The → capital → of → France → is → ** → Paris → ** → . → [EOS]
```

Notice how:
- Layer 21 already knows "France" and "Paris" but the sentence structure is wrong
- Layer 22 predicts "مدينة" (Arabic for "city") showing multilingual knowledge
- Layer 27 produces the final grammatically correct English output
