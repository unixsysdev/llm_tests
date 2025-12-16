"""
Layer-by-Layer Full Generation Viewer

For each question, generates a complete response and shows what EACH LAYER
would have predicted as the token sequence.

Supports:
- Multiple runs per question (Best-of-N)
- Sampling parameter presets (deterministic, balanced, creative, chaotic)
- Output organized by question with all runs and full responses saved

Output structure:
  results_reasoning/
    q1_What_is_2__2/
      run_01_balanced.txt      # Layer predictions
      run_01_balanced_full.txt # Full actual response
      run_02_creative.txt
      run_02_creative_full.txt
      ...
      comparison.txt           # Cross-run comparison
    q2_.../
    summary.txt                # Overall summary
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
import json
import re

from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ModelViewConfig, SAMPLING_PRESETS, SamplingPreset


@dataclass
class RunResult:
    """Results from a single run"""
    run_id: int
    preset_name: str
    temperature: float
    top_p: float
    top_k: int
    actual_response: str
    generated_token_ids: List[int]
    layer_predictions: List[List[Tuple[int, str, float]]]
    first_matching_layer: Optional[int] = None


@dataclass
class QuestionResults:
    """All results for a single question"""
    question: str
    question_idx: int
    runs: List[RunResult]


class LayerByLayerFullViewer:
    """
    Generates full responses and tracks what each layer would predict
    at every step. Supports multiple runs with different sampling parameters.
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
        print(f"Model loaded. {self.num_layers} layers, hidden_size={self.model.config.hidden_size}")
        
    def _format_prompt(self, question: str) -> str:
        """Format prompt based on thinking mode configuration"""
        messages = [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking
        )
    
    def _get_all_layer_top1_predictions(
        self, 
        hidden_states: Tuple[torch.Tensor, ...]
    ) -> List[Tuple[int, str, float]]:
        """
        Get top-1 prediction from each layer's hidden state.
        """
        predictions = []
        
        for layer_idx in range(self.num_layers):
            hidden = hidden_states[layer_idx + 1][0, -1, :]
            
            with torch.no_grad():
                logits = self.model.lm_head(hidden.unsqueeze(0))
                probs = F.softmax(logits, dim=-1).squeeze(0)
                
                top_prob, top_id = torch.max(probs, dim=0)
                top_token = self.tokenizer.decode([top_id.item()])
                
                predictions.append((top_id.item(), top_token, top_prob.item()))
        
        return predictions
    
    def generate_with_layer_tracking(
        self, 
        question: str,
        temperature: float,
        top_p: float,
        top_k: int
    ) -> Tuple[str, List[List[Tuple[int, str, float]]], List[int]]:
        """
        Generate a full response while tracking all layers' predictions.
        """
        if self.model is None:
            self.load_model()
            
        formatted_prompt = self._format_prompt(question)
        
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
        ).to(self.config.device)
        
        input_ids = inputs["input_ids"]
        
        layer_predictions = []
        generated_tokens = []
        
        for step in range(self.config.max_generation_tokens):
            with torch.no_grad():
                outputs = self.model(
                    input_ids,
                    output_hidden_states=True,
                    return_dict=True
                )
            
            step_predictions = self._get_all_layer_top1_predictions(outputs.hidden_states)
            layer_predictions.append(step_predictions)
            
            next_logits = outputs.logits[0, -1, :]
            next_logits = next_logits / temperature
            probs = F.softmax(next_logits, dim=-1)
            
            # Top-k filtering
            if top_k > 0:
                top_k_probs, top_k_indices = torch.topk(probs, min(top_k, probs.size(-1)))
                probs = torch.zeros_like(probs).scatter_(-1, top_k_indices, top_k_probs)
                probs = probs / probs.sum()
            
            # Top-p sampling
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=0)
            mask = cumsum <= top_p
            mask[0] = True
            filtered_probs = sorted_probs * mask.float()
            filtered_probs = filtered_probs / filtered_probs.sum()
            
            sampled_idx = torch.multinomial(filtered_probs, 1)
            next_token_id = sorted_indices[sampled_idx].item()
            
            generated_tokens.append(next_token_id)
            
            if next_token_id == self.tokenizer.eos_token_id:
                break
                
            input_ids = torch.cat([
                input_ids,
                torch.tensor([[next_token_id]], device=self.config.device)
            ], dim=1)
        
        actual_response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        return actual_response, layer_predictions, generated_tokens
    
    def _clean_token(self, token: str) -> str:
        """Clean token for display"""
        token = token.replace('\n', '\\n')
        if token.strip() == '':
            if token == ' ':
                return '␣'
            elif token == '\t':
                return '\\t'
            else:
                return repr(token)
        return token
    
    def _get_safe_question_dirname(self, question: str, idx: int) -> str:
        """Create a safe directory name for a question"""
        safe = re.sub(r'[^\w\s]', '', question)[:30].strip().replace(' ', '_')
        return f"q{idx+1}_{safe}"
    
    def _calculate_first_matching_layer(
        self, 
        layer_predictions: List[List[Tuple[int, str, float]]], 
        token_ids: List[int]
    ) -> Optional[int]:
        """Find first layer where >50% of predictions match actual tokens"""
        for layer_idx in range(self.num_layers):
            matches = sum(
                1 for pos in range(len(layer_predictions)) 
                if layer_predictions[pos][layer_idx][0] == token_ids[pos]
            )
            if matches > len(layer_predictions) * 0.5:
                return layer_idx
        return None
    
    def save_run_files(
        self,
        question_dir: Path,
        run: RunResult
    ):
        """Save layer predictions and full response for a single run"""
        # Layer predictions file
        pred_filename = f"run_{run.run_id:02d}_{run.preset_name}.txt"
        pred_path = question_dir / pred_filename
        
        with open(pred_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write(f"RUN {run.run_id} - {run.preset_name.upper()}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("PARAMETERS:\n")
            f.write(f"  temperature: {run.temperature}\n")
            f.write(f"  top_p: {run.top_p}\n")
            f.write(f"  top_k: {run.top_k}\n\n")
            
            f.write("ACTUAL RESPONSE (truncated):\n")
            f.write("-" * 40 + "\n")
            f.write(run.actual_response[:200] + ("..." if len(run.actual_response) > 200 else "") + "\n")
            f.write("-" * 40 + "\n\n")
            
            f.write("ACTUAL TOKEN SEQUENCE:\n")
            actual_tokens = [self.tokenizer.decode([tid]) for tid in run.generated_token_ids]
            actual_clean = [self._clean_token(t) for t in actual_tokens]
            f.write(" → ".join(actual_clean) + "\n\n")
            
            if run.first_matching_layer is not None:
                f.write(f"FIRST LAYER WITH >50% MATCH: Layer {run.first_matching_layer}\n\n")
            else:
                f.write("FIRST LAYER WITH >50% MATCH: None\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("LAYER-BY-LAYER PREDICTIONS\n")
            f.write("=" * 80 + "\n\n")
            
            for layer_idx in range(self.num_layers):
                layer_tokens = []
                for pos in range(len(run.layer_predictions)):
                    token_id, token_str, prob = run.layer_predictions[pos][layer_idx]
                    clean_token = self._clean_token(token_str)
                    layer_tokens.append(clean_token)
                
                tokens_str = " → ".join(layer_tokens)
                f.write(f"Layer {layer_idx:02d}: {tokens_str}\n")
        
        # Full response file
        full_filename = f"run_{run.run_id:02d}_{run.preset_name}_full.txt"
        full_path = question_dir / full_filename
        
        with open(full_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write(f"FULL RESPONSE - RUN {run.run_id} ({run.preset_name})\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Parameters: temp={run.temperature}, top_p={run.top_p}, top_k={run.top_k}\n")
            f.write(f"Tokens generated: {len(run.generated_token_ids)}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write(run.actual_response)
            f.write("\n" + "-" * 80 + "\n")
        
        return pred_filename, full_filename
    
    def save_question_comparison(
        self,
        question_dir: Path,
        question: str,
        runs: List[RunResult]
    ):
        """Save comparison file for all runs of a question"""
        comp_path = question_dir / "comparison.txt"
        
        with open(comp_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write(f"COMPARISON: {question}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Total runs: {len(runs)}\n\n")
            
            # Summary table
            f.write("RUN SUMMARY:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Run':<6} {'Preset':<15} {'Temp':<6} {'TopP':<6} {'TopK':<6} {'Tokens':<8} {'Match Layer':<12}\n")
            f.write("-" * 80 + "\n")
            
            for run in runs:
                match_str = str(run.first_matching_layer) if run.first_matching_layer is not None else "None"
                f.write(f"{run.run_id:<6} {run.preset_name:<15} {run.temperature:<6.2f} {run.top_p:<6.2f} {run.top_k:<6} {len(run.generated_token_ids):<8} {match_str:<12}\n")
            
            f.write("\n")
            
            # Response comparison (first 100 chars)
            f.write("RESPONSE PREVIEWS:\n")
            f.write("-" * 80 + "\n")
            for run in runs:
                preview = run.actual_response[:100].replace('\n', ' ')
                f.write(f"Run {run.run_id:02d} ({run.preset_name}): {preview}...\n")
            
            f.write("\n")
            
            # Layer convergence analysis
            f.write("LAYER CONVERGENCE ANALYSIS:\n")
            f.write("-" * 80 + "\n")
            
            # Find layers where runs start agreeing
            if len(runs) > 1:
                for layer_idx in range(self.num_layers):
                    # Get first token prediction from each run at this layer
                    first_tokens = set()
                    for run in runs:
                        if run.layer_predictions:
                            token_id, token_str, _ = run.layer_predictions[0][layer_idx]
                            first_tokens.add(token_str.strip())
                    
                    agreement = len(first_tokens) == 1
                    if agreement:
                        f.write(f"Layer {layer_idx:02d}: All runs agree on first token: '{list(first_tokens)[0]}'\n")
                        break
                else:
                    f.write("No layer shows complete agreement on first token across all runs\n")
    
    def save_overall_summary(
        self,
        all_question_results: List[QuestionResults]
    ):
        """Save overall summary file"""
        summary_path = self.config.output_dir / "summary.txt"
        
        with open(summary_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("LAYER-BY-LAYER GENERATION ANALYSIS - OVERALL SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Model: {self.config.model_name}\n")
            f.write(f"Number of layers: {self.num_layers}\n")
            mode_str = "Thinking (reasoning enabled)" if self.config.enable_thinking else "Non-thinking (direct answer)"
            f.write(f"Mode: {mode_str}\n")
            f.write(f"Runs per question: {self.config.num_runs}\n\n")
            
            for qr in all_question_results:
                f.write("=" * 80 + "\n")
                f.write(f"QUESTION {qr.question_idx + 1}: {qr.question}\n")
                f.write("=" * 80 + "\n\n")
                
                for run in qr.runs:
                    match_str = f"Layer {run.first_matching_layer}" if run.first_matching_layer is not None else "None"
                    f.write(f"  Run {run.run_id} ({run.preset_name}):\n")
                    f.write(f"    Params: temp={run.temperature}, top_p={run.top_p}, top_k={run.top_k}\n")
                    f.write(f"    Tokens: {len(run.generated_token_ids)}, First match layer: {match_str}\n")
                    preview = run.actual_response[:80].replace('\n', ' ')
                    f.write(f"    Response: {preview}...\n\n")
        
        print(f"Saved overall summary: {summary_path}")
    
    def save_results_json(
        self,
        all_question_results: List[QuestionResults]
    ):
        """Save all results as JSON for programmatic analysis"""
        json_path = self.config.output_dir / "all_results.json"
        
        data = {
            "config": {
                "model_name": self.config.model_name,
                "enable_thinking": self.config.enable_thinking,
                "num_layers": self.num_layers,
                "num_runs": self.config.num_runs,
                "max_generation_tokens": self.config.max_generation_tokens,
            },
            "questions": []
        }
        
        for qr in all_question_results:
            q_data = {
                "question": qr.question,
                "question_idx": qr.question_idx,
                "runs": []
            }
            
            for run in qr.runs:
                run_data = {
                    "run_id": run.run_id,
                    "preset_name": run.preset_name,
                    "temperature": run.temperature,
                    "top_p": run.top_p,
                    "top_k": run.top_k,
                    "actual_response": run.actual_response,
                    "num_tokens": len(run.generated_token_ids),
                    "first_matching_layer": run.first_matching_layer,
                    "generated_token_ids": run.generated_token_ids,
                }
                q_data["runs"].append(run_data)
            
            data["questions"].append(q_data)
        
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved JSON results: {json_path}")
    
    def run(
        self,
        presets: Optional[List[str]] = None,
        num_runs_per_preset: int = 1
    ):
        """
        Run the full analysis.
        
        Args:
            presets: List of preset names to use. If None, uses config's preset or "balanced"
            num_runs_per_preset: Number of runs for each preset
        """
        print("=" * 60)
        print("LAYER-BY-LAYER FULL GENERATION VIEWER")
        mode_str = "REASONING MODE" if self.config.enable_thinking else "NON-REASONING MODE"
        print(f"Mode: {mode_str}")
        print(f"Output: {self.config.output_dir}")
        print("=" * 60)
        
        if self.model is None:
            self.load_model()
        
        # Determine which presets to run
        if presets is None:
            if self.config.preset_name:
                presets = [self.config.preset_name]
            else:
                presets = ["balanced"]
        
        # Calculate total runs
        total_runs = len(presets) * num_runs_per_preset
        print(f"\nPresets: {presets}")
        print(f"Runs per preset: {num_runs_per_preset}")
        print(f"Total runs per question: {total_runs}")
        
        all_question_results = []
        
        for q_idx, question in enumerate(self.config.sample_questions):
            print(f"\n{'='*60}")
            print(f"QUESTION {q_idx + 1}/{len(self.config.sample_questions)}: {question}")
            print("=" * 60)
            
            # Create question directory
            question_dirname = self._get_safe_question_dirname(question, q_idx)
            question_dir = self.config.output_dir / question_dirname
            question_dir.mkdir(parents=True, exist_ok=True)
            
            runs = []
            run_id = 1
            
            for preset_name in presets:
                preset = SAMPLING_PRESETS.get(preset_name)
                if preset is None:
                    print(f"  Warning: Unknown preset '{preset_name}', skipping")
                    continue
                
                for run_num in range(num_runs_per_preset):
                    print(f"\n  Run {run_id}: {preset_name} (temp={preset.temperature}, top_p={preset.top_p}, top_k={preset.top_k})")
                    
                    response, layer_preds, token_ids = self.generate_with_layer_tracking(
                        question,
                        temperature=preset.temperature,
                        top_p=preset.top_p,
                        top_k=preset.top_k
                    )
                    
                    first_match = self._calculate_first_matching_layer(layer_preds, token_ids)
                    
                    run_result = RunResult(
                        run_id=run_id,
                        preset_name=preset_name,
                        temperature=preset.temperature,
                        top_p=preset.top_p,
                        top_k=preset.top_k,
                        actual_response=response,
                        generated_token_ids=token_ids,
                        layer_predictions=layer_preds,
                        first_matching_layer=first_match
                    )
                    runs.append(run_result)
                    
                    # Save run files
                    pred_file, full_file = self.save_run_files(question_dir, run_result)
                    
                    match_str = f"Layer {first_match}" if first_match is not None else "None"
                    print(f"    Generated {len(token_ids)} tokens, first match: {match_str}")
                    print(f"    Saved: {pred_file}, {full_file}")
                    
                    run_id += 1
            
            # Save question comparison
            self.save_question_comparison(question_dir, question, runs)
            print(f"\n  Saved comparison.txt")
            
            all_question_results.append(QuestionResults(
                question=question,
                question_idx=q_idx,
                runs=runs
            ))
        
        # Save overall summary and JSON
        self.save_overall_summary(all_question_results)
        self.save_results_json(all_question_results)
        
        print("\n" + "=" * 60)
        print(f"COMPLETE - Check {self.config.output_dir}/ for output files")
        print("=" * 60)
        
        return all_question_results


def main():
    """Run with all presets, 2 runs each for comparison"""
    config = ModelViewConfig()
    viewer = LayerByLayerFullViewer(config)
    
    # Run all 4 presets with 2 runs each = 8 runs per question
    return viewer.run(
        presets=["deterministic", "balanced", "creative", "chaotic"],
        num_runs_per_preset=2
    )


if __name__ == "__main__":
    main()
