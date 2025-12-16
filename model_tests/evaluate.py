"""
Evaluate intervention results and generate visualizations.

Handles results from both thinking and non-thinking mode experiments.
"""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json

from config import ExperimentConfig, DEFAULT_CONFIG
from intervention import InterventionResults, GenerationResult


@dataclass
class MetricsSummary:
    """Summary statistics for a condition"""
    mean_total_tokens: float
    std_total_tokens: float
    mean_thinking_tokens: float
    std_thinking_tokens: float
    mean_answer_tokens: float
    std_answer_tokens: float
    thinking_rate: float


class ResultsEvaluator:
    """Evaluate intervention results and generate analysis."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        
    def compute_metrics(self, results: List[GenerationResult]) -> MetricsSummary:
        """Compute summary metrics for a list of results"""
        if not results:
            return MetricsSummary(0, 0, 0, 0, 0, 0, 0)
            
        total_tokens = [r.total_tokens for r in results]
        thinking_tokens = [r.thinking_tokens for r in results]
        answer_tokens = [r.answer_tokens for r in results]
        has_thinking = [r.has_thinking for r in results]
        
        return MetricsSummary(
            mean_total_tokens=np.mean(total_tokens),
            std_total_tokens=np.std(total_tokens),
            mean_thinking_tokens=np.mean(thinking_tokens),
            std_thinking_tokens=np.std(thinking_tokens),
            mean_answer_tokens=np.mean(answer_tokens),
            std_answer_tokens=np.std(answer_tokens),
            thinking_rate=np.mean(has_thinking)
        )
    
    def compute_diff(
        self,
        baseline: List[GenerationResult],
        intervention: List[GenerationResult]
    ) -> Dict[str, float]:
        """Compute difference between baseline and intervention"""
        baseline_m = self.compute_metrics(baseline)
        intervention_m = self.compute_metrics(intervention)
        
        return {
            "total_diff": intervention_m.mean_total_tokens - baseline_m.mean_total_tokens,
            "thinking_diff": intervention_m.mean_thinking_tokens - baseline_m.mean_thinking_tokens,
            "answer_diff": intervention_m.mean_answer_tokens - baseline_m.mean_answer_tokens,
            "rate_diff": intervention_m.thinking_rate - baseline_m.thinking_rate,
        }
    
    def save_all_generations(self, results: InterventionResults, output_dir: Path):
        """Save all generation outputs to files"""
        gen_dir = output_dir / "generations"
        gen_dir.mkdir(parents=True, exist_ok=True)
        
        def save_results_to_file(result_list: List[GenerationResult], filename: str, title: str):
            filepath = gen_dir / filename
            with open(filepath, "w") as f:
                f.write("=" * 80 + "\n")
                f.write(f"{title}\n")
                f.write("=" * 80 + "\n\n")
                
                for i, result in enumerate(result_list):
                    f.write(f"{'='*60}\n")
                    f.write(f"PROMPT {i+1}: {result.prompt}\n")
                    f.write(f"{'='*60}\n")
                    f.write(f"Mode: {result.base_mode}\n")
                    f.write(f"Has thinking: {result.has_thinking}\n")
                    f.write(f"Thinking tokens: {result.thinking_tokens}\n")
                    f.write(f"Answer tokens: {result.answer_tokens}\n")
                    f.write(f"Total tokens: {result.total_tokens}\n")
                    f.write(f"\n--- FULL RESPONSE ---\n")
                    f.write(result.response)
                    f.write("\n\n" + "-"*80 + "\n\n")
        
        # Save baselines
        save_results_to_file(
            results.thinking_baseline, 
            "baseline_thinking.txt",
            "BASELINE: Thinking Mode (no intervention)"
        )
        save_results_to_file(
            results.nothinking_baseline,
            "baseline_nothinking.txt", 
            "BASELINE: Non-Thinking Mode (no intervention)"
        )
        
        # Save thinking mode interventions
        for (layer, strength), layer_results in results.thinking_interventions.items():
            save_results_to_file(
                layer_results,
                f"thinking_L{layer}_s{strength:+.2f}.txt",
                f"THINKING MODE: Layer {layer}, Strength {strength:+.2f}"
            )
        
        # Save non-thinking mode interventions
        for (layer, strength), layer_results in results.nothinking_interventions.items():
            save_results_to_file(
                layer_results,
                f"nothinking_L{layer}_s{strength:+.2f}.txt",
                f"NON-THINKING MODE: Layer {layer}, Strength {strength:+.2f}"
            )
        
        print(f"Saved all generations to {gen_dir}")
    
    def generate_report(self, results: InterventionResults) -> str:
        """Generate a comprehensive text report"""
        lines = [
            "=" * 80,
            "REASONING DIRECTION INTERVENTION REPORT",
            "=" * 80,
            "",
        ]
        
        # Baselines
        think_baseline = self.compute_metrics(results.thinking_baseline)
        nothink_baseline = self.compute_metrics(results.nothinking_baseline)
        
        lines.extend([
            "BASELINES:",
            "",
            "  Thinking Mode (enable_thinking=True):",
            f"    Mean total tokens: {think_baseline.mean_total_tokens:.1f}",
            f"    Mean thinking tokens: {think_baseline.mean_thinking_tokens:.1f}",
            f"    Thinking rate: {think_baseline.thinking_rate:.2%}",
            "",
            "  Non-Thinking Mode (enable_thinking=False):",
            f"    Mean total tokens: {nothink_baseline.mean_total_tokens:.1f}",
            f"    Mean thinking tokens: {nothink_baseline.mean_thinking_tokens:.1f}",
            f"    Thinking rate: {nothink_baseline.thinking_rate:.2%}",
            "",
        ])
        
        # Thinking mode interventions
        lines.extend([
            "=" * 60,
            "INTERVENTIONS ON THINKING MODE",
            "(Can we enhance or suppress reasoning?)",
            "=" * 60,
            "",
        ])
        
        by_layer = {}
        for (layer, strength), layer_results in results.thinking_interventions.items():
            if layer not in by_layer:
                by_layer[layer] = []
            diff = self.compute_diff(results.thinking_baseline, layer_results)
            by_layer[layer].append((strength, diff))
        
        for layer in sorted(by_layer.keys()):
            lines.append(f"  Layer {layer}:")
            for strength, diff in sorted(by_layer[layer], key=lambda x: x[0]):
                lines.append(
                    f"    s={strength:+.2f}: "
                    f"Δthinking={diff['thinking_diff']:+.0f}, "
                    f"Δtotal={diff['total_diff']:+.0f}, "
                    f"Δrate={diff['rate_diff']:+.0%}"
                )
            lines.append("")
        
        # Non-thinking mode interventions
        lines.extend([
            "=" * 60,
            "INTERVENTIONS ON NON-THINKING MODE",
            "(Can we INDUCE reasoning? Paper found this doesn't work)",
            "=" * 60,
            "",
        ])
        
        by_layer = {}
        for (layer, strength), layer_results in results.nothinking_interventions.items():
            if layer not in by_layer:
                by_layer[layer] = []
            diff = self.compute_diff(results.nothinking_baseline, layer_results)
            metrics = self.compute_metrics(layer_results)
            by_layer[layer].append((strength, diff, metrics))
        
        for layer in sorted(by_layer.keys()):
            lines.append(f"  Layer {layer}:")
            for strength, diff, metrics in sorted(by_layer[layer], key=lambda x: x[0]):
                lines.append(
                    f"    s={strength:+.2f}: "
                    f"thinking_rate={metrics.thinking_rate:.0%}, "
                    f"Δtotal={diff['total_diff']:+.0f}"
                )
            lines.append("")
        
        return "\n".join(lines)
    
    def plot_thinking_mode_effects(
        self,
        results: InterventionResults,
        save_path: Optional[Path] = None
    ):
        """Plot effects of interventions on thinking mode"""
        layers = sorted(set(l for l, s in results.thinking_interventions.keys()))
        strengths = sorted(set(s for l, s in results.thinking_interventions.keys()))
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Thinking token difference by layer for each strength
        ax1 = axes[0]
        colors = plt.cm.coolwarm(np.linspace(0, 1, len(strengths)))
        
        for idx, strength in enumerate(strengths):
            thinking_diffs = []
            layer_list = []
            
            for layer in layers:
                key = (layer, strength)
                if key in results.thinking_interventions:
                    diff = self.compute_diff(
                        results.thinking_baseline,
                        results.thinking_interventions[key]
                    )
                    thinking_diffs.append(diff["thinking_diff"])
                    layer_list.append(layer)
            
            ax1.plot(layer_list, thinking_diffs, 'o-', 
                    color=colors[idx], label=f's={strength:+.2f}',
                    markersize=6, linewidth=2)
        
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax1.set_xlabel('Layer')
        ax1.set_ylabel('Δ Thinking Tokens')
        ax1.set_title('Thinking Mode: Effect on Reasoning')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Plot 2: Thinking rate change
        ax2 = axes[1]
        
        for idx, strength in enumerate(strengths):
            rates = []
            layer_list = []
            
            for layer in layers:
                key = (layer, strength)
                if key in results.thinking_interventions:
                    metrics = self.compute_metrics(results.thinking_interventions[key])
                    rates.append(metrics.thinking_rate)
                    layer_list.append(layer)
            
            ax2.plot(layer_list, rates, 'o-',
                    color=colors[idx], label=f's={strength:+.2f}',
                    markersize=6, linewidth=2)
        
        baseline_rate = self.compute_metrics(results.thinking_baseline).thinking_rate
        ax2.axhline(y=baseline_rate, color='black', linestyle='--', 
                   label=f'Baseline ({baseline_rate:.0%})')
        ax2.set_xlabel('Layer')
        ax2.set_ylabel('Thinking Rate')
        ax2.set_title('Thinking Mode: Thinking Presence')
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        plt.close(fig)
    
    def plot_nothinking_mode_effects(
        self,
        results: InterventionResults,
        save_path: Optional[Path] = None
    ):
        """Plot effects of interventions on non-thinking mode"""
        layers = sorted(set(l for l, s in results.nothinking_interventions.keys()))
        strengths = sorted(set(s for l, s in results.nothinking_interventions.keys()))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = plt.cm.coolwarm(np.linspace(0, 1, len(strengths)))
        
        for idx, strength in enumerate(strengths):
            rates = []
            layer_list = []
            
            for layer in layers:
                key = (layer, strength)
                if key in results.nothinking_interventions:
                    metrics = self.compute_metrics(results.nothinking_interventions[key])
                    rates.append(metrics.thinking_rate)
                    layer_list.append(layer)
            
            ax.plot(layer_list, rates, 'o-',
                   color=colors[idx], label=f's={strength:+.2f}',
                   markersize=8, linewidth=2)
        
        ax.axhline(y=0, color='black', linestyle='--', label='Baseline (0%)')
        ax.set_xlabel('Layer')
        ax.set_ylabel('Thinking Rate')
        ax.set_title('Non-Thinking Mode: Can We Induce Reasoning?')
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        plt.close(fig)
    
    def plot_heatmaps(
        self,
        results: InterventionResults,
        output_dir: Path
    ):
        """Create heatmaps for both modes"""
        for mode, interventions, baseline, title in [
            ("thinking", results.thinking_interventions, results.thinking_baseline, "Thinking Mode"),
            ("nothinking", results.nothinking_interventions, results.nothinking_baseline, "Non-Thinking Mode"),
        ]:
            if not interventions:
                continue
                
            layers = sorted(set(l for l, s in interventions.keys()))
            strengths = sorted(set(s for l, s in interventions.keys()))
            
            matrix = np.zeros((len(layers), len(strengths)))
            
            for i, layer in enumerate(layers):
                for j, strength in enumerate(strengths):
                    key = (layer, strength)
                    if key in interventions:
                        diff = self.compute_diff(baseline, interventions[key])
                        matrix[i, j] = diff["thinking_diff"]
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto')
            cbar = ax.figure.colorbar(im, ax=ax)
            cbar.ax.set_ylabel('Δ Thinking Tokens', rotation=-90, va="bottom")
            
            ax.set_xticks(np.arange(len(strengths)))
            ax.set_yticks(np.arange(len(layers)))
            ax.set_xticklabels([f'{s:+.2f}' for s in strengths])
            ax.set_yticklabels(layers)
            
            ax.set_xlabel('Strength')
            ax.set_ylabel('Layer')
            ax.set_title(f'{title}: Δ Thinking Tokens')
            
            for i in range(len(layers)):
                for j in range(len(strengths)):
                    ax.text(j, i, f'{matrix[i, j]:.0f}',
                           ha="center", va="center", color="black", fontsize=9)
            
            plt.tight_layout()
            plt.savefig(output_dir / f"heatmap_{mode}.png", dpi=150, bbox_inches='tight')
            print(f"Saved: heatmap_{mode}.png")
            plt.close(fig)
    
    def save_evaluation(self, results: InterventionResults, filename: str):
        """Save evaluation to JSON"""
        evaluation = {
            "thinking_baseline": self.compute_metrics(results.thinking_baseline).__dict__,
            "nothinking_baseline": self.compute_metrics(results.nothinking_baseline).__dict__,
            "thinking_interventions": {},
            "nothinking_interventions": {},
        }
        
        for (layer, strength), layer_results in results.thinking_interventions.items():
            key = f"L{layer}_s{strength}"
            evaluation["thinking_interventions"][key] = {
                "layer": layer,
                "strength": strength,
                "metrics": self.compute_metrics(layer_results).__dict__,
                "diff": self.compute_diff(results.thinking_baseline, layer_results)
            }
        
        for (layer, strength), layer_results in results.nothinking_interventions.items():
            key = f"L{layer}_s{strength}"
            evaluation["nothinking_interventions"][key] = {
                "layer": layer,
                "strength": strength,
                "metrics": self.compute_metrics(layer_results).__dict__,
                "diff": self.compute_diff(results.nothinking_baseline, layer_results)
            }
        
        output_path = self.config.output_dir / filename
        with open(output_path, "w") as f:
            json.dump(evaluation, f, indent=2)
        
        print(f"Saved: {output_path}")


def main():
    from intervention import main as intervention_main
    
    config = DEFAULT_CONFIG
    results = intervention_main()
    
    evaluator = ResultsEvaluator(config)
    
    report = evaluator.generate_report(results)
    print(report)
    
    report_path = config.output_dir / "experiment_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    
    evaluator.save_all_generations(results, config.output_dir)
    evaluator.save_evaluation(results, "evaluation_results.json")
    
    evaluator.plot_thinking_mode_effects(
        results, 
        save_path=config.output_dir / "effects_thinking_mode.png"
    )
    evaluator.plot_nothinking_mode_effects(
        results,
        save_path=config.output_dir / "effects_nothinking_mode.png"
    )
    evaluator.plot_heatmaps(results, config.output_dir)


if __name__ == "__main__":
    main()
