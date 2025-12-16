"""
Main experiment runner for Qwen3 Reasoning Direction experiments.

EXPERIMENTS (following R1D1 paper):
1. Extract activations during generation in both modes
2. Compute reasoning direction (thinking - nothinking)
3. Test interventions:
   - On THINKING mode: Can we enhance/suppress reasoning?
   - On NON-THINKING mode: Can we induce reasoning?

USAGE:
    python run_experiment.py --quick --device mps  # Quick test
    python run_experiment.py --device mps          # Full run
"""
import argparse
from pathlib import Path

from config import ExperimentConfig, DEFAULT_CONFIG


def run_extraction(config: ExperimentConfig):
    """Phase 1: Extract activations"""
    from extract_activations import ActivationExtractor
    
    print("\n" + "="*60)
    print("PHASE 1: ACTIVATION EXTRACTION")
    print("="*60)
    
    extractor = ActivationExtractor(config)
    prompts = config.data.toy_problems
    
    print(f"Extracting activations for {len(prompts)} prompts")
    print(f"Will generate COMPLETE responses in both think/no-think modes")
    
    capture = extractor.extract_all_activations(
        prompts=prompts,
        layers=config.extraction.layers_to_extract,
    )
    
    extractor.save_activations(capture, "toy_activations.npz")
    return capture


def run_direction_calculation(config: ExperimentConfig):
    """Phase 2: Calculate reasoning direction"""
    from extract_activations import ActivationExtractor
    from calculate_direction import DirectionCalculator
    
    print("\n" + "="*60)
    print("PHASE 2: DIRECTION CALCULATION")
    print("="*60)
    
    extractor = ActivationExtractor(config)
    
    try:
        capture = extractor.load_activations("toy_activations.npz")
        print("Loaded activations from cache")
    except FileNotFoundError:
        print("No cached activations, running extraction...")
        capture = run_extraction(config)
    
    calculator = DirectionCalculator(config)
    direction = calculator.compute_direction(capture)
    calculator.analyze_direction(direction)
    calculator.save_directions(direction, "reasoning_direction.json")
    
    return direction


def run_interventions(config: ExperimentConfig, quick: bool = False):
    """Phase 3: Run intervention experiments"""
    from calculate_direction import DirectionCalculator
    from intervention import ReasoningIntervenor, print_sample_results
    
    print("\n" + "="*60)
    print("PHASE 3: INTERVENTION EXPERIMENTS")
    print("="*60)
    
    calculator = DirectionCalculator(config)
    
    try:
        direction = calculator.load_directions("reasoning_direction.json")
        print("Loaded reasoning direction")
    except FileNotFoundError:
        print("No direction found, running calculation...")
        direction = run_direction_calculation(config)
    
    intervenor = ReasoningIntervenor(config)
    
    if quick:
        prompts = config.data.toy_problems[:config.intervention.quick_num_prompts]
        layers = config.intervention.quick_layers
        strengths = config.intervention.quick_strengths
    else:
        prompts = config.data.toy_problems
        layers = config.intervention.intervention_layers
        strengths = config.intervention.strengths
    
    print(f"\nExperiment configuration:")
    print(f"  Prompts: {len(prompts)}")
    print(f"  Layers: {layers}")
    print(f"  Strengths: {strengths}")
    print(f"  Total conditions per mode: {len(layers) * len(strengths)}")
    total_gens = len(prompts) * (2 + 2 * len(layers) * len(strengths))
    print(f"  Total generations: {total_gens}")
    
    results = intervenor.run_full_experiment(
        prompts=prompts,
        direction=direction,
        layers=layers,
        strengths=strengths
    )
    
    print_sample_results(results)
    
    return results


def run_evaluation(config: ExperimentConfig, results=None):
    """Phase 4: Evaluate and visualize"""
    from evaluate import ResultsEvaluator
    
    print("\n" + "="*60)
    print("PHASE 4: EVALUATION")
    print("="*60)
    
    if results is None:
        print("No results provided, running interventions...")
        results = run_interventions(config)
    
    evaluator = ResultsEvaluator(config)
    
    # Generate report
    report = evaluator.generate_report(results)
    print(report)
    
    # Save report
    report_path = config.output_dir / "experiment_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nSaved: {report_path}")
    
    # Save all generations
    evaluator.save_all_generations(results, config.output_dir)
    
    # Save JSON
    evaluator.save_evaluation(results, "evaluation_results.json")
    
    # Generate plots
    evaluator.plot_thinking_mode_effects(
        results,
        save_path=config.output_dir / "effects_thinking_mode.png"
    )
    evaluator.plot_nothinking_mode_effects(
        results,
        save_path=config.output_dir / "effects_nothinking_mode.png"
    )
    evaluator.plot_heatmaps(results, config.output_dir)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Qwen3 Reasoning Direction Experiments")
    
    parser.add_argument(
        "--phase",
        choices=["extract", "direction", "intervene", "evaluate", "full"],
        default="full",
        help="Which phase to run"
    )
    parser.add_argument("--quick", action="store_true", help="Quick test mode")
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    
    args = parser.parse_args()
    
    config = DEFAULT_CONFIG
    config.device = args.device
    
    print("="*60)
    print("QWEN3 REASONING DIRECTION EXPERIMENT")
    print("="*60)
    print(f"Model: {config.model.model_name}")
    print(f"Device: {config.device}")
    print(f"Phase: {args.phase}")
    print(f"Quick mode: {args.quick}")
    
    if args.quick:
        print(f"\nQUICK MODE settings:")
        print(f"  Prompts: {config.intervention.quick_num_prompts}")
        print(f"  Layers: {config.intervention.quick_layers}")
        print(f"  Strengths: {config.intervention.quick_strengths}")
    
    results = None
    
    if args.phase == "extract" or args.phase == "full":
        run_extraction(config)
    
    if args.phase == "direction" or args.phase == "full":
        run_direction_calculation(config)
    
    if args.phase == "intervene" or args.phase == "full":
        results = run_interventions(config, quick=args.quick)
    
    if args.phase == "evaluate" or args.phase == "full":
        run_evaluation(config, results)
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    print(f"\nOutput directory: {config.output_dir}")
    print("\nFiles generated:")
    print("  - experiment_report.txt")
    print("  - evaluation_results.json")
    print("  - generations/          (all text outputs)")
    print("  - effects_thinking_mode.png")
    print("  - effects_nothinking_mode.png")
    print("  - heatmap_thinking.png")
    print("  - heatmap_nothinking.png")


if __name__ == "__main__":
    main()
