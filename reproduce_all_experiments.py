"""
Master script to reproduce all experiments.

This script runs the complete experimental pipeline:
1. Train PPO and DQN with multiple random seeds
2. Evaluate all trained models
3. Generate visualizations
4. Run ablation study
5. Create comprehensive report

Usage:
    python reproduce_all_experiments.py
    python reproduce_all_experiments.py --quick  # Use fewer seeds for quick testing
"""

import argparse
import subprocess
import sys
from pathlib import Path
import yaml


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Reproduce all RL experiments"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: use fewer seeds (3 instead of 10)"
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training (use existing models)"
    )
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip ablation study"
    )

    return parser.parse_args()


def run_command(cmd, description):
    """
    Run a command and handle errors.

    Args:
        cmd: Command to run (list of strings)
        description: Description of the command
    """
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd, capture_output=False)

    if result.returncode != 0:
        print(f"\nError: {description} failed with return code {result.returncode}")
        sys.exit(1)


def main():
    """Main entry point."""
    args = parse_args()

    # Load experiment configuration
    with open("configs/experiment_config.yaml", 'r') as f:
        config = yaml.safe_load(f)

    # Determine seeds to use
    if args.quick:
        seeds = config['reproducibility']['seeds'][:3]
        print(f"\nQuick mode: using {len(seeds)} seeds: {seeds}")
    else:
        seeds = config['reproducibility']['seeds']
        print(f"\nFull mode: using {len(seeds)} seeds: {seeds}")

    algorithms = ["PPO", "DQN"]

    # Step 1: Training
    if not args.skip_training:
        print("\n" + "="*60)
        print("STEP 1: TRAINING")
        print("="*60)

        for algorithm in algorithms:
            for seed in seeds:
                cmd = [
                    sys.executable,
                    "experiments/01_train.py",
                    "--algorithm", algorithm,
                    "--seed", str(seed),
                ]

                if args.no_wandb:
                    cmd.append("--no-wandb")

                run_command(
                    cmd,
                    f"Training {algorithm} with seed {seed}"
                )

    # Step 2: Evaluation
    print("\n" + "="*60)
    print("STEP 2: EVALUATION")
    print("="*60)

    # Evaluate trained models
    for algorithm in algorithms:
        for seed in seeds:
            cmd = [
                sys.executable,
                "experiments/02_evaluate.py",
                "--algorithm", algorithm,
                "--seed", str(seed),
                "--n-episodes", "100",
            ]

            run_command(
                cmd,
                f"Evaluating {algorithm} with seed {seed}"
            )

    # Evaluate random baseline
    cmd = [
        sys.executable,
        "experiments/02_evaluate.py",
        "--algorithm", "RANDOM",
        "--seed", str(seeds[0]),
        "--n-episodes", "100",
    ]

    run_command(cmd, "Evaluating random policy baseline")

    # Step 3: Ablation Study
    if not args.skip_ablation:
        print("\n" + "="*60)
        print("STEP 3: ABLATION STUDY")
        print("="*60)

        ablation_seeds = seeds[:5] if len(seeds) >= 5 else seeds

        cmd = [
            sys.executable,
            "experiments/04_ablation_study.py",
            "--seeds"
        ] + [str(s) for s in ablation_seeds]

        run_command(cmd, "Running DQN ablation study")

    # Step 4: Visualization
    print("\n" + "="*60)
    print("STEP 4: VISUALIZATION")
    print("="*60)

    # Algorithm comparison
    cmd = [
        sys.executable,
        "experiments/03_visualize.py",
        "--type", "comparison",
        "--algorithms", "PPO", "DQN",
        "--seeds"
    ] + [str(s) for s in seeds]

    run_command(cmd, "Creating algorithm comparison plot")

    # Statistical comparison
    cmd = [
        sys.executable,
        "experiments/03_visualize.py",
        "--type", "statistical",
        "--algorithms", "PPO", "DQN",
        "--seeds"
    ] + [str(s) for s in seeds]

    run_command(cmd, "Creating statistical comparison plots")

    # Policy heatmaps
    for algorithm in algorithms:
        cmd = [
            sys.executable,
            "experiments/03_visualize.py",
            "--type", "policy_heatmap",
            "--algorithm", algorithm,
            "--seed", str(seeds[0]),
        ]

        run_command(cmd, f"Creating {algorithm} policy heatmap")

    # Final summary
    print("\n" + "="*60)
    print("EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nResults locations:")
    print("  - Trained models:    logs/models/")
    print("  - Evaluation data:   results/tables/")
    print("  - Visualizations:    results/figures/")
    print("  - TensorBoard logs:  logs/tensorboard/")
    print("\nTo view TensorBoard logs:")
    print("  tensorboard --logdir logs/tensorboard")
    print("\nNext steps:")
    print("  1. Review results in results/tables/")
    print("  2. Check visualizations in results/figures/")
    print("  3. Examine learning curves in TensorBoard")
    print("  4. Create final presentation/report")
    print()


if __name__ == "__main__":
    main()
