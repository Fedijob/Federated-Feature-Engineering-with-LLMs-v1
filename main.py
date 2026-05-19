# main.py
# ─────────────────────────────────────────────────────
# Entry point for the entire project.
# Run this file to execute both experiments and produce
# all results and plots automatically.
# ─────────────────────────────────────────────────────
# HOW TO RUN:
#   python main.py
# ─────────────────────────────────────────────────────

import random
import numpy as np
import torch

from evaluation.experiments.run_baseline import run_baseline
from evaluation.experiments.run_enhanced import run_enhanced
from evaluation.experiments.run_ablation import run_ablation
from evaluation.plotting import plot_learning_curves, plot_final_comparison
from utils.logger import log

# ─────────────────────────────────────────────────────
# Fix all random seeds for full reproducibility.
# With these seeds set, every run produces identical results.
# ─────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def main():
    log('╔══════════════════════════════════════════════╗')
    log('║   LLM-Driven Federated Feature Engineering   ║')
    log('╚══════════════════════════════════════════════╝')
    log(f'Random seed: {SEED} (results are fully reproducible)')

    # Run Experiment 1: Plain FedAvg (no LLM)
    log('\n[EXPERIMENT 1/2] Running baseline...')
    baseline_metrics = run_baseline()

    # Run Experiment 2: LLM-enhanced FL
    log('\n[EXPERIMENT 2/2] Running LLM-enhanced FL...')
    enhanced_metrics = run_enhanced()

    # Run Experiment 3: Ablation study
    log('\n[EXPERIMENT 3/3] Running ablation study...')
    run_ablation()

    # Generate comparison plots
    log('\nGenerating plots...')
    plot_learning_curves(baseline_metrics, enhanced_metrics)
    plot_final_comparison(baseline_metrics, enhanced_metrics)

    # Print final summary
    b = baseline_metrics[-1]
    e = enhanced_metrics[-1]
    log('\n FINAL RESULTS')
    log(f'Metric         | Baseline | LLM-Enhanced | Improvement')
    log(f'Accuracy       | {b["accuracy"]:.4f}   | {e["accuracy"]:.4f}       | {(e["accuracy"]-b["accuracy"])*100:+.2f}%')
    log(f'F1 Score       | {b["f1"]:.4f}   | {e["f1"]:.4f}       | {(e["f1"]-b["f1"])*100:+.2f}%')
    log(f'AUC-ROC        | {b["auc"]:.4f}   | {e["auc"]:.4f}       | {(e["auc"]-b["auc"])*100:+.2f}%')
    log('═══════════════════════════════════════════════════')
    log('Done! Check the results/ folder for plots and metrics.')


if __name__ == '__main__':
    main()