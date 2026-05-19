

import matplotlib.pyplot as plt
import os
from config import RESULTS_PATH

# Create results folder if it does not exist
os.makedirs(RESULTS_PATH, exist_ok=True)


def plot_learning_curves(baseline_metrics, enhanced_metrics):
    '''Plot accuracy over FL rounds for both models.'''
    rounds = range(1, len(baseline_metrics) + 1)
    
    baseline_acc = [m['accuracy'] for m in baseline_metrics]
    enhanced_acc = [m['accuracy'] for m in enhanced_metrics]
    
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, baseline_acc, 'b-o', label='FedAvg Baseline', linewidth=2.5, markersize=6)
    plt.plot(rounds, enhanced_acc, 'r-s', label='LLM-Enhanced FL', linewidth=2.5, markersize=6)
    plt.xlabel('Communication Round', fontsize=13)
    plt.ylabel('Test Accuracy', fontsize=13)
    plt.title('Federated Learning: Accuracy per Round', fontsize=15, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.ylim([0.7, 0.92])
    plt.tight_layout()
    plt.savefig(f'{RESULTS_PATH}learning_curves.png', dpi=150)
    plt.show()
    print(f'Saved: {RESULTS_PATH}learning_curves.png')


def plot_final_comparison(baseline_metrics, enhanced_metrics):
    '''Bar chart comparing final round metrics - one subplot per metric so all are visible.'''
    b = baseline_metrics[-1]
    e = enhanced_metrics[-1]

    metrics = {
        'Accuracy': (b['accuracy'], e['accuracy']),
        'F1 Score': (b['f1'],       e['f1']),
        'AUC-ROC':  (b['auc'],      e['auc']),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 6))
    fig.suptitle('Final Model Performance Comparison', fontsize=15, fontweight='bold')

    for ax, (metric_name, (b_val, e_val)) in zip(axes, metrics.items()):
        bars = ax.bar(['Baseline', 'LLM-Enhanced'], [b_val, e_val],
                      color=['steelblue', 'tomato'], width=0.5)

        # Start y-axis just below the lower bar so differences are clearly visible
        margin = 0.02
        y_min = max(0, min(b_val, e_val) - margin)
        y_max = max(b_val, e_val) + margin
        ax.set_ylim([y_min, y_max])

        # Label each bar with its exact value
        for bar, val in zip(bars, [b_val, e_val]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10)

        ax.set_title(metric_name, fontsize=13, fontweight='bold')
        ax.set_ylabel('Score', fontsize=11)
        ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{RESULTS_PATH}final_comparison.png', dpi=150)
    plt.show()
    print(f'Saved: {RESULTS_PATH}final_comparison.png')