# experiments/run_baseline.py
# ─────────────────────────────────────────────────────
# Runs the FedAvg baseline experiment (no LLM features).
# This is our control — the 'before' result we compare against.
# ─────────────────────────────────────────────────────

import json, os
from data.prepare_data import load_and_prepare
from data.non_iid_split import non_iid_split
from fl.server import run_federated_training
from config import RESULTS_PATH, FEATURE_COLS
from utils.logger import log

os.makedirs(RESULTS_PATH, exist_ok=True)

def run_baseline():
    log('=== RUNNING BASELINE EXPERIMENT (FedAvg, no LLM) ===')
    
    # Step 1: Load and prepare data
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare()
    
    # Step 2: Split training data across clients (non-IID)
    client_datasets = non_iid_split(X_train, y_train)
    
    # Step 3: Run federated training
    input_dim = X_train.shape[1]  # Number of features
    model, metrics = run_federated_training(client_datasets, X_test, y_test, input_dim)
    
    # Step 4: Save results
    with open(f'{RESULTS_PATH}baseline_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    log(f'Results saved to {RESULTS_PATH}baseline_metrics.json')
    
    final = metrics[-1]
    log(f'FINAL BASELINE: Accuracy={final["accuracy"]:.4f}, F1={final["f1"]:.4f}, AUC={final["auc"]:.4f}')
    return metrics

if __name__ == '__main__':
    run_baseline()
