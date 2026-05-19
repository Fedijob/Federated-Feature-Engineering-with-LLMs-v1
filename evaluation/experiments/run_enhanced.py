# experiments/run_enhanced.py
# ─────────────────────────────────────────────────────
# Runs the full LLM-enhanced federated learning experiment.
# This is our main contribution — the 'after' result.
# ─────────────────────────────────────────────────────

import json, os
from data.prepare_data import load_and_prepare
from data.non_iid_split import non_iid_split
from llm.feature_selector import collect_all_proposals, rank_and_select
from llm.feature_applicator import apply_features
from fl.server import run_federated_training
from config import RESULTS_PATH
from utils.logger import log

os.makedirs(RESULTS_PATH, exist_ok=True)

def run_enhanced():
    log('=== RUNNING LLM-ENHANCED EXPERIMENT ===')
    
    # Step 1: Load and prepare data
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare()
    
    # Step 2: Split training data across clients (non-IID)
    client_datasets = non_iid_split(X_train, y_train)
    
    # Step 3: LLM generates feature proposals for each client
    all_proposals = collect_all_proposals(client_datasets, feature_names)
    
    # Step 4: Server ranks and selects the best features
    selected_features = rank_and_select(all_proposals, X_train, y_train, feature_names)
    
    if not selected_features:
        log('No features selected — check your API key and try again', level='ERROR')
        return []
    
    # Step 5: Apply selected features to all client datasets
    # Each client receives the feature DEFINITIONS (not each other's data)
    enhanced_clients = []
    for X_local, y_local in client_datasets:
        X_enh, _ = apply_features(X_local, feature_names, selected_features)
        enhanced_clients.append((X_enh, y_local))
    
    # Apply same features to test set (for consistent evaluation)
    X_test_enh, enh_feature_names = apply_features(X_test, feature_names, selected_features)
    
    # Step 6: Run FL training with enhanced features
    input_dim = X_test_enh.shape[1]
    model, metrics = run_federated_training(enhanced_clients, X_test_enh, y_test, input_dim)
    
    # Step 7: Save results
    with open(f'{RESULTS_PATH}enhanced_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(f'{RESULTS_PATH}selected_features.json', 'w') as f:
        json.dump(selected_features, f, indent=2)
    
    final = metrics[-1]
    log(f'FINAL ENHANCED: Accuracy={final["accuracy"]:.4f}, F1={final["f1"]:.4f}, AUC={final["auc"]:.4f}')
    return metrics

if __name__ == '__main__':
    run_enhanced()
