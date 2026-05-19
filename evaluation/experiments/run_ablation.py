# experiments/run_ablation.py
# ─────────────────────────────────────────────────────
# Runs ablation experiments — tests different settings
# to understand what affects performance most.
# ─────────────────────────────────────────────────────

import json, os
import config  # Import whole config so we can modify it
from data.prepare_data import load_and_prepare
from data.non_iid_split import non_iid_split
from llm.feature_selector import collect_all_proposals, rank_and_select
from llm.feature_applicator import apply_features
from fl.server import run_federated_training
from utils.logger import log

RESULTS_PATH = config.RESULTS_PATH
os.makedirs(RESULTS_PATH, exist_ok=True)

def run_ablation():
    log('=== RUNNING ABLATION STUDY ===')
    
    # Load data once, reuse for all experiments
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare()
    
    ablation_results = {}
    
    # Test 1: Different non-IID levels (ALPHA values)
    # Lower alpha = more extreme non-IID distribution
    for alpha in [0.1, 0.5, 2.0]:
        log(f'--- Testing ALPHA={alpha} ---')
        config.ALPHA = alpha  # Temporarily change the setting
        client_datasets = non_iid_split(X_train, y_train)
        all_proposals = collect_all_proposals(client_datasets, feature_names)
        selected = rank_and_select(all_proposals, X_train, y_train, feature_names)
        enhanced_clients = []
        for X_local, y_local in client_datasets:
            X_enh, _ = apply_features(X_local, feature_names, selected)
            enhanced_clients.append((X_enh, y_local))
        X_test_enh, _ = apply_features(X_test, feature_names, selected)
        input_dim = X_test_enh.shape[1]
        _, metrics = run_federated_training(enhanced_clients, X_test_enh, y_test, input_dim)
        ablation_results[f'alpha_{alpha}'] = metrics[-1]
    
    # Reset alpha
    config.ALPHA = 0.5
    
    # Test 2: Different numbers of selected features
    client_datasets = non_iid_split(X_train, y_train)
    all_proposals = collect_all_proposals(client_datasets, feature_names)
    
    for top_k in [5, 10, 15]:
        log(f'--- Testing TOP_K={top_k} ---')
        config.TOP_K_FEATURES = top_k
        selected = rank_and_select(all_proposals, X_train, y_train, feature_names)
        enhanced_clients = []
        for X_local, y_local in client_datasets:
            X_enh, _ = apply_features(X_local, feature_names, selected)
            enhanced_clients.append((X_enh, y_local))
        X_test_enh, _ = apply_features(X_test, feature_names, selected)
        _, metrics = run_federated_training(enhanced_clients, X_test_enh, y_test, input_dim)
        ablation_results[f'top_k_{top_k}'] = metrics[-1]
    
    with open(f'{RESULTS_PATH}ablation_results.json', 'w') as f:
        json.dump(ablation_results, f, indent=2)
    
    log('Ablation study complete. Results:')
    for key, val in ablation_results.items():
        log(f'  {key}: accuracy={val["accuracy"]:.4f}, f1={val["f1"]:.4f}')

if __name__ == '__main__':
    run_ablation()
