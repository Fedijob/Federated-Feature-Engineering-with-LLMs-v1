# fl/server.py
# ─────────────────────────────────────────────────────
# Runs the federated learning training loop.
# Acts as the central server that coordinates clients.
# ─────────────────────────────────────────────────────

from models.tabular_net import TabularNet
from fl.client import local_train
from fl.fedavg import federated_average
from evaluation.metrics import evaluate_model
from config import NUM_ROUNDS
from utils.logger import log


def run_federated_training(client_datasets, X_test, y_test, input_dim):
    '''
    Run the complete federated learning training process.
    
    Args:
        client_datasets: List of (X, y) tuples, one per client
        X_test, y_test:  Held-out test data for evaluation
        input_dim:       Number of input features
    
    Returns:
        global_model:   The final trained global model
        round_metrics:  List of metric dicts, one per round
    '''
    log(f'Starting FL training with {len(client_datasets)} clients, {NUM_ROUNDS} rounds')
    
    # Create the initial global model with random weights
    global_model = TabularNet(input_dim)
    round_metrics = []
    
    for round_num in range(1, NUM_ROUNDS + 1):
        log(f'--- Round {round_num}/{NUM_ROUNDS} ---')
        
        client_weights = []   # Collect updated weights from each client
        client_sizes   = []   # Collect number of samples from each client
        
        # Each client trains locally and returns updated weights
        for client_id, (X_local, y_local) in enumerate(client_datasets):
            weights, n_samples = local_train(
                global_model.state_dict(),  # Send current global weights
                X_local,
                y_local,
                TabularNet,
                input_dim
            )
            client_weights.append(weights)
            client_sizes.append(n_samples)
            log(f'  Client {client_id} trained on {n_samples} samples')
        
        # Aggregate: combine all client weights into one global model
        averaged_weights = federated_average(client_weights, client_sizes)
        global_model.load_state_dict(averaged_weights)
        
        # Evaluate the global model on the held-out test set
        metrics = evaluate_model(global_model, X_test, y_test)
        round_metrics.append(metrics)
        
        log(f'  Round {round_num} results: Accuracy={metrics["accuracy"]:.4f}, F1={metrics["f1"]:.4f}, AUC={metrics["auc"]:.4f}')
    
    log('Federated training complete!')
    return global_model, round_metrics
