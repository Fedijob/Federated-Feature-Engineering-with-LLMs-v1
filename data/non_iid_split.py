# data/non_iid_split.py
# ─────────────────────────────────────────────────────
# Splits data across multiple clients using a Dirichlet
# distribution to simulate real-world non-IID conditions.
# ─────────────────────────────────────────────────────

import numpy as np
from config import NUM_CLIENTS, ALPHA, RANDOM_SEED
from utils.logger import log


def non_iid_split(X, y):
    '''
    Split dataset across clients with non-IID class distributions.
    
    Args:
        X: Feature matrix, shape (num_samples, num_features)
        y: Labels array, shape (num_samples,)
    
    Returns:
        List of (X_client, y_client) tuples, one per client
    '''
    np.random.seed(RANDOM_SEED)  # Fix randomness for reproducibility
    
    # Find the unique class labels (in our case: 0 and 1)
    classes = np.unique(y)
    num_classes = len(classes)
    
    # Group sample indices by class
    # class_indices[0] = indices of all samples where y=0
    # class_indices[1] = indices of all samples where y=1
    class_indices = {c: np.where(y == c)[0] for c in classes}
    
    # Shuffle indices within each class to randomise assignment
    for c in classes:
        np.random.shuffle(class_indices[c])
    
    # Initialise empty list for each client
    client_indices = [[] for _ in range(NUM_CLIENTS)]
    
    # For each class, decide how to distribute samples across clients
    for c in classes:
        indices = class_indices[c]  # All sample indices for this class
        n = len(indices)            # Total samples in this class
        
        # Sample proportions from a Dirichlet distribution
        # np.repeat(ALPHA, NUM_CLIENTS) creates [ALPHA, ALPHA, ALPHA, ...]
        # np.random.dirichlet returns NUM_CLIENTS numbers that sum to 1
        # Low ALPHA (e.g. 0.1): one client gets most, others get very little
        # High ALPHA (e.g. 10): all clients get roughly equal amounts
        proportions = np.random.dirichlet(np.repeat(ALPHA, NUM_CLIENTS))
        
        # Convert proportions to actual counts
        counts = (proportions * n).astype(int)
        
        # Fix rounding: last client gets remaining samples
        counts[-1] = n - counts[:-1].sum()
        
        # Assign indices to each client
        start = 0
        for client_id, count in enumerate(counts):
            end = start + count
            client_indices[client_id].extend(indices[start:end])
            start = end
    
    # Build the final list of (X, y) pairs for each client
    client_datasets = []
    for client_id in range(NUM_CLIENTS):
        idx = client_indices[client_id]
        client_datasets.append((X[idx], y[idx]))
        pos_rate = y[idx].mean()
        log(f'Client {client_id}: {len(idx)} samples | {pos_rate:.1%} positive class')
    
    return client_datasets
