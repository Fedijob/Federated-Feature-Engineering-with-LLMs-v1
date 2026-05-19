# fl/fedavg.py
# ─────────────────────────────────────────────────────
# Implements the FedAvg aggregation algorithm.
# Takes model weights from all clients, returns one
# averaged set of weights for the global model.
# ─────────────────────────────────────────────────────

import torch


def federated_average(client_weights, client_sizes):
    '''
    Compute a weighted average of client model weights.
    Clients with more data get a higher weight in the average.
    
    Args:
        client_weights: List of state_dicts (one per client)
        client_sizes:   List of ints (number of samples per client)
    
    Returns:
        averaged_weights: A single state_dict with the averaged parameters
    '''
    
    # Total number of samples across all clients
    total_samples = sum(client_sizes)
    
    # Initialise the averaged weights dictionary
    # We will fill it layer by layer
    averaged_weights = {}
    
    # Iterate over each parameter (layer) in the model
    # client_weights[0].keys() gives layer names like:
    # 'network.0.weight', 'network.0.bias', 'network.3.weight', etc.
    for param_name in client_weights[0].keys():
        
        # Stack all clients' values for this parameter into one tensor
        # then compute a weighted average
        weighted_sum = torch.zeros_like(client_weights[0][param_name].float())
        
        for client_weight, num_samples in zip(client_weights, client_sizes):
            # Weight each client's contribution by its proportion of total data
            proportion = num_samples / total_samples
            weighted_sum += client_weight[param_name].float() * proportion
        
        averaged_weights[param_name] = weighted_sum
    
    return averaged_weights
