# fl/client.py
# ─────────────────────────────────────────────────────
# Handles local model training on a single client's data.
# In real FL, this would run on a phone or hospital server.
# In our simulation, we call this function once per client
# per communication round.
# ─────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.optim as optim  # optim = optimisation algorithms (e.g. Adam, SGD)
from torch.utils.data import DataLoader, TensorDataset
# DataLoader: batches your data and shuffles it during training
# TensorDataset: wraps numpy arrays into a PyTorch-compatible dataset

from config import LOCAL_EPOCHS, LEARNING_RATE, BATCH_SIZE


def local_train(global_weights, X_local, y_local, model_class, input_dim):
    '''
    Train a model locally on one client's data.
    
    Args:
        global_weights: The current global model's weights (a state_dict)
        X_local:        The client's feature matrix (numpy array)
        y_local:        The client's labels (numpy array)
        model_class:    The model class to instantiate (TabularNet)
        input_dim:      Number of input features
    
    Returns:
        updated_weights: The model weights after local training
        num_samples:     How many samples this client trained on
    '''
    
    # Create a new local model instance
    model = model_class(input_dim)
    
    # Load the global weights into the local model
    # This ensures all clients start each round with the same model
    model.load_state_dict(global_weights)
    
    # Convert numpy arrays to PyTorch tensors
    # PyTorch works with its own Tensor type, not numpy arrays
    X_tensor = torch.FloatTensor(X_local)   # Float32 tensor
    y_tensor = torch.FloatTensor(y_local)   # Float32 labels (needed for BCELoss)
    
    # Wrap in a Dataset and DataLoader for batching
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,  # Process BATCH_SIZE samples at a time
        shuffle=True            # Shuffle data each epoch to improve training
    )
    
    # Adam optimiser: updates model weights to reduce the loss
    # lr = learning rate: how big each weight update step is
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Binary Cross Entropy Loss: standard loss for binary classification
    # Measures how wrong the model's predictions are
    criterion = nn.BCELoss()
    
    # Set model to training mode (enables Dropout)
    model.train()
    
    # Train for LOCAL_EPOCHS passes over the local data
    for epoch in range(LOCAL_EPOCHS):
        for X_batch, y_batch in loader:
            # Zero gradients from previous batch
            # (PyTorch accumulates gradients by default — we reset each batch)
            optimizer.zero_grad()
            
            # Forward pass: compute predictions
            predictions = model(X_batch)
            
            # Compute loss: how wrong are the predictions?
            loss = criterion(predictions, y_batch)
            
            # Backward pass: compute gradients (how to adjust weights)
            loss.backward()
            
            # Update weights using the gradients
            optimizer.step()
    
    # Return updated weights and number of training samples
    return model.state_dict(), len(X_local)
