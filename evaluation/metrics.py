# evaluation/metrics.py
# ─────────────────────────────────────────────────────
# Functions for evaluating model performance.
# We compute three metrics:
# - Accuracy: % of predictions that are correct
# - F1 Score: balances precision and recall (better for imbalanced data)
# - AUC-ROC:  area under curve — measures how well model separates classes
#             0.5 = random guessing, 1.0 = perfect model
# ─────────────────────────────────────────────────────

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def evaluate_model(model, X_test, y_test):
    '''
    Evaluate a model on test data and return a dict of metrics.
    
    Args:
        model:  A trained TabularNet model
        X_test: Test feature matrix (numpy array)
        y_test: Test labels (numpy array)
    
    Returns:
        Dict with keys: accuracy, f1, auc
    '''
    # Set model to evaluation mode
    # This disables Dropout (we want deterministic predictions at test time)
    model.eval()
    
    # torch.no_grad() tells PyTorch not to compute gradients
    # We do not need gradients during evaluation — this saves memory
    with torch.no_grad():
        # Convert test data to tensor and get probability predictions
        X_tensor = torch.FloatTensor(X_test)
        probabilities = model(X_tensor).numpy()  # Values between 0 and 1
    
    # Convert probabilities to binary predictions
    # Threshold at 0.5: if probability > 0.5, predict class 1
    predictions = (probabilities > 0.5).astype(int)
    
    return {
        'accuracy': accuracy_score(y_test, predictions),
        'f1':       f1_score(y_test, predictions, zero_division=0),
        'auc':      roc_auc_score(y_test, probabilities)
    }
