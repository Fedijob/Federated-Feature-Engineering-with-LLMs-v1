# models/tabular_net.py
# ─────────────────────────────────────────────────────
# Defines a simple feedforward neural network for
# tabular (spreadsheet-like) data classification.
# ─────────────────────────────────────────────────────

import torch
import torch.nn as nn  # nn = neural network module


class TabularNet(nn.Module):
    '''
    A simple 3-layer neural network for binary classification.
    Architecture: Input → 64 neurons → 32 neurons → 1 output
    '''
    
    def __init__(self, input_dim):
        '''
        Args:
            input_dim (int): Number of input features
                             (changes when we add LLM-generated features)
        '''
        super().__init__()  # Required to initialise nn.Module properly
        
        # nn.Sequential chains layers together like an assembly line
        # Data flows through each layer in order
        self.network = nn.Sequential(
            
            # Layer 1: Input → 64 neurons
            # nn.Linear(in, out) multiplies input by a weight matrix
            nn.Linear(input_dim, 64),
            
            # ReLU activation: sets all negative values to 0
            # This introduces non-linearity (allows learning complex patterns)
            nn.ReLU(),
            
            # Dropout: randomly 'turns off' 20% of neurons during training
            # This prevents overfitting (memorising training data)
            nn.Dropout(p=0.2),
            
            # Layer 2: 64 → 32 neurons
            nn.Linear(64, 32),
            nn.ReLU(),
            
            # Layer 3: 32 → 1 neuron (binary output)
            nn.Linear(32, 1),
            
            # Sigmoid squashes output to between 0 and 1
            # Interpreted as probability of earning >$50k
            nn.Sigmoid()
        )
    
    def forward(self, x):
        '''
        Forward pass: define how data flows through the network.
        PyTorch calls this automatically when you call the model.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        Returns:
            Predictions of shape (batch_size,)
        '''
        # Pass through the network
        output = self.network(x)
        # .squeeze() removes the last dimension: (batch, 1) -> (batch,)
        return output.squeeze(1)
