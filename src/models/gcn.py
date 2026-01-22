"""
Graph Convolutional Network (GCN) implementation.

Reference: Kipf & Welling, "Semi-Supervised Classification with 
Graph Convolutional Networks", ICLR 2017.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from src.models.base import BaseModel


class GCN(BaseModel):
    """
    Graph Convolutional Network for node classification.
    
    Implements the GCN architecture with configurable hidden layers,
    dropout, and batch normalization.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: list[int] | None = None,
        dropout: float = 0.5,
        activation: str = "relu",
        use_batch_norm: bool = True,
    ):
        """
        Initialize GCN.
        
        Args:
            in_channels: Number of input features.
            out_channels: Number of output classes.
            hidden_channels: List of hidden layer sizes.
            dropout: Dropout probability.
            activation: Activation function ('relu', 'elu', 'leaky_relu').
            use_batch_norm: Whether to use batch normalization.
        """
        super().__init__(name="GCN")
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels or [64, 32]
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        
        # Activation function
        if activation == "relu":
            self.activation = F.relu
        elif activation == "elu":
            self.activation = F.elu
        elif activation == "leaky_relu":
            self.activation = F.leaky_relu
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None
        
        # Input layer
        channels = [in_channels] + self.hidden_channels
        for i in range(len(channels) - 1):
            self.convs.append(GCNConv(channels[i], channels[i + 1]))
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(channels[i + 1]))
        
        # Output layer
        self.out_conv = GCNConv(self.hidden_channels[-1], out_channels)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass through GCN.
        
        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge indices [2, num_edges].
            
        Returns:
            Output logits [num_nodes, out_channels].
        """
        # Hidden layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Output layer (no activation, no dropout)
        x = self.out_conv(x, edge_index)
        
        return x
    
    def _get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Get node embeddings before final classification."""
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            x = self.activation(x)
        return x
    
    def get_config(self) -> dict:
        """Get model configuration."""
        config = super().get_config()
        config.update({
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels,
            "dropout": self.dropout,
            "use_batch_norm": self.use_batch_norm,
        })
        return config
