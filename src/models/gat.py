"""
Graph Attention Network (GAT) implementation.

Reference: Veličković et al., "Graph Attention Networks", ICLR 2018.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from src.models.base import BaseModel


class GAT(BaseModel):
    """
    Graph Attention Network for node classification.
    
    Uses multi-head attention mechanism to aggregate neighbor features
    with learned attention weights.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: list[int] | None = None,
        heads: list[int] | None = None,
        dropout: float = 0.6,
        attention_dropout: float = 0.6,
        activation: str = "elu",
        concat: bool = True,
    ):
        """
        Initialize GAT.
        
        Args:
            in_channels: Number of input features.
            out_channels: Number of output classes.
            hidden_channels: Hidden layer dimensions.
            heads: Number of attention heads per layer.
            dropout: Feature dropout probability.
            attention_dropout: Attention coefficient dropout.
            activation: Activation function.
            concat: Whether to concatenate multi-head outputs.
        """
        super().__init__(name="GAT")
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels or [64, 32]
        self.heads = heads or [8, 1]
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.concat = concat
        
        # Ensure heads list matches hidden channels
        if len(self.heads) != len(self.hidden_channels):
            raise ValueError("Length of heads must match hidden_channels")
        
        # Activation
        if activation == "elu":
            self.activation = F.elu
        elif activation == "relu":
            self.activation = F.relu
        elif activation == "leaky_relu":
            self.activation = F.leaky_relu
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build layers
        self.convs = nn.ModuleList()
        
        # First GAT layer
        self.convs.append(
            GATConv(
                in_channels,
                self.hidden_channels[0],
                heads=self.heads[0],
                dropout=attention_dropout,
                concat=True,
            )
        )
        
        # Hidden GAT layers
        for i in range(1, len(self.hidden_channels)):
            # Account for concatenated heads
            in_dim = self.hidden_channels[i - 1] * self.heads[i - 1]
            self.convs.append(
                GATConv(
                    in_dim,
                    self.hidden_channels[i],
                    heads=self.heads[i],
                    dropout=attention_dropout,
                    concat=(i < len(self.hidden_channels) - 1),  # Don't concat last hidden
                )
            )
        
        # Output layer
        last_hidden = self.hidden_channels[-1]
        if len(self.hidden_channels) > 1:
            # If more than one hidden layer, last is not concatenated
            out_in = last_hidden * self.heads[-1]
        else:
            out_in = last_hidden * self.heads[0]
        
        self.out_conv = GATConv(
            out_in,
            out_channels,
            heads=1,
            concat=False,
            dropout=attention_dropout,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, list]:
        """
        Forward pass through GAT.
        
        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge indices [2, num_edges].
            return_attention: Whether to return attention weights.
            
        Returns:
            Output logits [num_nodes, out_channels].
            If return_attention=True, also returns attention weights.
        """
        attention_weights = []
        
        # Hidden layers
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self.dropout, training=self.training)
            
            if return_attention:
                x, (edge_idx, alpha) = conv(x, edge_index, return_attention_weights=True)
                attention_weights.append((edge_idx, alpha))
            else:
                x = conv(x, edge_index)
            
            x = self.activation(x)
        
        # Output layer
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        if return_attention:
            x, (edge_idx, alpha) = self.out_conv(x, edge_index, return_attention_weights=True)
            attention_weights.append((edge_idx, alpha))
            return x, attention_weights
        
        x = self.out_conv(x, edge_index)
        return x
    
    def _get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Get node embeddings before final classification."""
        for conv in self.convs:
            x = conv(x, edge_index)
            x = self.activation(x)
        return x
    
    def get_config(self) -> dict:
        """Get model configuration."""
        config = super().get_config()
        config.update({
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels,
            "heads": self.heads,
            "dropout": self.dropout,
            "attention_dropout": self.attention_dropout,
        })
        return config
