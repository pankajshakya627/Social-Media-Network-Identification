"""
GraphSAGE implementation.

Reference: Hamilton et al., "Inductive Representation Learning on 
Large Graphs", NeurIPS 2017.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from src.models.base import BaseModel


class GraphSAGE(BaseModel):
    """
    GraphSAGE for inductive node classification.
    
    Generates embeddings by sampling and aggregating features
    from a node's local neighborhood.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: list[int] | None = None,
        dropout: float = 0.5,
        aggregator: Literal["mean", "max", "lstm"] = "mean",
        activation: str = "relu",
        normalize: bool = True,
    ):
        """
        Initialize GraphSAGE.
        
        Args:
            in_channels: Number of input features.
            out_channels: Number of output classes.
            hidden_channels: Hidden layer dimensions.
            dropout: Dropout probability.
            aggregator: Aggregation method ('mean', 'max', 'lstm').
            activation: Activation function.
            normalize: Whether to L2-normalize embeddings.
        """
        super().__init__(name="GraphSAGE")
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels or [64, 32]
        self.dropout = dropout
        self.aggregator = aggregator
        self.normalize_emb = normalize
        
        # Activation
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
        self.batch_norms = nn.ModuleList()
        
        # Build convolutional layers
        channels = [in_channels] + self.hidden_channels
        for i in range(len(channels) - 1):
            self.convs.append(
                SAGEConv(
                    channels[i],
                    channels[i + 1],
                    aggr=aggregator if aggregator != "lstm" else "mean",
                    normalize=normalize,
                )
            )
            self.batch_norms.append(nn.BatchNorm1d(channels[i + 1]))
        
        # Output layer
        self.out_conv = SAGEConv(
            self.hidden_channels[-1],
            out_channels,
            aggr=aggregator if aggregator != "lstm" else "mean",
            normalize=False,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass through GraphSAGE.
        
        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge indices [2, num_edges].
            
        Returns:
            Output logits [num_nodes, out_channels].
        """
        # Hidden layers
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x = conv(x, edge_index)
            x = bn(x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Output layer
        x = self.out_conv(x, edge_index)
        
        return x
    
    def _get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Get node embeddings before final classification."""
        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index)
            x = bn(x)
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
            "aggregator": self.aggregator,
            "normalize": self.normalize_emb,
        })
        return config
