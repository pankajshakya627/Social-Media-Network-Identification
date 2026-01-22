"""
HyGAT: Hybrid Graph Attention Transformer for Social Network Identification.

A novel architecture combining:
1. Multi-scale feature extraction (Node2Vec + DeepWalk + Structural)
2. Local-Global attention (GAT + Transformer)
3. Community-aware hierarchical aggregation
4. Multi-task learning heads

This is a research contribution designed for social media network identification.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
from torch_geometric.utils import to_dense_batch

from src.models.base import BaseModel


class HyGATOutput(NamedTuple):
    """Output container for HyGAT model."""
    
    node_logits: torch.Tensor | None = None
    community_logits: torch.Tensor | None = None
    network_logits: torch.Tensor | None = None
    node_embeddings: torch.Tensor | None = None
    community_assignments: torch.Tensor | None = None
    attention_weights: dict | None = None


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer based on graph structure."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class LocalAttentionModule(nn.Module):
    """
    Local attention using multi-layer GAT.
    
    Captures neighborhood information through learned attention
    over k-hop neighbors.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 8,
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # First layer
        self.convs.append(
            GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout, concat=True)
        )
        self.norms.append(nn.LayerNorm(hidden_channels * heads))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(
                    hidden_channels * heads, hidden_channels, heads=heads,
                    dropout=dropout, concat=True
                )
            )
            self.norms.append(nn.LayerNorm(hidden_channels * heads))
        
        # Output layer
        if num_layers > 1:
            self.convs.append(
                GATConv(
                    hidden_channels * heads, out_channels, heads=1,
                    dropout=dropout, concat=False
                )
            )
            self.norms.append(nn.LayerNorm(out_channels))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, list]:
        """
        Forward pass through local attention layers.
        
        Returns:
            Node embeddings and attention weights.
        """
        attention_weights = []
        
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x_res = x if i > 0 and x.size(-1) == conv.out_channels else None
            
            x, (edge_idx, alpha) = conv(x, edge_index, return_attention_weights=True)
            attention_weights.append({"edge_index": edge_idx, "attention": alpha})
            
            x = norm(x)
            x = F.elu(x)
            x = self.dropout(x)
            
            if x_res is not None:
                x = x + x_res
        
        return x, attention_weights


class GlobalAttentionModule(nn.Module):
    """
    Global attention using Transformer encoder.
    
    Captures long-range dependencies across the entire graph
    using self-attention.
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_nodes: int = 5000,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.max_nodes = max_nodes
        
        self.pos_encoder = PositionalEncoding(d_model, max_nodes, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass through global attention.
        
        Args:
            x: Node embeddings [num_nodes, d_model].
            batch: Batch indices for batched graphs.
            
        Returns:
            Transformed embeddings.
        """
        if batch is not None:
            # Handle batched graphs
            x_dense, mask = to_dense_batch(x, batch)
            x_dense = self.pos_encoder(x_dense)
            
            # Create attention mask (True = ignore)
            attn_mask = ~mask
            
            out = self.transformer_encoder(x_dense, src_key_padding_mask=attn_mask)
            out = self.norm(out)
            
            # Convert back to sparse
            out = out[mask]
        else:
            # Single graph
            x = x.unsqueeze(0)  # Add batch dimension
            x = self.pos_encoder(x)
            out = self.transformer_encoder(x)
            out = self.norm(out)
            out = out.squeeze(0)
        
        return out


class CommunityAggregationModule(nn.Module):
    """
    Community-aware hierarchical aggregation.
    
    Learns soft community assignments and performs hierarchical
    pooling based on community structure.
    """
    
    def __init__(
        self,
        in_channels: int,
        num_communities: int = 10,
        hidden_channels: int = 128,
        use_cross_attention: bool = True,
    ):
        super().__init__()
        
        self.num_communities = num_communities
        self.use_cross_attention = use_cross_attention
        
        # Soft community assignment network
        self.assignment_net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, num_communities),
        )
        
        # Community embedding transformation
        self.community_transform = nn.Sequential(
            nn.Linear(in_channels, in_channels),
            nn.LayerNorm(in_channels),
            nn.ReLU(),
        )
        
        # Cross-attention between nodes and communities
        if use_cross_attention:
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=in_channels,
                num_heads=4,
                dropout=0.1,
                batch_first=True,
            )
            self.cross_norm = nn.LayerNorm(in_channels)
    
    def forward(
        self,
        x: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through community aggregation.
        
        Args:
            x: Node embeddings [num_nodes, in_channels].
            batch: Optional batch indices.
            
        Returns:
            Enhanced embeddings, community assignments, community embeddings.
        """
        # Compute soft community assignments
        # Shape: [num_nodes, num_communities]
        assignment_logits = self.assignment_net(x)
        assignments = F.softmax(assignment_logits, dim=-1)
        
        if batch is not None:
            # Handle batched graphs
            x_dense, mask = to_dense_batch(x, batch)  # [B, N_max, C]
            assign_dense, _ = to_dense_batch(assignments, batch)  # [B, N_max, K]
            
            # Compute community embeddings via weighted sum
            # [B, K, C] = [B, K, N_max] @ [B, N_max, C]
            community_emb = torch.bmm(assign_dense.transpose(1, 2), x_dense)
            
            # Normalize by assignment sum
            assign_sum = assign_dense.sum(dim=1, keepdim=True).transpose(1, 2)  # [B, K, 1]
            community_emb = community_emb / (assign_sum + 1e-8)
            
            community_emb = self.community_transform(community_emb)
            
            if self.use_cross_attention:
                # Cross-attention: nodes attend to communities
                x_enhanced, _ = self.cross_attention(x_dense, community_emb, community_emb)
                x_enhanced = self.cross_norm(x_dense + x_enhanced)
                x_out = x_enhanced[mask]
            else:
                x_out = x
            
            # Get the most relevant community embedding for each node
            community_emb_flat = community_emb.reshape(-1, community_emb.size(-1))
        else:
            # Single graph
            # [K, C] = [K, N] @ [N, C]
            community_emb = torch.mm(assignments.t(), x)
            
            # Normalize
            assign_sum = assignments.sum(dim=0, keepdim=True).t()  # [K, 1]
            community_emb = community_emb / (assign_sum + 1e-8)
            
            community_emb = self.community_transform(community_emb)
            
            if self.use_cross_attention:
                # Add batch dimension for attention
                x_b = x.unsqueeze(0)
                c_b = community_emb.unsqueeze(0)
                
                x_enhanced, _ = self.cross_attention(x_b, c_b, c_b)
                x_enhanced = self.cross_norm(x_b + x_enhanced)
                x_out = x_enhanced.squeeze(0)
            else:
                x_out = x
            
            community_emb_flat = community_emb
        
        return x_out, assignments, community_emb_flat


class HyGAT(BaseModel):
    """
    Hybrid Graph Attention Transformer for Social Network Identification.
    
    Novel architecture combining local GAT attention, global Transformer
    attention, and community-aware aggregation with multi-task learning.
    """
    
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        feature_dim: int = 256,
        # Local attention (GAT)
        gat_layers: int = 2,
        gat_heads: int = 8,
        gat_hidden: int = 64,
        gat_dropout: float = 0.5,
        # Global attention (Transformer)
        transformer_layers: int = 2,
        transformer_heads: int = 8,
        transformer_ff_dim: int = 512,
        transformer_dropout: float = 0.1,
        # Community aggregation
        num_communities: int = 10,
        community_hidden: int = 128,
        use_cross_attention: bool = True,
        # Multi-task
        node_classification: bool = True,
        community_detection: bool = True,
        network_identification: bool = True,
        num_network_types: int = 5,
    ):
        """
        Initialize HyGAT.
        
        Args:
            in_channels: Input feature dimension.
            num_classes: Number of node classes.
            feature_dim: Internal feature dimension.
            gat_layers: Number of GAT layers.
            gat_heads: Number of attention heads.
            gat_hidden: GAT hidden dimension.
            gat_dropout: GAT dropout rate.
            transformer_layers: Number of Transformer layers.
            transformer_heads: Transformer attention heads.
            transformer_ff_dim: Transformer feedforward dimension.
            transformer_dropout: Transformer dropout.
            num_communities: Number of communities for soft assignment.
            community_hidden: Community module hidden dim.
            use_cross_attention: Use cross-attention with communities.
            node_classification: Enable node classification head.
            community_detection: Enable community detection head.
            network_identification: Enable network type head.
            num_network_types: Number of network types to classify.
        """
        super().__init__(name="HyGAT")
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.num_communities = num_communities
        
        # Task flags
        self.do_node_classification = node_classification
        self.do_community_detection = community_detection
        self.do_network_identification = network_identification
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Local attention module (GAT)
        self.local_attention = LocalAttentionModule(
            in_channels=feature_dim,
            hidden_channels=gat_hidden,
            out_channels=feature_dim,
            num_layers=gat_layers,
            heads=gat_heads,
            dropout=gat_dropout,
        )
        
        # Global attention module (Transformer)
        self.global_attention = GlobalAttentionModule(
            d_model=feature_dim,
            nhead=transformer_heads,
            num_layers=transformer_layers,
            dim_feedforward=transformer_ff_dim,
            dropout=transformer_dropout,
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        
        # Community aggregation
        self.community_agg = CommunityAggregationModule(
            in_channels=feature_dim,
            num_communities=num_communities,
            hidden_channels=community_hidden,
            use_cross_attention=use_cross_attention,
        )
        
        # Task heads
        if node_classification:
            self.node_head = nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(feature_dim // 2, num_classes),
            )
        
        if community_detection:
            self.community_head = nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(feature_dim // 2, num_communities),
            )
        
        if network_identification:
            self.network_head = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(feature_dim, num_network_types),
            )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor | None = None,
        return_embeddings: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass through HyGAT.
        
        Args:
            x: Node features [num_nodes, in_channels].
            edge_index: Edge indices [2, num_edges].
            batch: Optional batch indices for batched graphs.
            return_embeddings: Whether to return intermediate embeddings.
            
        Returns:
            Dictionary containing predictions for each task.
        """
        outputs = {}
        
        # Project input features
        h = self.input_proj(x)
        
        # Local attention (GAT)
        h_local, local_attn = self.local_attention(h, edge_index)
        
        # Global attention (Transformer)
        h_global = self.global_attention(h, batch)
        
        # Fuse local and global representations
        h_fused = self.fusion(torch.cat([h_local, h_global], dim=-1))
        
        # Community-aware aggregation
        h_community, community_assign, community_emb = self.community_agg(h_fused, batch)
        
        # Store embeddings
        outputs["embeddings"] = h_community
        outputs["community_assignments"] = community_assign
        
        # Node classification
        if self.do_node_classification:
            outputs["node"] = self.node_head(h_community)
        
        # Community detection (auxiliary task)
        if self.do_community_detection:
            outputs["community"] = self.community_head(h_community)
        
        # Network identification (graph-level)
        if self.do_network_identification:
            # Pool to graph level
            if batch is not None:
                h_mean = global_mean_pool(h_community, batch)
                h_max = global_max_pool(h_community, batch)
            else:
                h_mean = h_community.mean(dim=0, keepdim=True)
                h_max = h_community.max(dim=0, keepdim=True)[0]
            
            h_graph = torch.cat([h_mean, h_max], dim=-1)
            outputs["network"] = self.network_head(h_graph)
        
        if return_embeddings:
            outputs["local_embeddings"] = h_local
            outputs["global_embeddings"] = h_global
            outputs["attention_weights"] = local_attn
        
        return outputs
    
    def _get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Get node embeddings."""
        outputs = self.forward(x, edge_index, return_embeddings=True)
        return outputs["embeddings"]
    
    def compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        data,
        node_weight: float = 1.0,
        community_weight: float = 0.3,
        network_weight: float = 0.3,
    ) -> dict[str, torch.Tensor]:
        """
        Compute multi-task loss.
        
        Args:
            outputs: Model outputs.
            data: Data object with labels.
            node_weight: Weight for node classification loss.
            community_weight: Weight for community detection loss.
            network_weight: Weight for network identification loss.
            
        Returns:
            Dictionary of losses.
        """
        losses = {}
        total_loss = 0.0
        
        # Node classification loss
        if "node" in outputs and hasattr(data, "y"):
            mask = data.train_mask if hasattr(data, "train_mask") else torch.ones(
                data.num_nodes, dtype=torch.bool
            )
            node_loss = F.cross_entropy(outputs["node"][mask], data.y[mask])
            losses["node_loss"] = node_loss
            total_loss = total_loss + node_weight * node_loss
        
        # Community detection loss (self-supervised via assignment entropy)
        if "community" in outputs:
            assign = outputs["community_assignments"]
            # Encourage diverse community assignments (minimize entropy within, maximize between)
            entropy = -(assign * torch.log(assign + 1e-8)).sum(dim=-1).mean()
            # Regularize to avoid collapsed assignments
            usage = assign.mean(dim=0)
            usage_loss = -(usage * torch.log(usage + 1e-8)).sum()
            community_loss = entropy - 0.1 * usage_loss
            losses["community_loss"] = community_loss
            total_loss = total_loss + community_weight * community_loss
        
        # Network identification loss
        if "network" in outputs and hasattr(data, "network_label"):
            network_loss = F.cross_entropy(outputs["network"], data.network_label)
            losses["network_loss"] = network_loss
            total_loss = total_loss + network_weight * network_loss
        
        losses["total_loss"] = total_loss
        
        return losses
    
    def get_config(self) -> dict:
        """Get model configuration."""
        config = super().get_config()
        config.update({
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "feature_dim": self.feature_dim,
            "num_communities": self.num_communities,
            "node_classification": self.do_node_classification,
            "community_detection": self.do_community_detection,
            "network_identification": self.do_network_identification,
        })
        return config
