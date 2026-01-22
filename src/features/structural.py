"""
Structural feature extraction for graphs.

Computes node-level structural features like degree centrality,
clustering coefficient, betweenness centrality, PageRank, etc.
"""

from __future__ import annotations

import logging
from typing import Literal

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx

logger = logging.getLogger(__name__)


class StructuralFeatureExtractor:
    """Extract structural features from graphs."""
    
    AVAILABLE_FEATURES = [
        "degree",
        "in_degree",
        "out_degree",
        "clustering_coefficient",
        "betweenness_centrality",
        "closeness_centrality",
        "eigenvector_centrality",
        "pagerank",
        "core_number",
        "triangles",
    ]
    
    def __init__(
        self,
        features: list[str] | None = None,
        normalize: bool = True,
    ):
        """
        Initialize structural feature extractor.
        
        Args:
            features: List of features to extract. If None, uses all available.
            normalize: Whether to normalize features to [0, 1].
        """
        self.features = features or self.AVAILABLE_FEATURES
        self.normalize = normalize
        
        # Validate features
        invalid = set(self.features) - set(self.AVAILABLE_FEATURES)
        if invalid:
            raise ValueError(f"Invalid features: {invalid}")
    
    def extract(self, data: Data) -> torch.Tensor:
        """
        Extract structural features from graph.
        
        Args:
            data: PyTorch Geometric Data object.
            
        Returns:
            Tensor of shape (num_nodes, num_features).
        """
        logger.info(f"Extracting structural features: {self.features}")
        
        # Convert to NetworkX for feature computation
        G = to_networkx(data, to_undirected=True)
        
        feature_matrix = []
        
        for feature_name in self.features:
            values = self._compute_feature(G, feature_name)
            feature_matrix.append(values)
        
        # Stack features
        features = np.column_stack(feature_matrix)
        
        # Normalize if requested
        if self.normalize:
            features = self._normalize(features)
        
        logger.info(f"Extracted {features.shape[1]} structural features")
        
        return torch.tensor(features, dtype=torch.float)
    
    def _compute_feature(self, G: nx.Graph, name: str) -> np.ndarray:
        """Compute a single feature."""
        num_nodes = G.number_of_nodes()
        
        if name == "degree":
            values = dict(G.degree())
        elif name == "in_degree":
            if G.is_directed():
                values = dict(G.in_degree())
            else:
                values = dict(G.degree())
        elif name == "out_degree":
            if G.is_directed():
                values = dict(G.out_degree())
            else:
                values = dict(G.degree())
        elif name == "clustering_coefficient":
            values = nx.clustering(G)
        elif name == "betweenness_centrality":
            values = nx.betweenness_centrality(G)
        elif name == "closeness_centrality":
            values = nx.closeness_centrality(G)
        elif name == "eigenvector_centrality":
            try:
                values = nx.eigenvector_centrality(G, max_iter=1000)
            except nx.PowerIterationFailedConvergence:
                logger.warning("Eigenvector centrality failed to converge, using zeros")
                values = {n: 0.0 for n in G.nodes()}
        elif name == "pagerank":
            values = nx.pagerank(G)
        elif name == "core_number":
            values = nx.core_number(G)
        elif name == "triangles":
            values = nx.triangles(G)
        else:
            raise ValueError(f"Unknown feature: {name}")
        
        # Convert to ordered array
        return np.array([values.get(i, 0) for i in range(num_nodes)])
    
    def _normalize(self, features: np.ndarray) -> np.ndarray:
        """Normalize features to [0, 1]."""
        min_vals = features.min(axis=0, keepdims=True)
        max_vals = features.max(axis=0, keepdims=True)
        
        # Avoid division by zero
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1
        
        return (features - min_vals) / range_vals


def extract_structural_features(
    data: Data,
    features: list[str] | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Convenience function to extract structural features.
    
    Args:
        data: PyTorch Geometric Data object.
        features: Features to extract.
        normalize: Whether to normalize.
        
    Returns:
        Feature tensor.
    """
    extractor = StructuralFeatureExtractor(features, normalize)
    return extractor.extract(data)
