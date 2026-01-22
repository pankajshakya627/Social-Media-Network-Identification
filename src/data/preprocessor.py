"""
Data preprocessing module.

Provides graph preprocessing utilities including normalization,
train/val/test splitting, and data augmentation.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import (
    AddSelfLoops,
    Compose,
    NormalizeFeatures,
    ToUndirected,
)
from torch_geometric.utils import (
    add_remaining_self_loops,
    remove_self_loops,
    to_undirected,
)

from src.config import get_config

logger = logging.getLogger(__name__)


class DataSplit(NamedTuple):
    """Container for train/val/test masks."""
    
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor


class GraphPreprocessor:
    """Preprocessor for graph data."""
    
    def __init__(
        self,
        normalize_features: bool = True,
        add_self_loops: bool = True,
        to_undirected: bool = True,
    ):
        """
        Initialize preprocessor.
        
        Args:
            normalize_features: Whether to normalize node features.
            add_self_loops: Whether to add self-loops.
            to_undirected: Whether to convert to undirected graph.
        """
        self.normalize_features = normalize_features
        self.add_self_loops = add_self_loops
        self.to_undirected_flag = to_undirected
        
        # Build transform pipeline
        transforms = []
        if normalize_features:
            transforms.append(NormalizeFeatures())
        if add_self_loops:
            transforms.append(AddSelfLoops())
        if to_undirected:
            transforms.append(ToUndirected())
        
        self.transform = Compose(transforms) if transforms else None
    
    def __call__(self, data: Data) -> Data:
        """Apply preprocessing to data."""
        return self.process(data)
    
    def process(self, data: Data) -> Data:
        """
        Apply preprocessing transformations.
        
        Args:
            data: Input graph data.
            
        Returns:
            Preprocessed graph data.
        """
        logger.info("Preprocessing graph data")
        
        if self.transform is not None:
            data = self.transform(data)
        
        logger.info(
            f"Preprocessed: {data.num_nodes} nodes, {data.num_edges} edges"
        )
        
        return data


class DataSplitter:
    """Utility for splitting graph data."""
    
    def __init__(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        stratified: bool = True,
        seed: int | None = None,
    ):
        """
        Initialize data splitter.
        
        Args:
            train_ratio: Fraction of data for training.
            val_ratio: Fraction of data for validation.
            test_ratio: Fraction of data for testing.
            stratified: Whether to use stratified splitting.
            seed: Random seed for reproducibility.
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.stratified = stratified
        self.seed = seed or get_config().project.seed
    
    def split(self, data: Data) -> DataSplit:
        """
        Create train/val/test split.
        
        Args:
            data: Graph data to split.
            
        Returns:
            DataSplit containing masks.
        """
        num_nodes = data.num_nodes
        
        # Set random seed
        rng = np.random.RandomState(self.seed)
        
        if self.stratified and data.y is not None:
            return self._stratified_split(data, rng)
        else:
            return self._random_split(num_nodes, rng)
    
    def _random_split(self, num_nodes: int, rng: np.random.RandomState) -> DataSplit:
        """Create random split."""
        indices = rng.permutation(num_nodes)
        
        train_size = int(num_nodes * self.train_ratio)
        val_size = int(num_nodes * self.val_ratio)
        
        train_idx = indices[:train_size]
        val_idx = indices[train_size:train_size + val_size]
        test_idx = indices[train_size + val_size:]
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        
        return DataSplit(train_mask, val_mask, test_mask)
    
    def _stratified_split(self, data: Data, rng: np.random.RandomState) -> DataSplit:
        """Create stratified split maintaining class distribution."""
        labels = data.y.numpy()
        unique_labels = np.unique(labels)
        
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        
        for label in unique_labels:
            label_indices = np.where(labels == label)[0]
            rng.shuffle(label_indices)
            
            n = len(label_indices)
            train_size = max(1, int(n * self.train_ratio))
            val_size = max(1, int(n * self.val_ratio))
            
            train_idx = label_indices[:train_size]
            val_idx = label_indices[train_size:train_size + val_size]
            test_idx = label_indices[train_size + val_size:]
            
            train_mask[train_idx] = True
            val_mask[val_idx] = True
            if len(test_idx) > 0:
                test_mask[test_idx] = True
        
        return DataSplit(train_mask, val_mask, test_mask)
    
    def apply_split(self, data: Data) -> Data:
        """
        Apply split masks to data object.
        
        Args:
            data: Graph data.
            
        Returns:
            Data with train/val/test masks.
        """
        split = self.split(data)
        data.train_mask = split.train_mask
        data.val_mask = split.val_mask
        data.test_mask = split.test_mask
        
        logger.info(
            f"Split: train={split.train_mask.sum().item()}, "
            f"val={split.val_mask.sum().item()}, "
            f"test={split.test_mask.sum().item()}"
        )
        
        return data


class GraphAugmentation:
    """Graph data augmentation techniques."""
    
    def __init__(
        self,
        drop_edge_prob: float = 0.0,
        drop_node_prob: float = 0.0,
        add_edge_prob: float = 0.0,
        feature_noise_std: float = 0.0,
    ):
        """
        Initialize augmentation.
        
        Args:
            drop_edge_prob: Probability of dropping each edge.
            drop_node_prob: Probability of dropping each node.
            add_edge_prob: Probability of adding random edges.
            feature_noise_std: Standard deviation of Gaussian noise for features.
        """
        self.drop_edge_prob = drop_edge_prob
        self.drop_node_prob = drop_node_prob
        self.add_edge_prob = add_edge_prob
        self.feature_noise_std = feature_noise_std
    
    def __call__(self, data: Data) -> Data:
        """Apply augmentation to data."""
        return self.augment(data)
    
    def augment(self, data: Data) -> Data:
        """
        Apply augmentation techniques.
        
        Args:
            data: Input graph data.
            
        Returns:
            Augmented graph data.
        """
        data = data.clone()
        
        # Drop edges
        if self.drop_edge_prob > 0:
            data = self._drop_edges(data)
        
        # Add noise to features
        if self.feature_noise_std > 0:
            data = self._add_feature_noise(data)
        
        return data
    
    def _drop_edges(self, data: Data) -> Data:
        """Randomly drop edges."""
        edge_index = data.edge_index
        num_edges = edge_index.size(1)
        
        keep_mask = torch.rand(num_edges) > self.drop_edge_prob
        data.edge_index = edge_index[:, keep_mask]
        
        return data
    
    def _add_feature_noise(self, data: Data) -> Data:
        """Add Gaussian noise to node features."""
        if data.x is not None:
            noise = torch.randn_like(data.x) * self.feature_noise_std
            data.x = data.x + noise
        
        return data


def preprocess_data(
    data: Data,
    config: dict | None = None,
) -> Data:
    """
    Convenience function to preprocess data.
    
    Args:
        data: Input graph data.
        config: Optional preprocessing config.
        
    Returns:
        Preprocessed data with splits applied.
    """
    cfg = get_config()
    
    # Apply preprocessing
    preprocessor = GraphPreprocessor(
        normalize_features=cfg.processing.normalize_features,
        add_self_loops=cfg.processing.add_self_loops,
        to_undirected=cfg.processing.to_undirected,
    )
    data = preprocessor(data)
    
    # Apply splits
    splitter = DataSplitter(
        train_ratio=cfg.processing.train_ratio,
        val_ratio=cfg.processing.val_ratio,
        test_ratio=cfg.processing.test_ratio,
    )
    data = splitter.apply_split(data)
    
    return data
