"""
Feature store for caching and managing computed features.

Provides unified interface for storing and retrieving node features,
embeddings, and other computed properties.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

from src.config import get_config
from src.features.structural import StructuralFeatureExtractor
from src.features.embeddings import Node2VecEmbedding, DeepWalkEmbedding

logger = logging.getLogger(__name__)


class FeatureStore:
    """
    Unified feature store for graph features.
    
    Manages computation, caching, and retrieval of various
    node features and embeddings.
    """
    
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
    ):
        """
        Initialize feature store.
        
        Args:
            cache_dir: Directory for caching features.
            use_cache: Whether to use caching.
        """
        cfg = get_config()
        self.cache_dir = Path(cache_dir or cfg.data.cache_dir)
        self.use_cache = use_cache
        
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Feature extractors
        self._structural_extractor: StructuralFeatureExtractor | None = None
        self._node2vec: Node2VecEmbedding | None = None
        self._deepwalk: DeepWalkEmbedding | None = None
    
    def get_features(
        self,
        data: Data,
        include_original: bool = True,
        include_structural: bool = True,
        include_node2vec: bool = True,
        include_deepwalk: bool = True,
    ) -> torch.Tensor:
        """
        Get concatenated features for all nodes.
        
        Args:
            data: PyTorch Geometric Data object.
            include_original: Include original node features.
            include_structural: Include structural features.
            include_node2vec: Include Node2Vec embeddings.
            include_deepwalk: Include DeepWalk embeddings.
            
        Returns:
            Concatenated feature tensor.
        """
        features = []
        
        if include_original and data.x is not None:
            features.append(data.x)
        
        if include_structural:
            structural = self.get_structural_features(data)
            features.append(structural)
        
        if include_node2vec:
            node2vec = self.get_node2vec_embeddings(data)
            features.append(node2vec)
        
        if include_deepwalk:
            deepwalk = self.get_deepwalk_embeddings(data)
            features.append(deepwalk)
        
        if not features:
            raise ValueError("No features selected")
        
        return torch.cat(features, dim=1)
    
    def get_structural_features(
        self,
        data: Data,
        features: list[str] | None = None,
    ) -> torch.Tensor:
        """Get structural features."""
        cache_key = self._get_cache_key(data, "structural", features)
        
        if self.use_cache:
            cached = self._load_from_cache(cache_key)
            if cached is not None:
                return cached
        
        cfg = get_config()
        feature_list = features or cfg.features.structural_features
        
        extractor = StructuralFeatureExtractor(features=feature_list)
        result = extractor.extract(data)
        
        if self.use_cache:
            self._save_to_cache(cache_key, result)
        
        return result
    
    def get_node2vec_embeddings(self, data: Data) -> torch.Tensor:
        """Get Node2Vec embeddings."""
        cache_key = self._get_cache_key(data, "node2vec")
        
        if self.use_cache:
            cached = self._load_from_cache(cache_key)
            if cached is not None:
                return cached
        
        cfg = get_config()
        
        self._node2vec = Node2VecEmbedding(
            dimensions=cfg.features.node2vec.dimensions,
            walk_length=cfg.features.node2vec.walk_length,
            num_walks=cfg.features.node2vec.num_walks,
            p=cfg.features.node2vec.p,
            q=cfg.features.node2vec.q,
            workers=cfg.features.node2vec.workers,
        )
        
        result = self._node2vec.fit_transform(data)
        
        if self.use_cache:
            self._save_to_cache(cache_key, result)
        
        return result
    
    def get_deepwalk_embeddings(self, data: Data) -> torch.Tensor:
        """Get DeepWalk embeddings."""
        cache_key = self._get_cache_key(data, "deepwalk")
        
        if self.use_cache:
            cached = self._load_from_cache(cache_key)
            if cached is not None:
                return cached
        
        cfg = get_config()
        
        self._deepwalk = DeepWalkEmbedding(
            dimensions=cfg.features.deepwalk.dimensions,
            walk_length=cfg.features.deepwalk.walk_length,
            num_walks=cfg.features.deepwalk.num_walks,
            workers=cfg.features.deepwalk.workers,
        )
        
        result = self._deepwalk.fit_transform(data)
        
        if self.use_cache:
            self._save_to_cache(cache_key, result)
        
        return result
    
    def _get_cache_key(
        self,
        data: Data,
        feature_type: str,
        extra: Any = None,
    ) -> str:
        """Generate cache key based on data and feature type."""
        # Create hash from edge_index
        edge_hash = hashlib.md5(
            data.edge_index.numpy().tobytes()
        ).hexdigest()[:8]
        
        key_parts = [
            f"nodes_{data.num_nodes}",
            f"edges_{data.num_edges}",
            edge_hash,
            feature_type,
        ]
        
        if extra:
            key_parts.append(str(extra))
        
        return "_".join(key_parts)
    
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for key."""
        return self.cache_dir / f"{key}.pt"
    
    def _load_from_cache(self, key: str) -> torch.Tensor | None:
        """Load features from cache."""
        path = self._get_cache_path(key)
        
        if path.exists():
            logger.debug(f"Loading from cache: {key}")
            return torch.load(path)
        
        return None
    
    def _save_to_cache(self, key: str, tensor: torch.Tensor) -> None:
        """Save features to cache."""
        path = self._get_cache_path(key)
        logger.debug(f"Saving to cache: {key}")
        torch.save(tensor, path)
    
    def clear_cache(self) -> None:
        """Clear all cached features."""
        if self.cache_dir.exists():
            for f in self.cache_dir.glob("*.pt"):
                f.unlink()
            logger.info("Cache cleared")
