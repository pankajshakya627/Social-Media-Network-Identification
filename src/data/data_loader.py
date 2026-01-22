"""
Data loader module for graph datasets.

Supports loading from PyTorch Geometric datasets, NetworkX graphs,
and custom social network data formats.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.datasets import Planetoid, KarateClub
from torch_geometric.utils import from_networkx

from src.config import get_config

logger = logging.getLogger(__name__)


class BaseDataLoader(ABC):
    """Abstract base class for data loaders."""
    
    @abstractmethod
    def load(self) -> Data | Dataset:
        """Load and return the dataset."""
        pass
    
    @abstractmethod
    def get_info(self) -> dict[str, Any]:
        """Get dataset information."""
        pass


class PlanetoidLoader(BaseDataLoader):
    """Loader for Planetoid datasets (Cora, CiteSeer, PubMed)."""
    
    VALID_NAMES = ["cora", "citeseer", "pubmed"]
    
    def __init__(self, name: str, root: str | None = None):
        """
        Initialize Planetoid loader.
        
        Args:
            name: Dataset name (cora, citeseer, pubmed).
            root: Root directory for data storage.
        """
        name_lower = name.lower()
        if name_lower not in self.VALID_NAMES:
            raise ValueError(f"Invalid dataset: {name}. Must be one of {self.VALID_NAMES}")
        
        self.name = name_lower.capitalize() if name_lower != "pubmed" else "PubMed"
        self.root = root or get_config().data.processed_dir
        self._dataset: Dataset | None = None
        self._data: Data | None = None
    
    def load(self) -> Data:
        """Load Planetoid dataset."""
        logger.info(f"Loading Planetoid dataset: {self.name}")
        
        self._dataset = Planetoid(root=self.root, name=self.name)
        self._data = self._dataset[0]
        
        logger.info(
            f"Loaded {self.name}: {self._data.num_nodes} nodes, "
            f"{self._data.num_edges} edges, {self._dataset.num_classes} classes"
        )
        
        return self._data
    
    def get_info(self) -> dict[str, Any]:
        """Get dataset information."""
        if self._dataset is None:
            self.load()
        
        return {
            "name": self.name,
            "num_nodes": self._data.num_nodes,
            "num_edges": self._data.num_edges,
            "num_features": self._dataset.num_features,
            "num_classes": self._dataset.num_classes,
            "is_directed": False,
        }


class KarateLoader(BaseDataLoader):
    """Loader for Zachary's Karate Club dataset."""
    
    def __init__(self):
        """Initialize Karate Club loader."""
        self._dataset: Dataset | None = None
        self._data: Data | None = None
    
    def load(self) -> Data:
        """Load Karate Club dataset."""
        logger.info("Loading Karate Club dataset")
        
        self._dataset = KarateClub()
        self._data = self._dataset[0]
        
        logger.info(
            f"Loaded Karate Club: {self._data.num_nodes} nodes, "
            f"{self._data.num_edges} edges"
        )
        
        return self._data
    
    def get_info(self) -> dict[str, Any]:
        """Get dataset information."""
        if self._dataset is None:
            self.load()
        
        return {
            "name": "KarateClub",
            "num_nodes": self._data.num_nodes,
            "num_edges": self._data.num_edges,
            "num_features": self._dataset.num_features,
            "num_classes": self._dataset.num_classes,
            "is_directed": False,
        }


class NetworkXLoader(BaseDataLoader):
    """Loader for NetworkX graph files."""
    
    SUPPORTED_FORMATS = ["json", "gml", "graphml", "edgelist", "adjlist"]
    
    def __init__(
        self,
        file_path: str | Path,
        format: str | None = None,
        node_attrs: list[str] | None = None,
        label_attr: str = "label",
    ):
        """
        Initialize NetworkX loader.
        
        Args:
            file_path: Path to graph file.
            format: File format. If None, inferred from extension.
            node_attrs: Node attributes to include as features.
            label_attr: Name of label attribute.
        """
        self.file_path = Path(file_path)
        self.format = format or self._infer_format()
        self.node_attrs = node_attrs or []
        self.label_attr = label_attr
        self._graph: nx.Graph | None = None
        self._data: Data | None = None
    
    def _infer_format(self) -> str:
        """Infer format from file extension."""
        ext = self.file_path.suffix.lower().lstrip(".")
        if ext in self.SUPPORTED_FORMATS:
            return ext
        raise ValueError(f"Cannot infer format from extension: {ext}")
    
    def load(self) -> Data:
        """Load NetworkX graph and convert to PyG Data."""
        logger.info(f"Loading NetworkX graph from: {self.file_path}")
        
        # Load graph based on format
        if self.format == "json":
            with open(self.file_path) as f:
                data = json.load(f)
            self._graph = nx.node_link_graph(data)
        elif self.format == "gml":
            self._graph = nx.read_gml(self.file_path)
        elif self.format == "graphml":
            self._graph = nx.read_graphml(self.file_path)
        elif self.format == "edgelist":
            self._graph = nx.read_edgelist(self.file_path)
        elif self.format == "adjlist":
            self._graph = nx.read_adjlist(self.file_path)
        else:
            raise ValueError(f"Unsupported format: {self.format}")
        
        # Convert to PyG Data
        self._data = from_networkx(
            self._graph,
            group_node_attrs=self.node_attrs if self.node_attrs else None,
        )
        
        # Extract labels if present
        if self.label_attr in self._graph.nodes[list(self._graph.nodes)[0]]:
            labels = [self._graph.nodes[n].get(self.label_attr, 0) for n in self._graph.nodes]
            self._data.y = torch.tensor(labels, dtype=torch.long)
        
        logger.info(
            f"Loaded graph: {self._data.num_nodes} nodes, "
            f"{self._data.num_edges} edges"
        )
        
        return self._data
    
    def get_info(self) -> dict[str, Any]:
        """Get dataset information."""
        if self._graph is None:
            self.load()
        
        return {
            "name": self.file_path.stem,
            "num_nodes": self._graph.number_of_nodes(),
            "num_edges": self._graph.number_of_edges(),
            "num_features": self._data.x.shape[1] if self._data.x is not None else 0,
            "num_classes": len(set(self._data.y.tolist())) if hasattr(self._data, "y") else 0,
            "is_directed": self._graph.is_directed(),
        }


class CustomSocialNetworkLoader(BaseDataLoader):
    """Loader for custom social network data."""
    
    def __init__(
        self,
        nodes_file: str | Path,
        edges_file: str | Path,
        node_features_file: str | Path | None = None,
        labels_file: str | Path | None = None,
    ):
        """
        Initialize custom loader.
        
        Args:
            nodes_file: Path to nodes CSV (id column required).
            edges_file: Path to edges CSV (source, target columns required).
            node_features_file: Optional path to node features.
            labels_file: Optional path to labels.
        """
        self.nodes_file = Path(nodes_file)
        self.edges_file = Path(edges_file)
        self.node_features_file = Path(node_features_file) if node_features_file else None
        self.labels_file = Path(labels_file) if labels_file else None
        self._data: Data | None = None
    
    def load(self) -> Data:
        """Load custom social network data."""
        import pandas as pd
        
        logger.info("Loading custom social network data")
        
        # Load nodes
        nodes_df = pd.read_csv(self.nodes_file)
        node_ids = nodes_df["id"].tolist()
        node_mapping = {nid: idx for idx, nid in enumerate(node_ids)}
        
        # Load edges
        edges_df = pd.read_csv(self.edges_file)
        source = edges_df["source"].map(node_mapping).values
        target = edges_df["target"].map(node_mapping).values
        edge_index = torch.tensor([source, target], dtype=torch.long)
        
        # Load features
        if self.node_features_file and self.node_features_file.exists():
            features_df = pd.read_csv(self.node_features_file)
            feature_cols = [c for c in features_df.columns if c != "id"]
            x = torch.tensor(features_df[feature_cols].values, dtype=torch.float)
        else:
            x = torch.eye(len(node_ids), dtype=torch.float)  # One-hot encoding
        
        # Load labels
        if self.labels_file and self.labels_file.exists():
            labels_df = pd.read_csv(self.labels_file)
            y = torch.tensor(labels_df["label"].values, dtype=torch.long)
        else:
            y = None
        
        self._data = Data(x=x, edge_index=edge_index, y=y)
        
        logger.info(
            f"Loaded custom data: {self._data.num_nodes} nodes, "
            f"{self._data.num_edges} edges"
        )
        
        return self._data
    
    def get_info(self) -> dict[str, Any]:
        """Get dataset information."""
        if self._data is None:
            self.load()
        
        return {
            "name": "custom",
            "num_nodes": self._data.num_nodes,
            "num_edges": self._data.num_edges,
            "num_features": self._data.x.shape[1] if self._data.x is not None else 0,
            "num_classes": len(set(self._data.y.tolist())) if self._data.y is not None else 0,
            "is_directed": False,
        }


def get_loader(dataset_name: str, **kwargs) -> BaseDataLoader:
    """
    Factory function to get appropriate data loader.
    
    Args:
        dataset_name: Name of dataset or path to file.
        **kwargs: Additional arguments for the loader.
        
    Returns:
        Appropriate DataLoader instance.
    """
    name_lower = dataset_name.lower()
    
    if name_lower in ["cora", "citeseer", "pubmed"]:
        return PlanetoidLoader(name_lower, **kwargs)
    elif name_lower == "karate":
        return KarateLoader()
    elif Path(dataset_name).exists():
        return NetworkXLoader(dataset_name, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def load_dataset(dataset_name: str, **kwargs) -> Data:
    """
    Convenience function to load a dataset.
    
    Args:
        dataset_name: Name of dataset.
        **kwargs: Additional arguments for the loader.
        
    Returns:
        PyTorch Geometric Data object.
    """
    loader = get_loader(dataset_name, **kwargs)
    return loader.load()
