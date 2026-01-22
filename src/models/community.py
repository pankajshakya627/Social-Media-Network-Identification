"""
Community detection algorithms.

Implements classical community detection methods including
Louvain, Leiden, and Spectral Clustering.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Literal

import networkx as nx
import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx

logger = logging.getLogger(__name__)


class BaseCommunityDetector(ABC):
    """Abstract base class for community detection."""
    
    @abstractmethod
    def detect(self, data: Data) -> np.ndarray:
        """
        Detect communities in graph.
        
        Args:
            data: PyTorch Geometric Data object.
            
        Returns:
            Array of community labels for each node.
        """
        pass
    
    @abstractmethod
    def get_modularity(self) -> float:
        """Get modularity score of detected communities."""
        pass


class LouvainDetector(BaseCommunityDetector):
    """
    Louvain community detection algorithm.
    
    Reference: Blondel et al., "Fast unfolding of communities in large networks", 2008.
    """
    
    def __init__(
        self,
        resolution: float = 1.0,
        random_state: int | None = None,
    ):
        """
        Initialize Louvain detector.
        
        Args:
            resolution: Resolution parameter (higher = smaller communities).
            random_state: Random seed for reproducibility.
        """
        self.resolution = resolution
        self.random_state = random_state
        self._partition: dict | None = None
        self._modularity: float = 0.0
        self._G: nx.Graph | None = None
    
    def detect(self, data: Data) -> np.ndarray:
        """Detect communities using Louvain method."""
        try:
            import community as community_louvain
        except ImportError:
            raise ImportError("python-louvain package required: pip install python-louvain")
        
        logger.info("Running Louvain community detection")
        
        # Convert to NetworkX
        self._G = to_networkx(data, to_undirected=True)
        
        # Run Louvain
        self._partition = community_louvain.best_partition(
            self._G,
            resolution=self.resolution,
            random_state=self.random_state,
        )
        
        # Calculate modularity
        self._modularity = community_louvain.modularity(self._partition, self._G)
        
        # Convert to array
        num_nodes = data.num_nodes
        labels = np.array([self._partition.get(i, 0) for i in range(num_nodes)])
        
        num_communities = len(set(labels))
        logger.info(
            f"Louvain found {num_communities} communities (modularity={self._modularity:.4f})"
        )
        
        return labels
    
    def get_modularity(self) -> float:
        """Get modularity score."""
        return self._modularity


class LeidenDetector(BaseCommunityDetector):
    """
    Leiden community detection algorithm.
    
    Reference: Traag et al., "From Louvain to Leiden", 2019.
    """
    
    def __init__(
        self,
        resolution: float = 1.0,
        n_iterations: int = -1,
        random_state: int | None = None,
    ):
        """
        Initialize Leiden detector.
        
        Args:
            resolution: Resolution parameter.
            n_iterations: Number of iterations (-1 for until convergence).
            random_state: Random seed.
        """
        self.resolution = resolution
        self.n_iterations = n_iterations
        self.random_state = random_state
        self._partition = None
        self._modularity: float = 0.0
    
    def detect(self, data: Data) -> np.ndarray:
        """Detect communities using Leiden method."""
        try:
            import igraph as ig
            import leidenalg
        except ImportError:
            raise ImportError("leidenalg and igraph required: pip install leidenalg igraph")
        
        logger.info("Running Leiden community detection")
        
        # Convert to igraph
        edge_index = data.edge_index.numpy()
        edges = list(zip(edge_index[0], edge_index[1]))
        G = ig.Graph(n=data.num_nodes, edges=edges, directed=False)
        G.simplify()  # Remove multi-edges and self-loops
        
        # Run Leiden
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        self._partition = leidenalg.find_partition(
            G,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=self.resolution,
            n_iterations=self.n_iterations,
        )
        
        # Get labels
        labels = np.array(self._partition.membership)
        
        # Calculate modularity
        self._modularity = self._partition.modularity
        
        num_communities = len(set(labels))
        logger.info(
            f"Leiden found {num_communities} communities (modularity={self._modularity:.4f})"
        )
        
        return labels
    
    def get_modularity(self) -> float:
        """Get modularity score."""
        return self._modularity


class SpectralDetector(BaseCommunityDetector):
    """
    Spectral clustering for community detection.
    
    Uses eigenvectors of the graph Laplacian for clustering.
    """
    
    def __init__(
        self,
        n_clusters: int = 10,
        assign_labels: Literal["kmeans", "discretize"] = "kmeans",
        random_state: int | None = None,
    ):
        """
        Initialize Spectral detector.
        
        Args:
            n_clusters: Number of communities to detect.
            assign_labels: Label assignment strategy.
            random_state: Random seed.
        """
        self.n_clusters = n_clusters
        self.assign_labels = assign_labels
        self.random_state = random_state
        self._labels: np.ndarray | None = None
        self._modularity: float = 0.0
    
    def detect(self, data: Data) -> np.ndarray:
        """Detect communities using spectral clustering."""
        logger.info(f"Running Spectral clustering with {self.n_clusters} clusters")
        
        # Build adjacency matrix
        num_nodes = data.num_nodes
        edge_index = data.edge_index.numpy()
        
        # Create sparse adjacency matrix
        from scipy.sparse import csr_matrix
        
        row, col = edge_index[0], edge_index[1]
        data_vals = np.ones(len(row))
        adj = csr_matrix((data_vals, (row, col)), shape=(num_nodes, num_nodes))
        
        # Handle small graphs
        n_clusters = min(self.n_clusters, num_nodes - 1)
        
        # Run spectral clustering
        clustering = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            assign_labels=self.assign_labels,
            random_state=self.random_state,
        )
        
        # Convert to dense for small graphs
        if num_nodes < 5000:
            adj_dense = adj.toarray()
        else:
            adj_dense = adj
        
        self._labels = clustering.fit_predict(adj_dense)
        
        # Calculate modularity
        G = to_networkx(data, to_undirected=True)
        self._modularity = self._compute_modularity(G, self._labels)
        
        num_communities = len(set(self._labels))
        logger.info(
            f"Spectral found {num_communities} communities (modularity={self._modularity:.4f})"
        )
        
        return self._labels
    
    def _compute_modularity(self, G: nx.Graph, labels: np.ndarray) -> float:
        """Compute modularity score."""
        try:
            import community as community_louvain
            partition = {i: labels[i] for i in range(len(labels))}
            return community_louvain.modularity(partition, G)
        except ImportError:
            return 0.0
    
    def get_modularity(self) -> float:
        """Get modularity score."""
        return self._modularity


class CommunityDetector:
    """
    Unified interface for community detection.
    
    Supports multiple algorithms and ensemble methods.
    """
    
    ALGORITHMS = {
        "louvain": LouvainDetector,
        "leiden": LeidenDetector,
        "spectral": SpectralDetector,
    }
    
    def __init__(
        self,
        algorithm: Literal["louvain", "leiden", "spectral"] = "louvain",
        **kwargs,
    ):
        """
        Initialize community detector.
        
        Args:
            algorithm: Detection algorithm to use.
            **kwargs: Algorithm-specific parameters.
        """
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        self.algorithm = algorithm
        self._detector = self.ALGORITHMS[algorithm](**kwargs)
    
    def detect(self, data: Data) -> np.ndarray:
        """Detect communities."""
        return self._detector.detect(data)
    
    def detect_all(
        self,
        data: Data,
        algorithms: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Run multiple detection algorithms.
        
        Args:
            data: Graph data.
            algorithms: Algorithms to run (default: all).
            
        Returns:
            Dictionary of algorithm -> community labels.
        """
        algorithms = algorithms or list(self.ALGORITHMS.keys())
        results = {}
        
        for alg in algorithms:
            try:
                detector = self.ALGORITHMS[alg]()
                results[alg] = detector.detect(data)
            except ImportError as e:
                logger.warning(f"Skipping {alg}: {e}")
            except Exception as e:
                logger.error(f"Error in {alg}: {e}")
        
        return results
    
    def get_modularity(self) -> float:
        """Get modularity of last detection."""
        return self._detector.get_modularity()
    
    def to_tensor(self, labels: np.ndarray) -> torch.Tensor:
        """Convert labels to tensor."""
        return torch.tensor(labels, dtype=torch.long)
