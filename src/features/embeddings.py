"""
Graph embedding methods: Node2Vec and DeepWalk.

Learns node embeddings using random walk-based approaches
that preserve network neighborhood structure.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from gensim.models import Word2Vec
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx

from src.config import get_config

logger = logging.getLogger(__name__)


class BaseEmbedding(ABC):
    """Abstract base class for graph embeddings."""
    
    @abstractmethod
    def fit(self, data: Data) -> "BaseEmbedding":
        """Fit embedding model to data."""
        pass
    
    @abstractmethod
    def transform(self, data: Data) -> torch.Tensor:
        """Transform data to embeddings."""
        pass
    
    def fit_transform(self, data: Data) -> torch.Tensor:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)
    
    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Save embedding model."""
        pass
    
    @abstractmethod
    def load(self, path: str | Path) -> "BaseEmbedding":
        """Load embedding model."""
        pass


class Node2VecEmbedding(BaseEmbedding):
    """
    Node2Vec embedding implementation.
    
    Reference: Grover & Leskovec, "node2vec: Scalable Feature Learning for Networks", KDD 2016.
    """
    
    def __init__(
        self,
        dimensions: int = 128,
        walk_length: int = 80,
        num_walks: int = 10,
        p: float = 1.0,
        q: float = 1.0,
        workers: int = 4,
        window: int = 10,
        min_count: int = 1,
        batch_words: int = 4,
        seed: int | None = None,
    ):
        """
        Initialize Node2Vec.
        
        Args:
            dimensions: Embedding dimension.
            walk_length: Length of random walks.
            num_walks: Number of walks per node.
            p: Return parameter (controls likelihood of revisiting).
            q: In-out parameter (controls BFS vs DFS behavior).
            workers: Number of parallel workers.
            window: Window size for Skip-gram.
            min_count: Minimum word count for Word2Vec.
            batch_words: Words per batch for training.
            seed: Random seed.
        """
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.p = p
        self.q = q
        self.workers = workers
        self.window = window
        self.min_count = min_count
        self.batch_words = batch_words
        self.seed = seed or get_config().project.seed
        
        self._model: Word2Vec | None = None
        self._G: nx.Graph | None = None
    
    def fit(self, data: Data) -> "Node2VecEmbedding":
        """
        Fit Node2Vec model.
        
        Args:
            data: PyTorch Geometric Data object.
            
        Returns:
            Self for method chaining.
        """
        logger.info("Fitting Node2Vec model")
        
        # Convert to NetworkX
        self._G = to_networkx(data, to_undirected=True)
        
        # Precompute transition probabilities
        self._precompute_transition_probs()
        
        # Generate walks
        walks = self._generate_walks()
        
        # Train Word2Vec
        self._model = Word2Vec(
            sentences=walks,
            vector_size=self.dimensions,
            window=self.window,
            min_count=self.min_count,
            sg=1,  # Skip-gram
            workers=self.workers,
            seed=self.seed,
        )
        
        logger.info(f"Node2Vec fitted with {self.dimensions} dimensions")
        
        return self
    
    def _precompute_transition_probs(self) -> None:
        """Precompute transition probabilities for biased random walks."""
        self._alias_nodes = {}
        self._alias_edges = {}
        
        for node in self._G.nodes():
            neighbors = list(self._G.neighbors(node))
            if len(neighbors) > 0:
                probs = [1.0 / len(neighbors)] * len(neighbors)
                self._alias_nodes[node] = self._create_alias_table(probs)
        
        for edge in self._G.edges():
            self._alias_edges[edge] = self._get_alias_edge(edge[0], edge[1])
            if not self._G.is_directed():
                self._alias_edges[(edge[1], edge[0])] = self._get_alias_edge(edge[1], edge[0])
    
    def _get_alias_edge(self, src: int, dst: int) -> tuple:
        """Compute unnormalized transition probability between src and dst."""
        neighbors = list(self._G.neighbors(dst))
        if len(neighbors) == 0:
            return ([], [])
        
        unnormalized_probs = []
        for neighbor in neighbors:
            if neighbor == src:
                unnormalized_probs.append(1.0 / self.p)
            elif self._G.has_edge(neighbor, src):
                unnormalized_probs.append(1.0)
            else:
                unnormalized_probs.append(1.0 / self.q)
        
        norm_const = sum(unnormalized_probs)
        normalized_probs = [p / norm_const for p in unnormalized_probs]
        
        return self._create_alias_table(normalized_probs)
    
    def _create_alias_table(self, probs: list[float]) -> tuple:
        """Create alias table for efficient sampling."""
        K = len(probs)
        q = np.zeros(K)
        J = np.zeros(K, dtype=np.int32)
        
        smaller = []
        larger = []
        
        for kk, prob in enumerate(probs):
            q[kk] = K * prob
            if q[kk] < 1.0:
                smaller.append(kk)
            else:
                larger.append(kk)
        
        while len(smaller) > 0 and len(larger) > 0:
            small = smaller.pop()
            large = larger.pop()
            
            J[small] = large
            q[large] = q[large] + q[small] - 1.0
            
            if q[large] < 1.0:
                smaller.append(large)
            else:
                larger.append(large)
        
        return (J, q)
    
    def _alias_sample(self, J: np.ndarray, q: np.ndarray) -> int:
        """Sample from alias table."""
        K = len(J)
        kk = int(np.floor(np.random.rand() * K))
        if np.random.rand() < q[kk]:
            return kk
        else:
            return J[kk]
    
    def _generate_walks(self) -> list[list[str]]:
        """Generate random walks."""
        walks = []
        nodes = list(self._G.nodes())
        
        for _ in range(self.num_walks):
            np.random.shuffle(nodes)
            for node in nodes:
                walk = self._node2vec_walk(node)
                walks.append([str(n) for n in walk])
        
        return walks
    
    def _node2vec_walk(self, start_node: int) -> list[int]:
        """Perform a single biased random walk."""
        walk = [start_node]
        
        while len(walk) < self.walk_length:
            cur = walk[-1]
            neighbors = list(self._G.neighbors(cur))
            
            if len(neighbors) == 0:
                break
            
            if len(walk) == 1:
                # First step: uniform random
                if cur in self._alias_nodes:
                    J, q = self._alias_nodes[cur]
                    walk.append(neighbors[self._alias_sample(J, q)])
                else:
                    walk.append(np.random.choice(neighbors))
            else:
                # Subsequent steps: biased by p and q
                prev = walk[-2]
                edge = (prev, cur)
                
                if edge in self._alias_edges:
                    J, q = self._alias_edges[edge]
                    if len(J) > 0:
                        walk.append(neighbors[self._alias_sample(J, q)])
                    else:
                        walk.append(np.random.choice(neighbors))
                else:
                    walk.append(np.random.choice(neighbors))
        
        return walk
    
    def transform(self, data: Data) -> torch.Tensor:
        """
        Get embeddings for all nodes.
        
        Args:
            data: PyTorch Geometric Data object.
            
        Returns:
            Embedding tensor of shape (num_nodes, dimensions).
        """
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        num_nodes = data.num_nodes
        embeddings = np.zeros((num_nodes, self.dimensions))
        
        for node in range(num_nodes):
            if str(node) in self._model.wv:
                embeddings[node] = self._model.wv[str(node)]
        
        return torch.tensor(embeddings, dtype=torch.float)
    
    def save(self, path: str | Path) -> None:
        """Save model to file."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        self._model.save(str(path))
    
    def load(self, path: str | Path) -> "Node2VecEmbedding":
        """Load model from file."""
        self._model = Word2Vec.load(str(path))
        return self


class DeepWalkEmbedding(BaseEmbedding):
    """
    DeepWalk embedding implementation.
    
    Reference: Perozzi et al., "DeepWalk: Online Learning of Social Representations", KDD 2014.
    
    Note: DeepWalk is a special case of Node2Vec with p=1 and q=1.
    """
    
    def __init__(
        self,
        dimensions: int = 128,
        walk_length: int = 80,
        num_walks: int = 10,
        workers: int = 4,
        window: int = 10,
        min_count: int = 1,
        seed: int | None = None,
    ):
        """
        Initialize DeepWalk.
        
        Args:
            dimensions: Embedding dimension.
            walk_length: Length of random walks.
            num_walks: Number of walks per node.
            workers: Number of parallel workers.
            window: Window size for Skip-gram.
            min_count: Minimum word count.
            seed: Random seed.
        """
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.workers = workers
        self.window = window
        self.min_count = min_count
        self.seed = seed or get_config().project.seed
        
        self._model: Word2Vec | None = None
        self._G: nx.Graph | None = None
    
    def fit(self, data: Data) -> "DeepWalkEmbedding":
        """Fit DeepWalk model."""
        logger.info("Fitting DeepWalk model")
        
        # Convert to NetworkX
        self._G = to_networkx(data, to_undirected=True)
        
        # Generate random walks
        walks = self._generate_walks()
        
        # Train Word2Vec
        self._model = Word2Vec(
            sentences=walks,
            vector_size=self.dimensions,
            window=self.window,
            min_count=self.min_count,
            sg=1,
            workers=self.workers,
            seed=self.seed,
        )
        
        logger.info(f"DeepWalk fitted with {self.dimensions} dimensions")
        
        return self
    
    def _generate_walks(self) -> list[list[str]]:
        """Generate uniform random walks."""
        walks = []
        nodes = list(self._G.nodes())
        
        np.random.seed(self.seed)
        
        for _ in range(self.num_walks):
            np.random.shuffle(nodes)
            for node in nodes:
                walk = self._random_walk(node)
                walks.append([str(n) for n in walk])
        
        return walks
    
    def _random_walk(self, start_node: int) -> list[int]:
        """Perform uniform random walk."""
        walk = [start_node]
        
        while len(walk) < self.walk_length:
            cur = walk[-1]
            neighbors = list(self._G.neighbors(cur))
            
            if len(neighbors) == 0:
                break
            
            walk.append(np.random.choice(neighbors))
        
        return walk
    
    def transform(self, data: Data) -> torch.Tensor:
        """Get embeddings for all nodes."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        num_nodes = data.num_nodes
        embeddings = np.zeros((num_nodes, self.dimensions))
        
        for node in range(num_nodes):
            if str(node) in self._model.wv:
                embeddings[node] = self._model.wv[str(node)]
        
        return torch.tensor(embeddings, dtype=torch.float)
    
    def save(self, path: str | Path) -> None:
        """Save model to file."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        self._model.save(str(path))
    
    def load(self, path: str | Path) -> "DeepWalkEmbedding":
        """Load model from file."""
        self._model = Word2Vec.load(str(path))
        return self
