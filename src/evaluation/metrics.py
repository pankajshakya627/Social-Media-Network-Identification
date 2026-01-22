"""
Evaluation metrics for graph neural networks.

Provides comprehensive metrics for node classification,
community detection, and graph-level tasks.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    matthews_corrcoef,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Comprehensive metrics calculator for graph ML tasks.
    
    Supports metrics for:
    - Node classification
    - Community detection
    - Embedding quality
    """
    
    def __init__(self, average: str = "macro"):
        """
        Initialize metrics calculator.
        
        Args:
            average: Averaging method for multi-class metrics.
        """
        self.average = average
    
    def compute_classification_metrics(
        self,
        y_true: np.ndarray | torch.Tensor,
        y_pred: np.ndarray | torch.Tensor,
        y_prob: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_prob: Optional prediction probabilities for AUC.
            
        Returns:
            Dictionary of metrics.
        """
        # Convert tensors to numpy
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.cpu().numpy()
        if y_prob is not None and isinstance(y_prob, torch.Tensor):
            y_prob = y_prob.cpu().numpy()
        
        metrics = {}
        
        # Basic metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
        metrics["f1_micro"] = f1_score(y_true, y_pred, average="micro", zero_division=0)
        metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        
        metrics["precision_macro"] = precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )
        metrics["recall_macro"] = recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )
        
        # Matthews Correlation Coefficient
        metrics["mcc"] = matthews_corrcoef(y_true, y_pred)
        
        # AUC-ROC (if probabilities provided)
        if y_prob is not None:
            try:
                n_classes = y_prob.shape[1] if len(y_prob.shape) > 1 else 2
                if n_classes == 2:
                    # Binary classification
                    prob = y_prob[:, 1] if len(y_prob.shape) > 1 else y_prob
                    metrics["auc_roc"] = roc_auc_score(y_true, prob)
                else:
                    # Multi-class: one-vs-rest
                    metrics["auc_roc"] = roc_auc_score(
                        y_true, y_prob, multi_class="ovr", average="macro"
                    )
            except Exception as e:
                logger.warning(f"Could not compute AUC-ROC: {e}")
                metrics["auc_roc"] = 0.0
        
        return metrics
    
    def compute_community_metrics(
        self,
        y_true: np.ndarray | torch.Tensor,
        y_pred: np.ndarray | torch.Tensor,
        modularity: float | None = None,
    ) -> dict[str, float]:
        """
        Compute community detection metrics.
        
        Args:
            y_true: True community labels.
            y_pred: Predicted community labels.
            modularity: Optional pre-computed modularity.
            
        Returns:
            Dictionary of metrics.
        """
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.cpu().numpy()
        
        metrics = {}
        
        # Normalized Mutual Information
        metrics["nmi"] = normalized_mutual_info_score(y_true, y_pred)
        
        # Adjusted Rand Index
        metrics["ari"] = adjusted_rand_score(y_true, y_pred)
        
        # Number of communities
        metrics["num_communities_true"] = len(np.unique(y_true))
        metrics["num_communities_pred"] = len(np.unique(y_pred))
        
        # Modularity (if provided)
        if modularity is not None:
            metrics["modularity"] = modularity
        
        return metrics
    
    def compute_embedding_metrics(
        self,
        embeddings: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, float]:
        """
        Compute embedding quality metrics.
        
        Args:
            embeddings: Node embeddings.
            labels: Optional node labels for supervised metrics.
            
        Returns:
            Dictionary of metrics.
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        if labels is not None and isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        metrics = {}
        
        # Silhouette score (requires labels)
        if labels is not None and len(np.unique(labels)) > 1:
            try:
                # Sample if too large
                if len(embeddings) > 10000:
                    idx = np.random.choice(len(embeddings), 10000, replace=False)
                    emb_sample = embeddings[idx]
                    labels_sample = labels[idx]
                else:
                    emb_sample = embeddings
                    labels_sample = labels
                
                metrics["silhouette"] = silhouette_score(emb_sample, labels_sample)
            except Exception as e:
                logger.warning(f"Could not compute silhouette: {e}")
                metrics["silhouette"] = 0.0
            
            # Clustering purity
            metrics["clustering_purity"] = self._compute_purity(labels, embeddings)
        
        # Embedding statistics
        metrics["embedding_dim"] = embeddings.shape[1]
        metrics["embedding_norm_mean"] = np.linalg.norm(embeddings, axis=1).mean()
        metrics["embedding_variance"] = embeddings.var()
        
        return metrics
    
    def _compute_purity(
        self,
        labels: np.ndarray,
        embeddings: np.ndarray,
        n_clusters: int | None = None,
    ) -> float:
        """Compute clustering purity."""
        from sklearn.cluster import KMeans
        
        n_clusters = n_clusters or len(np.unique(labels))
        
        try:
            # Sample if too large
            if len(embeddings) > 10000:
                idx = np.random.choice(len(embeddings), 10000, replace=False)
                embeddings = embeddings[idx]
                labels = labels[idx]
            
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            # Compute purity
            purity = 0
            for cluster in range(n_clusters):
                mask = cluster_labels == cluster
                if mask.sum() > 0:
                    counts = np.bincount(labels[mask])
                    purity += counts.max()
            
            return purity / len(labels)
        except Exception as e:
            logger.warning(f"Could not compute purity: {e}")
            return 0.0
    
    def compute_all_metrics(
        self,
        y_true: np.ndarray | torch.Tensor,
        y_pred: np.ndarray | torch.Tensor,
        y_prob: np.ndarray | torch.Tensor | None = None,
        embeddings: np.ndarray | torch.Tensor | None = None,
        community_true: np.ndarray | torch.Tensor | None = None,
        community_pred: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, float]:
        """
        Compute all applicable metrics.
        
        Returns combined dictionary of all metrics.
        """
        all_metrics = {}
        
        # Classification metrics
        all_metrics.update(
            self.compute_classification_metrics(y_true, y_pred, y_prob)
        )
        
        # Embedding metrics
        if embeddings is not None:
            all_metrics.update(
                self.compute_embedding_metrics(embeddings, y_true)
            )
        
        # Community metrics
        if community_true is not None and community_pred is not None:
            community_metrics = self.compute_community_metrics(
                community_true, community_pred
            )
            all_metrics.update({f"community_{k}": v for k, v in community_metrics.items()})
        
        return all_metrics
