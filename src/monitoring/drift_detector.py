"""
Data and model drift detection using Evidently.

Monitors for distribution shifts in input data and model predictions
to trigger alerts and retraining.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.config import get_config

logger = logging.getLogger(__name__)


class DriftDetector:
    """
    Drift detection for graph ML models.
    
    Monitors:
    - Feature distribution drift
    - Prediction distribution drift
    - Graph structure changes
    """
    
    def __init__(
        self,
        reference_data: Data | None = None,
        threshold: float = 0.1,
        output_dir: str | Path = "reports/drift",
    ):
        """
        Initialize drift detector.
        
        Args:
            reference_data: Reference data for comparison.
            threshold: Drift threshold for alerting.
            output_dir: Directory for drift reports.
        """
        self.reference_data = reference_data
        self.threshold = threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Store reference statistics
        self._reference_stats: dict[str, Any] = {}
        
        if reference_data is not None:
            self._compute_reference_stats(reference_data)
    
    def set_reference(self, data: Data) -> None:
        """Set reference data for comparison."""
        self.reference_data = data
        self._compute_reference_stats(data)
        logger.info("Reference data updated")
    
    def _compute_reference_stats(self, data: Data) -> None:
        """Compute reference statistics."""
        x = data.x.numpy() if isinstance(data.x, torch.Tensor) else data.x
        
        self._reference_stats = {
            "feature_mean": np.mean(x, axis=0),
            "feature_std": np.std(x, axis=0),
            "feature_min": np.min(x, axis=0),
            "feature_max": np.max(x, axis=0),
            "num_nodes": data.num_nodes,
            "num_edges": data.num_edges,
            "avg_degree": data.num_edges / data.num_nodes,
            "timestamp": datetime.now().isoformat(),
        }
    
    def detect_feature_drift(
        self,
        current_data: Data,
    ) -> dict[str, Any]:
        """
        Detect feature distribution drift.
        
        Args:
            current_data: Current data to compare.
            
        Returns:
            Drift detection results.
        """
        if not self._reference_stats:
            raise ValueError("Reference data not set. Call set_reference() first.")
        
        x_curr = current_data.x.numpy() if isinstance(current_data.x, torch.Tensor) else current_data.x
        
        # Compute current statistics
        curr_mean = np.mean(x_curr, axis=0)
        curr_std = np.std(x_curr, axis=0)
        
        # Compute drift metrics
        ref_mean = self._reference_stats["feature_mean"]
        ref_std = self._reference_stats["feature_std"]
        
        # Standardized mean difference
        mean_diff = np.abs(curr_mean - ref_mean) / (ref_std + 1e-8)
        
        # Statistical tests per feature
        from scipy import stats
        
        drift_detected = []
        p_values = []
        
        for i in range(x_curr.shape[1]):
            ref_samples = np.random.normal(ref_mean[i], ref_std[i] + 1e-8, size=1000)
            curr_samples = x_curr[:, i]
            
            # Kolmogorov-Smirnov test
            ks_stat, p_value = stats.ks_2samp(ref_samples, curr_samples[:1000])
            p_values.append(p_value)
            drift_detected.append(p_value < 0.05)
        
        # Overall drift score
        drift_score = np.mean(mean_diff)
        is_drifted = drift_score > self.threshold
        
        results = {
            "drift_detected": is_drifted,
            "drift_score": float(drift_score),
            "mean_difference": mean_diff.tolist(),
            "features_drifted": sum(drift_detected),
            "total_features": len(drift_detected),
            "p_values": p_values,
            "timestamp": datetime.now().isoformat(),
        }
        
        if is_drifted:
            logger.warning(f"Feature drift detected! Score: {drift_score:.4f}")
        
        return results
    
    def detect_prediction_drift(
        self,
        reference_predictions: np.ndarray | torch.Tensor,
        current_predictions: np.ndarray | torch.Tensor,
    ) -> dict[str, Any]:
        """
        Detect prediction distribution drift.
        
        Args:
            reference_predictions: Reference prediction distribution.
            current_predictions: Current predictions.
            
        Returns:
            Drift detection results.
        """
        if isinstance(reference_predictions, torch.Tensor):
            reference_predictions = reference_predictions.cpu().numpy()
        if isinstance(current_predictions, torch.Tensor):
            current_predictions = current_predictions.cpu().numpy()
        
        from scipy import stats
        
        # Chi-square test for categorical predictions
        ref_counts = np.bincount(reference_predictions, minlength=max(reference_predictions.max(), current_predictions.max()) + 1)
        curr_counts = np.bincount(current_predictions, minlength=max(reference_predictions.max(), current_predictions.max()) + 1)
        
        # Normalize
        ref_dist = ref_counts / ref_counts.sum()
        curr_dist = curr_counts / curr_counts.sum()
        
        # Jensen-Shannon divergence
        from scipy.spatial.distance import jensenshannon
        js_divergence = jensenshannon(ref_dist, curr_dist)
        
        # Population Stability Index (PSI)
        psi = self._compute_psi(ref_dist, curr_dist)
        
        is_drifted = js_divergence > self.threshold or psi > 0.2
        
        results = {
            "drift_detected": is_drifted,
            "js_divergence": float(js_divergence),
            "psi": float(psi),
            "reference_distribution": ref_dist.tolist(),
            "current_distribution": curr_dist.tolist(),
            "timestamp": datetime.now().isoformat(),
        }
        
        if is_drifted:
            logger.warning(f"Prediction drift detected! JS: {js_divergence:.4f}, PSI: {psi:.4f}")
        
        return results
    
    def _compute_psi(self, expected: np.ndarray, actual: np.ndarray) -> float:
        """Compute Population Stability Index."""
        epsilon = 1e-8
        expected = np.clip(expected, epsilon, 1)
        actual = np.clip(actual, epsilon, 1)
        
        psi = np.sum((actual - expected) * np.log(actual / expected))
        return psi
    
    def detect_structure_drift(
        self,
        current_data: Data,
    ) -> dict[str, Any]:
        """
        Detect graph structure drift.
        
        Args:
            current_data: Current graph data.
            
        Returns:
            Structure drift results.
        """
        if not self._reference_stats:
            raise ValueError("Reference data not set.")
        
        ref_nodes = self._reference_stats["num_nodes"]
        ref_edges = self._reference_stats["num_edges"]
        ref_degree = self._reference_stats["avg_degree"]
        
        curr_nodes = current_data.num_nodes
        curr_edges = current_data.num_edges
        curr_degree = curr_edges / curr_nodes
        
        node_change = abs(curr_nodes - ref_nodes) / ref_nodes
        edge_change = abs(curr_edges - ref_edges) / ref_edges
        degree_change = abs(curr_degree - ref_degree) / ref_degree
        
        is_drifted = max(node_change, edge_change, degree_change) > self.threshold
        
        results = {
            "drift_detected": is_drifted,
            "node_change": float(node_change),
            "edge_change": float(edge_change),
            "degree_change": float(degree_change),
            "reference_nodes": ref_nodes,
            "current_nodes": curr_nodes,
            "reference_edges": ref_edges,
            "current_edges": curr_edges,
            "timestamp": datetime.now().isoformat(),
        }
        
        if is_drifted:
            logger.warning(f"Structure drift detected!")
        
        return results
    
    def generate_report(
        self,
        current_data: Data,
        predictions: np.ndarray | None = None,
        reference_predictions: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Generate comprehensive drift report.
        
        Args:
            current_data: Current data.
            predictions: Current predictions.
            reference_predictions: Reference predictions.
            
        Returns:
            Complete drift report.
        """
        report = {
            "timestamp": datetime.now().isoformat(),
            "feature_drift": self.detect_feature_drift(current_data),
            "structure_drift": self.detect_structure_drift(current_data),
        }
        
        if predictions is not None and reference_predictions is not None:
            report["prediction_drift"] = self.detect_prediction_drift(
                reference_predictions, predictions
            )
        
        # Overall drift status
        any_drift = (
            report["feature_drift"]["drift_detected"] or
            report["structure_drift"]["drift_detected"] or
            report.get("prediction_drift", {}).get("drift_detected", False)
        )
        
        report["overall_drift_detected"] = any_drift
        
        # Save report
        report_path = self.output_dir / f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Drift report saved to {report_path}")
        
        return report
