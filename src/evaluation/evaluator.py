"""
Model evaluator for comprehensive model assessment.

Provides evaluation utilities including cross-validation,
statistical comparison, and model benchmarking.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
import torch
from torch_geometric.data import Data

from src.models.base import BaseModel
from src.evaluation.metrics import MetricsCalculator

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluator.
    
    Provides:
    - Single model evaluation
    - Cross-validation
    - Model comparison
    - Statistical tests
    """
    
    def __init__(
        self,
        metrics_calculator: MetricsCalculator | None = None,
        device: str | torch.device = "cpu",
    ):
        """
        Initialize evaluator.
        
        Args:
            metrics_calculator: Metrics calculator instance.
            device: Device for evaluation.
        """
        self.metrics = metrics_calculator or MetricsCalculator()
        self.device = torch.device(device)
    
    def evaluate(
        self,
        model: BaseModel,
        data: Data,
        mask: str | torch.Tensor = "test",
        return_predictions: bool = False,
    ) -> dict[str, Any]:
        """
        Evaluate model on data.
        
        Args:
            model: Model to evaluate.
            data: Data object.
            mask: Mask type ('train', 'val', 'test') or tensor.
            return_predictions: Whether to return predictions.
            
        Returns:
            Dictionary of evaluation results.
        """
        model = model.to(self.device)
        model.eval()
        data = data.to(self.device)
        
        # Get mask
        if isinstance(mask, str):
            mask_tensor = getattr(data, f"{mask}_mask", torch.ones(
                data.num_nodes, dtype=torch.bool, device=self.device
            ))
        else:
            mask_tensor = mask.to(self.device)
        
        results = {}
        
        with torch.no_grad():
            # Forward pass
            output = model(data.x, data.edge_index)
            
            # Extract logits
            if isinstance(output, dict):
                logits = output.get("node", output.get("logits"))
                embeddings = output.get("embeddings")
            else:
                logits = output
                embeddings = model.get_embeddings(data)
            
            # Get predictions
            y_prob = torch.softmax(logits, dim=1)
            y_pred = logits.argmax(dim=1)
            
            # Apply mask
            y_true_masked = data.y[mask_tensor]
            y_pred_masked = y_pred[mask_tensor]
            y_prob_masked = y_prob[mask_tensor]
            embeddings_masked = embeddings[mask_tensor] if embeddings is not None else None
            
            # Compute metrics
            results["classification"] = self.metrics.compute_classification_metrics(
                y_true_masked, y_pred_masked, y_prob_masked
            )
            
            if embeddings_masked is not None:
                results["embedding"] = self.metrics.compute_embedding_metrics(
                    embeddings_masked, y_true_masked
                )
            
            # Flatten metrics
            flat_results = {}
            for category, metrics in results.items():
                for name, value in metrics.items():
                    flat_results[f"{category}_{name}"] = value
            
            if return_predictions:
                flat_results["predictions"] = y_pred_masked.cpu()
                flat_results["probabilities"] = y_prob_masked.cpu()
                flat_results["embeddings"] = embeddings_masked.cpu() if embeddings_masked is not None else None
        
        return flat_results
    
    def cross_validate(
        self,
        model_factory: Callable[[], BaseModel],
        data: Data,
        n_splits: int = 5,
        stratified: bool = True,
        train_fn: Callable | None = None,
    ) -> dict[str, Any]:
        """
        Perform k-fold cross-validation.
        
        Args:
            model_factory: Function that creates a new model instance.
            data: Data object.
            n_splits: Number of CV splits.
            stratified: Use stratified splits.
            train_fn: Training function (model, data, train_mask, val_mask) -> model.
            
        Returns:
            Cross-validation results.
        """
        from src.data.preprocessor import DataSplitter
        
        all_metrics = []
        
        for fold in range(n_splits):
            logger.info(f"Cross-validation fold {fold + 1}/{n_splits}")
            
            # Create new model
            model = model_factory()
            
            # Create fold-specific split
            splitter = DataSplitter(
                train_ratio=0.8,
                val_ratio=0.1,
                test_ratio=0.1,
                stratified=stratified,
                seed=42 + fold,
            )
            fold_data = splitter.apply_split(data.clone())
            
            # Train model
            if train_fn is not None:
                model = train_fn(model, fold_data, fold_data.train_mask, fold_data.val_mask)
            
            # Evaluate
            fold_metrics = self.evaluate(model, fold_data, mask="test")
            all_metrics.append(fold_metrics)
        
        # Aggregate results
        aggregated = self._aggregate_cv_results(all_metrics)
        
        return aggregated
    
    def _aggregate_cv_results(
        self,
        all_metrics: list[dict],
    ) -> dict[str, Any]:
        """Aggregate cross-validation results."""
        aggregated = {"fold_results": all_metrics}
        
        # Compute mean and std for each metric
        metric_names = [k for k in all_metrics[0].keys() if not k.startswith(("predictions", "prob", "emb"))]
        
        for name in metric_names:
            values = [m[name] for m in all_metrics if name in m]
            if values:
                aggregated[f"{name}_mean"] = np.mean(values)
                aggregated[f"{name}_std"] = np.std(values)
        
        return aggregated
    
    def compare_models(
        self,
        models: dict[str, BaseModel],
        data: Data,
        mask: str = "test",
    ) -> dict[str, dict]:
        """
        Compare multiple models.
        
        Args:
            models: Dictionary of model name -> model.
            data: Data object.
            mask: Evaluation mask.
            
        Returns:
            Comparison results.
        """
        results = {}
        
        for name, model in models.items():
            logger.info(f"Evaluating {name}")
            results[name] = self.evaluate(model, data, mask)
        
        # Create summary
        summary = self._create_comparison_summary(results)
        
        return {
            "model_results": results,
            "summary": summary,
        }
    
    def _create_comparison_summary(
        self,
        results: dict[str, dict],
    ) -> dict[str, Any]:
        """Create comparison summary table."""
        import pandas as pd
        
        # Extract key metrics
        metrics = ["classification_accuracy", "classification_f1_macro", "classification_mcc"]
        
        summary_data = []
        for model_name, model_results in results.items():
            row = {"model": model_name}
            for metric in metrics:
                row[metric] = model_results.get(metric, 0.0)
            summary_data.append(row)
        
        df = pd.DataFrame(summary_data)
        
        # Find best model for each metric
        best_models = {}
        for metric in metrics:
            if metric in df.columns:
                best_idx = df[metric].idxmax()
                best_models[metric] = df.loc[best_idx, "model"]
        
        return {
            "table": df.to_dict(),
            "best_models": best_models,
        }
    
    def statistical_test(
        self,
        results_a: list[float],
        results_b: list[float],
        test: str = "wilcoxon",
    ) -> dict[str, float]:
        """
        Perform statistical significance test.
        
        Args:
            results_a: Results from model A.
            results_b: Results from model B.
            test: Test type ('wilcoxon', 'ttest', 'mcnemar').
            
        Returns:
            Test results with p-value.
        """
        from scipy import stats
        
        if test == "wilcoxon":
            statistic, p_value = stats.wilcoxon(results_a, results_b)
        elif test == "ttest":
            statistic, p_value = stats.ttest_rel(results_a, results_b)
        else:
            raise ValueError(f"Unknown test: {test}")
        
        return {
            "test": test,
            "statistic": statistic,
            "p_value": p_value,
            "significant_0.05": p_value < 0.05,
            "significant_0.01": p_value < 0.01,
        }
