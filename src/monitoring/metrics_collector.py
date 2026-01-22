"""
Metrics collection and export for Prometheus/Grafana.

Provides utilities for tracking model performance, latency,
and system metrics in production.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable
from functools import wraps

from prometheus_client import Counter, Gauge, Histogram, Summary, Info

logger = logging.getLogger(__name__)


class MetricsCollector:
    """
    Production metrics collector.
    
    Exports metrics to Prometheus for monitoring in Grafana.
    """
    
    def __init__(self, prefix: str = "smni"):
        """
        Initialize metrics collector.
        
        Args:
            prefix: Metric name prefix.
        """
        self.prefix = prefix
        
        # Counters
        self.prediction_counter = Counter(
            f"{prefix}_predictions_total",
            "Total number of predictions made",
            ["model", "dataset"],
        )
        
        self.training_counter = Counter(
            f"{prefix}_training_runs_total",
            "Total number of training runs",
            ["model", "dataset", "status"],
        )
        
        self.error_counter = Counter(
            f"{prefix}_errors_total",
            "Total number of errors",
            ["type", "component"],
        )
        
        # Gauges
        self.model_accuracy = Gauge(
            f"{prefix}_model_accuracy",
            "Current model accuracy",
            ["model", "dataset", "split"],
        )
        
        self.model_loss = Gauge(
            f"{prefix}_model_loss",
            "Current model loss",
            ["model", "dataset", "split"],
        )
        
        self.current_epoch = Gauge(
            f"{prefix}_current_epoch",
            "Current training epoch",
            ["model"],
        )
        
        self.learning_rate = Gauge(
            f"{prefix}_learning_rate",
            "Current learning rate",
            ["model"],
        )
        
        self.gpu_memory_used = Gauge(
            f"{prefix}_gpu_memory_bytes",
            "GPU memory used in bytes",
        )
        
        # Histograms
        self.prediction_latency = Histogram(
            f"{prefix}_prediction_latency_seconds",
            "Prediction latency in seconds",
            ["model"],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
        )
        
        self.training_epoch_duration = Histogram(
            f"{prefix}_training_epoch_seconds",
            "Training epoch duration in seconds",
            ["model"],
            buckets=[1, 5, 10, 30, 60, 120, 300, 600],
        )
        
        self.batch_processing_time = Histogram(
            f"{prefix}_batch_processing_seconds",
            "Batch processing time",
            ["model", "phase"],
            buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
        )
        
        # Summary
        self.feature_values = Summary(
            f"{prefix}_feature_values",
            "Feature value distribution",
            ["feature_idx"],
        )
        
        # Info
        self.model_info = Info(
            f"{prefix}_model_info",
            "Model information",
        )
    
    def record_prediction(
        self,
        model: str,
        dataset: str,
        latency: float,
    ) -> None:
        """Record a prediction event."""
        self.prediction_counter.labels(model=model, dataset=dataset).inc()
        self.prediction_latency.labels(model=model).observe(latency)
    
    def record_training_metrics(
        self,
        model: str,
        dataset: str,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        lr: float,
        epoch_duration: float,
    ) -> None:
        """Record training metrics."""
        self.current_epoch.labels(model=model).set(epoch)
        self.learning_rate.labels(model=model).set(lr)
        
        self.model_loss.labels(model=model, dataset=dataset, split="train").set(train_loss)
        self.model_loss.labels(model=model, dataset=dataset, split="val").set(val_loss)
        
        self.model_accuracy.labels(model=model, dataset=dataset, split="train").set(train_acc)
        self.model_accuracy.labels(model=model, dataset=dataset, split="val").set(val_acc)
        
        self.training_epoch_duration.labels(model=model).observe(epoch_duration)
    
    def record_training_complete(
        self,
        model: str,
        dataset: str,
        success: bool = True,
    ) -> None:
        """Record training completion."""
        status = "success" if success else "failed"
        self.training_counter.labels(
            model=model, dataset=dataset, status=status
        ).inc()
    
    def record_error(
        self,
        error_type: str,
        component: str,
    ) -> None:
        """Record an error."""
        self.error_counter.labels(type=error_type, component=component).inc()
    
    def record_gpu_memory(self) -> None:
        """Record GPU memory usage."""
        try:
            import torch
            if torch.cuda.is_available():
                memory = torch.cuda.memory_allocated()
                self.gpu_memory_used.set(memory)
        except ImportError:
            pass
    
    def set_model_info(
        self,
        model_name: str,
        version: str,
        parameters: int,
        **kwargs,
    ) -> None:
        """Set model information."""
        info = {
            "model_name": model_name,
            "version": version,
            "parameters": str(parameters),
            **{k: str(v) for k, v in kwargs.items()},
        }
        self.model_info.info(info)
    
    def timed(self, model: str, phase: str = "inference"):
        """Decorator for timing functions."""
        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args, **kwargs):
                start = time.time()
                try:
                    result = func(*args, **kwargs)
                    duration = time.time() - start
                    self.batch_processing_time.labels(
                        model=model, phase=phase
                    ).observe(duration)
                    return result
                except Exception as e:
                    self.record_error(type(e).__name__, func.__name__)
                    raise
            return wrapper
        return decorator


# Global metrics collector instance
_collector: MetricsCollector | None = None


def get_metrics_collector() -> MetricsCollector:
    """Get global metrics collector instance."""
    global _collector
    if _collector is None:
        _collector = MetricsCollector()
    return _collector
