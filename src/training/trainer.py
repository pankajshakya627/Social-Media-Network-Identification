"""
Unified training pipeline.

Provides a flexible training framework supporting various models,
optimizers, schedulers, and training techniques including mixed precision.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch_geometric.data import Data

from src.config import get_config
from src.models.base import BaseModel
from src.training.callbacks import Callback, EarlyStopping, ModelCheckpoint

logger = logging.getLogger(__name__)


class Trainer:
    """
    Unified trainer for graph neural network models.
    
    Supports:
    - Multiple optimizers (Adam, AdamW, SGD)
    - Learning rate schedulers
    - Mixed precision training
    - Gradient clipping and accumulation
    - Callbacks (early stopping, checkpointing)
    - MLflow experiment tracking
    """
    
    def __init__(
        self,
        model: BaseModel,
        optimizer: str = "adam",
        learning_rate: float = 0.01,
        weight_decay: float = 0.0005,
        scheduler: str | None = "cosine",
        scheduler_params: dict | None = None,
        epochs: int = 200,
        patience: int = 20,
        min_delta: float = 0.001,
        mixed_precision: bool = True,
        gradient_clip: float = 1.0,
        accumulation_steps: int = 1,
        device: str | None = None,
        callbacks: list[Callback] | None = None,
        use_mlflow: bool = True,
        experiment_name: str | None = None,
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train.
            optimizer: Optimizer type.
            learning_rate: Initial learning rate.
            weight_decay: L2 regularization.
            scheduler: LR scheduler type.
            scheduler_params: Scheduler parameters.
            epochs: Maximum training epochs.
            patience: Early stopping patience.
            min_delta: Minimum improvement for early stopping.
            mixed_precision: Use automatic mixed precision.
            gradient_clip: Gradient clipping norm.
            accumulation_steps: Gradient accumulation steps.
            device: Device to train on.
            callbacks: List of callbacks.
            use_mlflow: Whether to log to MLflow.
            experiment_name: MLflow experiment name.
        """
        self.model = model
        self.epochs = epochs
        self.mixed_precision = mixed_precision and torch.cuda.is_available()
        self.gradient_clip = gradient_clip
        self.accumulation_steps = accumulation_steps
        self.use_mlflow = use_mlflow
        
        # Device setup
        if device is None:
            cfg = get_config()
            if cfg.project.device == "auto":
                if torch.cuda.is_available():
                    self.device = torch.device("cuda")
                elif torch.backends.mps.is_available():
                    self.device = torch.device("mps")
                else:
                    self.device = torch.device("cpu")
            else:
                self.device = torch.device(cfg.project.device)
        else:
            self.device = torch.device(device)
        
        logger.info(f"Training on device: {self.device}")
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer(optimizer, learning_rate, weight_decay)
        
        # Setup scheduler
        self.scheduler = self._create_scheduler(scheduler, scheduler_params)
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.mixed_precision else None
        
        # Setup callbacks
        self.callbacks = callbacks or []
        
        # Add default callbacks
        if patience > 0:
            self.callbacks.append(EarlyStopping(patience=patience, min_delta=min_delta))
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.history: dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "learning_rate": [],
        }
        
        # MLflow setup
        self._mlflow_enabled = False  # Initialize before conditional setup
        if self.use_mlflow:
            self._setup_mlflow(experiment_name)
    
    def _create_optimizer(
        self,
        optimizer_type: str,
        lr: float,
        weight_decay: float,
    ) -> torch.optim.Optimizer:
        """Create optimizer."""
        params = self.model.parameters()
        
        if optimizer_type == "adam":
            return Adam(params, lr=lr, weight_decay=weight_decay)
        elif optimizer_type == "adamw":
            return AdamW(params, lr=lr, weight_decay=weight_decay)
        elif optimizer_type == "sgd":
            return SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    def _create_scheduler(
        self,
        scheduler_type: str | None,
        params: dict | None = None,
    ):
        """Create learning rate scheduler."""
        if scheduler_type is None:
            return None
        
        params = params or {}
        
        if scheduler_type == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=params.get("t_max", self.epochs),
            )
        elif scheduler_type == "step":
            return StepLR(
                self.optimizer,
                step_size=params.get("step_size", 50),
                gamma=params.get("gamma", 0.5),
            )
        elif scheduler_type == "plateau":
            return ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=params.get("factor", 0.5),
                patience=params.get("patience", 10),
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")
    
    def _setup_mlflow(self, experiment_name: str | None) -> None:
        """Setup MLflow tracking."""
        try:
            import mlflow
            
            cfg = get_config()
            mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
            
            exp_name = experiment_name or cfg.mlflow.experiment_name
            mlflow.set_experiment(exp_name)
            
            self._mlflow = mlflow
            self._mlflow_enabled = True
            logger.info(f"MLflow tracking enabled: {exp_name}")
        except ImportError:
            logger.warning("MLflow not installed, tracking disabled")
            self._mlflow_enabled = False
    
    def train(
        self,
        data: Data,
        val_data: Data | None = None,
    ) -> dict[str, list]:
        """
        Train the model.
        
        Args:
            data: Training data.
            val_data: Optional separate validation data.
            
        Returns:
            Training history.
        """
        # Move data to device
        data = data.to(self.device)
        if val_data is not None:
            val_data = val_data.to(self.device)
        
        # Start MLflow run
        if self._mlflow_enabled:
            self._mlflow.start_run()
            self._log_params()
        
        try:
            # Training loop
            for epoch in range(1, self.epochs + 1):
                self.current_epoch = epoch
                
                # Train step
                train_loss, train_acc = self._train_epoch(data)
                
                # Validation step
                if hasattr(data, "val_mask"):
                    val_loss, val_acc = self._validate(data)
                elif val_data is not None:
                    val_loss, val_acc = self._validate(val_data)
                else:
                    val_loss, val_acc = train_loss, train_acc
                
                # Update learning rate
                current_lr = self.optimizer.param_groups[0]["lr"]
                if self.scheduler is not None:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()
                
                # Record history
                self.history["train_loss"].append(train_loss)
                self.history["val_loss"].append(val_loss)
                self.history["train_acc"].append(train_acc)
                self.history["val_acc"].append(val_acc)
                self.history["learning_rate"].append(current_lr)
                
                # Log metrics
                if self._mlflow_enabled:
                    self._mlflow.log_metrics({
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "train_acc": train_acc,
                        "val_acc": val_acc,
                        "learning_rate": current_lr,
                    }, step=epoch)
                
                # Callbacks
                stop_training = False
                for callback in self.callbacks:
                    result = callback.on_epoch_end(
                        epoch, train_loss, val_loss, train_acc, val_acc, self
                    )
                    if result is False:
                        stop_training = True
                
                # Update best metrics
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                
                # Logging
                if epoch % 10 == 0 or epoch == 1:
                    logger.info(
                        f"Epoch {epoch:03d}: "
                        f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                        f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, "
                        f"lr={current_lr:.6f}"
                    )
                
                if stop_training:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
        
        finally:
            if self._mlflow_enabled:
                self._mlflow.log_metrics({
                    "best_val_loss": self.best_val_loss,
                    "best_val_acc": self.best_val_acc,
                    "epochs_trained": self.current_epoch,
                })
                self._mlflow.end_run()
        
        return self.history
    
    def _train_epoch(self, data: Data) -> tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        self.optimizer.zero_grad()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Forward pass
        with autocast(enabled=self.mixed_precision):
            out = self.model(data.x, data.edge_index)
            
            # Handle multi-task output
            if isinstance(out, dict):
                logits = out.get("node", out.get("logits"))
            else:
                logits = out
            
            # Compute loss
            mask = data.train_mask if hasattr(data, "train_mask") else torch.ones(
                data.num_nodes, dtype=torch.bool, device=self.device
            )
            
            loss = F.cross_entropy(logits[mask], data.y[mask])
        
        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            
            if self.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            
            if self.gradient_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            
            self.optimizer.step()
        
        total_loss = loss.item()
        
        # Compute accuracy
        pred = logits[mask].argmax(dim=1)
        correct = (pred == data.y[mask]).sum().item()
        total = mask.sum().item()
        accuracy = correct / total if total > 0 else 0.0
        
        return total_loss, accuracy
    
    def _validate(self, data: Data) -> tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            
            if isinstance(out, dict):
                logits = out.get("node", out.get("logits"))
            else:
                logits = out
            
            mask = data.val_mask if hasattr(data, "val_mask") else torch.ones(
                data.num_nodes, dtype=torch.bool, device=self.device
            )
            
            loss = F.cross_entropy(logits[mask], data.y[mask])
            
            pred = logits[mask].argmax(dim=1)
            correct = (pred == data.y[mask]).sum().item()
            total = mask.sum().item()
            accuracy = correct / total if total > 0 else 0.0
        
        return loss.item(), accuracy
    
    def _log_params(self) -> None:
        """Log training parameters to MLflow."""
        if not self._mlflow_enabled:
            return
        
        params = {
            "model_name": self.model.name,
            "model_params": self.model.count_parameters(),
            "epochs": self.epochs,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "device": str(self.device),
            "mixed_precision": self.mixed_precision,
        }
        self._mlflow.log_params(params)
    
    def evaluate(self, data: Data, mask_type: str = "test") -> dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            data: Data object.
            mask_type: Which mask to use ('train', 'val', 'test').
            
        Returns:
            Dictionary of metrics.
        """
        self.model.eval()
        data = data.to(self.device)
        
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            
            if isinstance(out, dict):
                logits = out.get("node", out.get("logits"))
            else:
                logits = out
            
            mask = getattr(data, f"{mask_type}_mask", torch.ones(
                data.num_nodes, dtype=torch.bool
            ))
            
            pred = logits[mask].argmax(dim=1)
            
            # Metrics
            correct = (pred == data.y[mask]).sum().item()
            total = mask.sum().item()
            accuracy = correct / total if total > 0 else 0.0
            
            loss = F.cross_entropy(logits[mask], data.y[mask]).item()
        
        return {
            "loss": loss,
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        }
    
    def save(self, path: str | Path) -> None:
        """Save trainer state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "epoch": self.current_epoch,
            "best_val_loss": self.best_val_loss,
            "best_val_acc": self.best_val_acc,
            "history": self.history,
        }, path)
        
        logger.info(f"Trainer state saved to {path}")
    
    def load(self, path: str | Path) -> None:
        """Load trainer state."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.current_epoch = checkpoint.get("epoch", 0)
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        self.best_val_acc = checkpoint.get("best_val_acc", 0.0)
        self.history = checkpoint.get("history", self.history)
        
        logger.info(f"Trainer state loaded from {path}")
