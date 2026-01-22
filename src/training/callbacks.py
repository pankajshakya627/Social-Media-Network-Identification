"""
Training callbacks for monitoring and control.

Provides callbacks for early stopping, model checkpointing,
and custom training hooks.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from src.training.trainer import Trainer

logger = logging.getLogger(__name__)


class Callback(ABC):
    """Abstract base class for training callbacks."""
    
    def on_train_begin(self, trainer: "Trainer") -> None:
        """Called at the beginning of training."""
        pass
    
    def on_train_end(self, trainer: "Trainer") -> None:
        """Called at the end of training."""
        pass
    
    def on_epoch_begin(self, epoch: int, trainer: "Trainer") -> None:
        """Called at the beginning of each epoch."""
        pass
    
    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        trainer: "Trainer",
    ) -> bool | None:
        """
        Called at the end of each epoch.
        
        Returns:
            False to stop training, None/True to continue.
        """
        pass


class EarlyStopping(Callback):
    """
    Early stopping callback.
    
    Stops training when a monitored metric stops improving.
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        monitor: str = "val_loss",
        mode: str = "min",
        restore_best: bool = True,
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait for improvement.
            min_delta: Minimum change to qualify as improvement.
            monitor: Metric to monitor ('val_loss', 'val_acc').
            mode: 'min' or 'max' depending on metric.
            restore_best: Whether to restore best model weights.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.restore_best = restore_best
        
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.best_epoch = 0
        self.counter = 0
        self.best_state = None
    
    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        trainer: "Trainer",
    ) -> bool | None:
        """Check for improvement and potentially stop training."""
        # Get current value
        if self.monitor == "val_loss":
            current = val_loss
        elif self.monitor == "val_acc":
            current = val_acc
        elif self.monitor == "train_loss":
            current = train_loss
        elif self.monitor == "train_acc":
            current = train_acc
        else:
            raise ValueError(f"Unknown monitor: {self.monitor}")
        
        # Check for improvement
        if self.mode == "min":
            improved = current < self.best_value - self.min_delta
        else:
            improved = current > self.best_value + self.min_delta
        
        if improved:
            self.best_value = current
            self.best_epoch = epoch
            self.counter = 0
            
            if self.restore_best:
                self.best_state = {
                    k: v.cpu().clone() for k, v in trainer.model.state_dict().items()
                }
        else:
            self.counter += 1
            
            if self.counter >= self.patience:
                logger.info(
                    f"Early stopping triggered. Best {self.monitor}: {self.best_value:.4f} "
                    f"at epoch {self.best_epoch}"
                )
                
                if self.restore_best and self.best_state is not None:
                    trainer.model.load_state_dict(self.best_state)
                    logger.info(f"Restored best model from epoch {self.best_epoch}")
                
                return False
        
        return None


class ModelCheckpoint(Callback):
    """
    Model checkpointing callback.
    
    Saves model when monitored metric improves.
    """
    
    def __init__(
        self,
        filepath: str | Path,
        monitor: str = "val_loss",
        mode: str = "min",
        save_best_only: bool = True,
        save_freq: int | None = None,
    ):
        """
        Initialize model checkpoint.
        
        Args:
            filepath: Path to save model (can include {epoch} placeholder).
            monitor: Metric to monitor.
            mode: 'min' or 'max'.
            save_best_only: Only save when metric improves.
            save_freq: Save every N epochs (if not save_best_only).
        """
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        
        self.best_value = float("inf") if mode == "min" else float("-inf")
        
        # Create directory
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
    
    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        trainer: "Trainer",
    ) -> bool | None:
        """Save model if conditions are met."""
        # Get current value
        metrics = {
            "val_loss": val_loss,
            "val_acc": val_acc,
            "train_loss": train_loss,
            "train_acc": train_acc,
        }
        current = metrics[self.monitor]
        
        # Determine whether to save
        should_save = False
        
        if self.save_best_only:
            if self.mode == "min":
                improved = current < self.best_value
            else:
                improved = current > self.best_value
            
            if improved:
                self.best_value = current
                should_save = True
        elif self.save_freq and epoch % self.save_freq == 0:
            should_save = True
        
        if should_save:
            # Format filepath
            filepath = str(self.filepath).format(epoch=epoch)
            
            torch.save({
                "epoch": epoch,
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "best_value": self.best_value,
                "monitor": self.monitor,
            }, filepath)
            
            logger.info(f"Model saved to {filepath} ({self.monitor}={current:.4f})")
        
        return None


class LearningRateLogger(Callback):
    """Log learning rate at each epoch."""
    
    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        trainer: "Trainer",
    ) -> bool | None:
        """Log current learning rate."""
        lr = trainer.optimizer.param_groups[0]["lr"]
        logger.debug(f"Epoch {epoch}: learning_rate = {lr:.6f}")
        return None


class ProgressCallback(Callback):
    """Display training progress."""
    
    def __init__(self, log_freq: int = 10):
        """
        Initialize progress callback.
        
        Args:
            log_freq: How often to log (in epochs).
        """
        self.log_freq = log_freq
    
    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        trainer: "Trainer",
    ) -> bool | None:
        """Log training progress."""
        if epoch % self.log_freq == 0:
            logger.info(
                f"Epoch {epoch:4d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}"
            )
        return None
