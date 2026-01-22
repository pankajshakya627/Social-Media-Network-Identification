"""
Base model class for all graph neural network models.

Provides common interface and utility methods for training,
evaluation, and inference.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


class BaseModel(nn.Module, ABC):
    """Abstract base class for all models."""
    
    def __init__(self, name: str = "base"):
        """
        Initialize base model.
        
        Args:
            name: Model name for logging.
        """
        super().__init__()
        self.name = name
        self._is_fitted = False
    
    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Node features [num_nodes, num_features].
            edge_index: Edge indices [2, num_edges].
            **kwargs: Additional arguments.
            
        Returns:
            Model output (logits or dict of outputs for multi-task).
        """
        pass
    
    def predict(self, data: Data) -> torch.Tensor:
        """
        Make predictions on data.
        
        Args:
            data: PyTorch Geometric Data object.
            
        Returns:
            Predicted class labels.
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(data.x, data.edge_index)
            if isinstance(output, dict):
                output = output.get("node", output.get("logits"))
            return output.argmax(dim=1)
    
    def predict_proba(self, data: Data) -> torch.Tensor:
        """
        Get prediction probabilities.
        
        Args:
            data: PyTorch Geometric Data object.
            
        Returns:
            Class probabilities.
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(data.x, data.edge_index)
            if isinstance(output, dict):
                output = output.get("node", output.get("logits"))
            return torch.softmax(output, dim=1)
    
    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Get node embeddings (before final classification layer).
        
        Args:
            data: PyTorch Geometric Data object.
            
        Returns:
            Node embeddings.
        """
        self.eval()
        with torch.no_grad():
            return self._get_embeddings(data.x, data.edge_index)
    
    def _get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Internal method to get embeddings.
        
        Override in subclasses to return intermediate representations.
        """
        # Default: return output logits
        return self.forward(x, edge_index)
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def save(self, path: str | Path) -> None:
        """
        Save model state.
        
        Args:
            path: Path to save model.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            "model_state_dict": self.state_dict(),
            "model_name": self.name,
            "model_class": self.__class__.__name__,
        }, path)
        
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str | Path) -> "BaseModel":
        """
        Load model state.
        
        Args:
            path: Path to load model from.
            
        Returns:
            Self for method chaining.
        """
        checkpoint = torch.load(path, map_location="cpu")
        self.load_state_dict(checkpoint["model_state_dict"])
        self._is_fitted = True
        
        logger.info(f"Model loaded from {path}")
        
        return self
    
    def reset_parameters(self) -> None:
        """Reset all learnable parameters."""
        for module in self.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    
    def get_config(self) -> dict[str, Any]:
        """Get model configuration as dictionary."""
        return {
            "name": self.name,
            "class": self.__class__.__name__,
            "num_parameters": self.count_parameters(),
        }
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, params={self.count_parameters():,})"
