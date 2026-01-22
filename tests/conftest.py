"""Test configuration and fixtures."""

import pytest
import torch
import numpy as np
from torch_geometric.data import Data


@pytest.fixture
def sample_graph_data():
    """Create a simple graph for testing."""
    # Create a small graph with 10 nodes and 20 edges
    num_nodes = 10
    num_features = 16
    num_classes = 3
    
    # Node features
    x = torch.randn(num_nodes, num_features)
    
    # Edge index (random edges)
    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 0, 9],
        [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 9, 0],
    ], dtype=torch.long)
    
    # Labels (3 classes)
    y = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 0], dtype=torch.long)
    
    # Masks
    train_mask = torch.tensor([True, True, True, True, True, False, False, False, False, False])
    val_mask = torch.tensor([False, False, False, False, False, True, True, False, False, False])
    test_mask = torch.tensor([False, False, False, False, False, False, False, True, True, True])
    
    data = Data(
        x=x, 
        edge_index=edge_index, 
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    
    return data


@pytest.fixture
def larger_graph_data():
    """Create a larger graph for integration tests."""
    num_nodes = 100
    num_features = 32
    num_edges = 500
    num_classes = 5
    
    x = torch.randn(num_nodes, num_features)
    
    # Random edges
    source = torch.randint(0, num_nodes, (num_edges,))
    target = torch.randint(0, num_nodes, (num_edges,))
    edge_index = torch.stack([source, target])
    
    y = torch.randint(0, num_classes, (num_nodes,))
    
    # 60/20/20 split
    perm = torch.randperm(num_nodes)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    
    train_mask[perm[:60]] = True
    val_mask[perm[60:80]] = True
    test_mask[perm[80:]] = True
    
    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )


@pytest.fixture
def device():
    """Get available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture
def seed():
    """Set random seeds for reproducibility."""
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    return seed
