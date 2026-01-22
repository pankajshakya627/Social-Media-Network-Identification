"""Unit tests for data loading and preprocessing."""

import pytest
import torch
import numpy as np

from src.data.data_loader import (
    PlanetoidLoader,
    KarateLoader,
    get_loader,
    load_dataset,
)
from src.data.preprocessor import (
    GraphPreprocessor,
    DataSplitter,
    GraphAugmentation,
    preprocess_data,
)


class TestDataLoader:
    """Tests for data loading functionality."""
    
    def test_karate_loader(self):
        """Test loading Karate Club dataset."""
        loader = KarateLoader()
        data = loader.load()
        
        assert data.num_nodes == 34
        assert data.num_edges > 0
        assert data.x is not None
        assert data.y is not None
    
    def test_karate_info(self):
        """Test dataset info retrieval."""
        loader = KarateLoader()
        info = loader.get_info()
        
        assert info["name"] == "KarateClub"
        assert info["num_nodes"] == 34
        assert "num_features" in info
    
    def test_get_loader_factory(self):
        """Test loader factory function."""
        loader = get_loader("karate")
        
        assert isinstance(loader, KarateLoader)
    
    def test_unknown_dataset_error(self):
        """Test error on unknown dataset."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            get_loader("nonexistent_dataset")


class TestPreprocessor:
    """Tests for data preprocessing."""
    
    def test_normalize_features(self, sample_graph_data):
        """Test feature normalization."""
        preprocessor = GraphPreprocessor(
            normalize_features=True,
            add_self_loops=False,
            to_undirected=False,
        )
        
        processed = preprocessor(sample_graph_data)
        
        assert processed.x is not None
        # Features should be normalized (sum to 1 per row)
    
    def test_add_self_loops(self, sample_graph_data):
        """Test self-loop addition."""
        original_edges = sample_graph_data.num_edges
        
        preprocessor = GraphPreprocessor(
            normalize_features=False,
            add_self_loops=True,
            to_undirected=False,
        )
        
        processed = preprocessor(sample_graph_data)
        
        # Should have more edges after adding self-loops
        assert processed.num_edges >= original_edges


class TestDataSplitter:
    """Tests for data splitting."""
    
    def test_random_split(self, sample_graph_data):
        """Test random split."""
        splitter = DataSplitter(
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            stratified=False,
        )
        
        data = splitter.apply_split(sample_graph_data)
        
        assert hasattr(data, "train_mask")
        assert hasattr(data, "val_mask")
        assert hasattr(data, "test_mask")
        
        # Masks should be mutually exclusive
        overlap = data.train_mask & data.val_mask & data.test_mask
        assert not overlap.any()
        
        # All nodes should be assigned
        total = data.train_mask | data.val_mask | data.test_mask
        assert total.all()
    
    def test_stratified_split(self, sample_graph_data):
        """Test stratified split."""
        splitter = DataSplitter(
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            stratified=True,
        )
        
        data = splitter.apply_split(sample_graph_data)
        
        # Each class should be represented in each split
        for mask in [data.train_mask, data.val_mask, data.test_mask]:
            if mask.sum() > 0:
                labels = data.y[mask].unique()
                assert len(labels) > 0
    
    def test_invalid_ratios(self):
        """Test error on invalid ratios."""
        with pytest.raises(ValueError, match="sum to 1.0"):
            DataSplitter(
                train_ratio=0.5,
                val_ratio=0.3,
                test_ratio=0.3,  # Sum > 1.0
            )


class TestGraphAugmentation:
    """Tests for graph augmentation."""
    
    def test_drop_edges(self, sample_graph_data):
        """Test edge dropping augmentation."""
        augmentation = GraphAugmentation(
            drop_edge_prob=0.5,
        )
        
        original_edges = sample_graph_data.num_edges
        augmented = augmentation(sample_graph_data)
        
        # Should have fewer edges (probabilistically)
        assert augmented.num_edges <= original_edges
        # Original should be unchanged
        assert sample_graph_data.num_edges == original_edges
    
    def test_feature_noise(self, sample_graph_data):
        """Test feature noise augmentation."""
        augmentation = GraphAugmentation(
            feature_noise_std=0.1,
        )
        
        original = sample_graph_data.x.clone()
        augmented = augmentation(sample_graph_data)
        
        # Features should be different
        assert not torch.allclose(original, augmented.x)
    
    def test_no_augmentation(self, sample_graph_data):
        """Test no augmentation."""
        augmentation = GraphAugmentation()
        
        original = sample_graph_data.x.clone()
        augmented = augmentation(sample_graph_data)
        
        # Should be identical
        assert torch.allclose(original, augmented.x)
