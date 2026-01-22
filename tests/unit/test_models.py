"""Unit tests for ML models."""

import pytest
import torch

from src.models.gcn import GCN
from src.models.gat import GAT
from src.models.graphsage import GraphSAGE
from src.models.hygat import HyGAT


class TestGCN:
    """Tests for GCN model."""
    
    def test_forward_pass(self, sample_graph_data):
        """Test GCN forward pass."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
            hidden_channels=[32, 16],
        )
        
        output = model(data.x, data.edge_index)
        
        assert output.shape == (data.num_nodes, 3)
        assert not torch.isnan(output).any()
    
    def test_get_embeddings(self, sample_graph_data):
        """Test GCN embedding extraction."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
            hidden_channels=[32, 16],
        )
        
        embeddings = model.get_embeddings(data)
        
        assert embeddings.shape[0] == data.num_nodes
        assert embeddings.shape[1] == 16  # Last hidden layer size
    
    def test_count_parameters(self, sample_graph_data):
        """Test parameter counting."""
        model = GCN(
            in_channels=sample_graph_data.x.shape[1],
            out_channels=3,
            hidden_channels=[32, 16],
        )
        
        params = model.count_parameters()
        
        assert params > 0
        assert isinstance(params, int)


class TestGAT:
    """Tests for GAT model."""
    
    def test_forward_pass(self, sample_graph_data):
        """Test GAT forward pass."""
        data = sample_graph_data
        model = GAT(
            in_channels=data.x.shape[1],
            out_channels=3,
            hidden_channels=[32],
            heads=[4],
        )
        
        output = model(data.x, data.edge_index)
        
        assert output.shape == (data.num_nodes, 3)
        assert not torch.isnan(output).any()
    
    def test_attention_weights(self, sample_graph_data):
        """Test attention weight extraction."""
        data = sample_graph_data
        model = GAT(
            in_channels=data.x.shape[1],
            out_channels=3,
            hidden_channels=[32],
            heads=[4],
        )
        
        output, attention = model(data.x, data.edge_index, return_attention=True)
        
        assert len(attention) > 0
        assert output.shape == (data.num_nodes, 3)


class TestGraphSAGE:
    """Tests for GraphSAGE model."""
    
    def test_forward_pass(self, sample_graph_data):
        """Test GraphSAGE forward pass."""
        data = sample_graph_data
        model = GraphSAGE(
            in_channels=data.x.shape[1],
            out_channels=3,
            hidden_channels=[32, 16],
        )
        
        output = model(data.x, data.edge_index)
        
        assert output.shape == (data.num_nodes, 3)
        assert not torch.isnan(output).any()
    
    @pytest.mark.parametrize("aggregator", ["mean", "max"])
    def test_aggregators(self, sample_graph_data, aggregator):
        """Test different aggregation methods."""
        data = sample_graph_data
        model = GraphSAGE(
            in_channels=data.x.shape[1],
            out_channels=3,
            aggregator=aggregator,
        )
        
        output = model(data.x, data.edge_index)
        
        assert output.shape == (data.num_nodes, 3)


class TestHyGAT:
    """Tests for HyGAT (novel model)."""
    
    def test_forward_pass(self, sample_graph_data):
        """Test HyGAT forward pass."""
        data = sample_graph_data
        model = HyGAT(
            in_channels=data.x.shape[1],
            num_classes=3,
            feature_dim=32,
            gat_layers=1,
            transformer_layers=1,
            num_communities=3,
        )
        
        output = model(data.x, data.edge_index)
        
        assert "node" in output
        assert output["node"].shape == (data.num_nodes, 3)
        assert not torch.isnan(output["node"]).any()
    
    def test_multi_task_outputs(self, sample_graph_data):
        """Test all task heads."""
        data = sample_graph_data
        model = HyGAT(
            in_channels=data.x.shape[1],
            num_classes=3,
            feature_dim=32,
            node_classification=True,
            community_detection=True,
            network_identification=True,
            num_network_types=2,
        )
        
        output = model(data.x, data.edge_index)
        
        assert "node" in output
        assert "community" in output
        assert "network" in output
        assert "embeddings" in output
        assert "community_assignments" in output
    
    def test_embeddings_extraction(self, sample_graph_data):
        """Test embedding extraction."""
        data = sample_graph_data
        model = HyGAT(
            in_channels=data.x.shape[1],
            num_classes=3,
            feature_dim=32,
        )
        
        output = model(data.x, data.edge_index, return_embeddings=True)
        
        assert "local_embeddings" in output
        assert "global_embeddings" in output
        assert output["embeddings"].shape[0] == data.num_nodes
    
    def test_compute_loss(self, sample_graph_data):
        """Test loss computation."""
        data = sample_graph_data
        model = HyGAT(
            in_channels=data.x.shape[1],
            num_classes=3,
            feature_dim=32,
        )
        
        output = model(data.x, data.edge_index)
        losses = model.compute_loss(output, data)
        
        assert "total_loss" in losses
        assert "node_loss" in losses
        assert losses["total_loss"].requires_grad


class TestModelSaveLoad:
    """Tests for model persistence."""
    
    def test_save_and_load(self, sample_graph_data, tmp_path):
        """Test model save and load."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        # Get original output
        original_output = model(data.x, data.edge_index)
        
        # Save model
        save_path = tmp_path / "model.pt"
        model.save(save_path)
        
        # Load into new model
        new_model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        new_model.load(save_path)
        
        # Compare outputs
        loaded_output = new_model(data.x, data.edge_index)
        
        assert torch.allclose(original_output, loaded_output)
