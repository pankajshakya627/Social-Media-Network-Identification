"""Integration tests for the training pipeline."""

import pytest
import torch
import tempfile
from pathlib import Path

from src.models.gcn import GCN
from src.models.hygat import HyGAT
from src.training.trainer import Trainer
from src.training.callbacks import EarlyStopping, ModelCheckpoint


class TestTrainingPipeline:
    """Integration tests for training."""
    
    def test_full_training_loop(self, sample_graph_data):
        """Test complete training loop."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        trainer = Trainer(
            model=model,
            epochs=5,
            learning_rate=0.01,
            patience=0,  # Disable early stopping
            use_mlflow=False,
        )
        
        history = trainer.train(data)
        
        assert "train_loss" in history
        assert "val_loss" in history
        assert len(history["train_loss"]) == 5
    
    def test_early_stopping(self, sample_graph_data):
        """Test early stopping callback."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        trainer = Trainer(
            model=model,
            epochs=100,
            patience=3,
            use_mlflow=False,
        )
        
        history = trainer.train(data)
        
        # Should stop before 100 epochs due to early stopping
        assert len(history["train_loss"]) < 100
    
    def test_model_checkpointing(self, sample_graph_data, tmp_path):
        """Test model checkpointing."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        checkpoint_path = tmp_path / "checkpoint.pt"
        
        trainer = Trainer(
            model=model,
            epochs=5,
            patience=0,
            use_mlflow=False,
            callbacks=[
                ModelCheckpoint(
                    filepath=checkpoint_path,
                    monitor="val_loss",
                    save_best_only=True,
                )
            ],
        )
        
        trainer.train(data)
        
        assert checkpoint_path.exists()
    
    def test_evaluation(self, sample_graph_data):
        """Test model evaluation."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        trainer = Trainer(
            model=model,
            epochs=5,
            use_mlflow=False,
        )
        
        trainer.train(data)
        results = trainer.evaluate(data, mask_type="test")
        
        assert "accuracy" in results
        assert "loss" in results
        assert 0 <= results["accuracy"] <= 1
    
    def test_hygat_training(self, sample_graph_data):
        """Test HyGAT model training."""
        data = sample_graph_data
        model = HyGAT(
            in_channels=data.x.shape[1],
            num_classes=3,
            feature_dim=16,
            gat_layers=1,
            transformer_layers=1,
        )
        
        trainer = Trainer(
            model=model,
            epochs=3,
            use_mlflow=False,
        )
        
        history = trainer.train(data)
        
        assert len(history["train_loss"]) == 3
    
    def test_save_and_resume_training(self, sample_graph_data, tmp_path):
        """Test saving and resuming training."""
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        trainer = Trainer(
            model=model,
            epochs=3,
            use_mlflow=False,
        )
        
        trainer.train(data)
        
        # Save state
        state_path = tmp_path / "trainer_state.pt"
        trainer.save(state_path)
        
        # Create new trainer and load
        new_model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        new_trainer = Trainer(
            model=new_model,
            epochs=5,
            use_mlflow=False,
        )
        new_trainer.load(state_path)
        
        assert new_trainer.current_epoch == 3


class TestEvaluationPipeline:
    """Integration tests for evaluation."""
    
    def test_metrics_computation(self, sample_graph_data):
        """Test metrics computation."""
        from src.evaluation.metrics import MetricsCalculator
        
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        # Train briefly
        trainer = Trainer(model=model, epochs=2, use_mlflow=False)
        trainer.train(data)
        
        # Get predictions
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            preds = logits.argmax(dim=1)
            probs = torch.softmax(logits, dim=1)
        
        # Compute metrics
        calc = MetricsCalculator()
        metrics = calc.compute_classification_metrics(
            data.y[data.test_mask],
            preds[data.test_mask],
            probs[data.test_mask],
        )
        
        assert "accuracy" in metrics
        assert "f1_macro" in metrics
        assert "mcc" in metrics
    
    def test_model_evaluator(self, sample_graph_data):
        """Test model evaluator."""
        from src.evaluation.evaluator import ModelEvaluator
        
        data = sample_graph_data
        model = GCN(
            in_channels=data.x.shape[1],
            out_channels=3,
        )
        
        # Train
        trainer = Trainer(model=model, epochs=2, use_mlflow=False)
        trainer.train(data)
        
        # Evaluate
        evaluator = ModelEvaluator()
        results = evaluator.evaluate(model, data, mask="test")
        
        assert "classification_accuracy" in results
