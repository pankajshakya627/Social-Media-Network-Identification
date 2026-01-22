"""
Configuration management for the ML pipeline.

This module provides centralized configuration loading and validation
using Pydantic for type safety and YAML for human-readable configs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class ProjectConfig(BaseModel):
    """Project-level configuration."""
    
    name: str = "social-media-network-identification"
    version: str = "0.1.0"
    seed: int = 42
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"


class DataConfig(BaseModel):
    """Data pipeline configuration."""
    
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    external_dir: str = "data/external"
    cache_dir: str = ".cache"
    datasets: list[str] = Field(default_factory=lambda: ["cora", "citeseer", "pubmed"])


class ProcessingConfig(BaseModel):
    """Data processing configuration."""
    
    normalize_features: bool = True
    add_self_loops: bool = True
    to_undirected: bool = True
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    
    @field_validator("train_ratio", "val_ratio", "test_ratio")
    @classmethod
    def validate_ratio(cls, v: float) -> float:
        if not 0 < v < 1:
            raise ValueError("Ratio must be between 0 and 1")
        return v


class Node2VecConfig(BaseModel):
    """Node2Vec embedding configuration."""
    
    enabled: bool = True
    dimensions: int = 128
    walk_length: int = 80
    num_walks: int = 10
    p: float = 1.0
    q: float = 1.0
    workers: int = 4


class DeepWalkConfig(BaseModel):
    """DeepWalk embedding configuration."""
    
    enabled: bool = True
    dimensions: int = 128
    walk_length: int = 80
    num_walks: int = 10
    workers: int = 4


class FeatureConfig(BaseModel):
    """Feature engineering configuration."""
    
    structural_enabled: bool = True
    structural_features: list[str] = Field(
        default_factory=lambda: [
            "degree", "clustering_coefficient", "betweenness_centrality",
            "pagerank", "eigenvector_centrality"
        ]
    )
    node2vec: Node2VecConfig = Field(default_factory=Node2VecConfig)
    deepwalk: DeepWalkConfig = Field(default_factory=DeepWalkConfig)


class GCNConfig(BaseModel):
    """GCN model configuration."""
    
    hidden_channels: list[int] = Field(default_factory=lambda: [64, 32])
    dropout: float = 0.5
    activation: str = "relu"
    use_batch_norm: bool = True


class GATConfig(BaseModel):
    """GAT model configuration."""
    
    hidden_channels: list[int] = Field(default_factory=lambda: [64, 32])
    heads: list[int] = Field(default_factory=lambda: [8, 1])
    dropout: float = 0.6
    attention_dropout: float = 0.6
    activation: str = "elu"


class GraphSAGEConfig(BaseModel):
    """GraphSAGE model configuration."""
    
    hidden_channels: list[int] = Field(default_factory=lambda: [64, 32])
    dropout: float = 0.5
    aggregator: Literal["mean", "max", "lstm"] = "mean"
    activation: str = "relu"


class HyGATConfig(BaseModel):
    """HyGAT (Hybrid Graph Attention Transformer) configuration."""
    
    # Feature extraction
    feature_dim: int = 256
    use_node2vec: bool = True
    use_deepwalk: bool = True
    use_structural: bool = True
    
    # Local attention (GAT)
    gat_layers: int = 2
    gat_heads: int = 8
    gat_hidden: int = 64
    gat_dropout: float = 0.5
    
    # Global attention (Transformer)
    transformer_layers: int = 2
    transformer_heads: int = 8
    transformer_dim: int = 256
    transformer_ff_dim: int = 512
    transformer_dropout: float = 0.1
    
    # Community aggregation
    num_communities: int = 10
    community_hidden: int = 128
    use_cross_attention: bool = True
    
    # Multi-task
    node_classification: bool = True
    community_detection: bool = True
    network_identification: bool = True
    
    # Loss weights
    node_weight: float = 1.0
    community_weight: float = 0.3
    network_weight: float = 0.3


class ModelsConfig(BaseModel):
    """Models configuration."""
    
    gcn: GCNConfig = Field(default_factory=GCNConfig)
    gat: GATConfig = Field(default_factory=GATConfig)
    graphsage: GraphSAGEConfig = Field(default_factory=GraphSAGEConfig)
    hygat: HyGATConfig = Field(default_factory=HyGATConfig)


class TrainingConfig(BaseModel):
    """Training configuration."""
    
    epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 0.01
    weight_decay: float = 0.0005
    patience: int = 20
    min_delta: float = 0.001
    optimizer: Literal["adam", "adamw", "sgd"] = "adam"
    mixed_precision: bool = True
    gradient_clip: float = 1.0
    accumulation_steps: int = 1


class SchedulerConfig(BaseModel):
    """Learning rate scheduler configuration."""
    
    type: Literal["step", "cosine", "plateau"] = "cosine"
    step_size: int = 50
    gamma: float = 0.5
    t_max: int = 200


class TuningConfig(BaseModel):
    """Hyperparameter tuning configuration."""
    
    enabled: bool = True
    n_trials: int = 100
    timeout: int = 3600
    pruner: str = "median"
    sampler: str = "tpe"


class EvaluationConfig(BaseModel):
    """Evaluation configuration."""
    
    classification_metrics: list[str] = Field(
        default_factory=lambda: ["accuracy", "f1_macro", "f1_micro", "auc_roc", "mcc"]
    )
    community_metrics: list[str] = Field(
        default_factory=lambda: ["nmi", "ari", "modularity"]
    )
    embedding_metrics: list[str] = Field(
        default_factory=lambda: ["silhouette", "clustering_purity"]
    )
    cv_enabled: bool = True
    cv_splits: int = 5
    cv_stratified: bool = True


class MLflowConfig(BaseModel):
    """MLflow configuration."""
    
    tracking_uri: str = "mlruns"
    experiment_name: str = "social-media-network-identification"
    log_models: bool = True
    log_artifacts: bool = True


class ServingConfig(BaseModel):
    """API serving configuration."""
    
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    timeout: int = 60


class MonitoringConfig(BaseModel):
    """Monitoring configuration."""
    
    prometheus_enabled: bool = True
    prometheus_port: int = 9090
    grafana_enabled: bool = True
    grafana_port: int = 3000
    drift_enabled: bool = True
    drift_threshold: float = 0.1


class LoggingConfig(BaseModel):
    """Logging configuration."""
    
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/app.log"


class Config(BaseSettings):
    """Main configuration class."""
    
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    
    model_config = {"extra": "allow"}


def load_config(config_path: str | Path | None = None) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file. If None, uses default config.
        
    Returns:
        Loaded Config object.
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "configs" / "config.yaml"
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        return Config()
    
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)
    
    # Flatten nested structure
    flat_config = _flatten_config(config_dict)
    
    return Config(**flat_config)


def _flatten_config(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested configuration dictionary."""
    result = {}
    
    for key, value in config_dict.items():
        if isinstance(value, dict):
            result[key] = value
        else:
            result[key] = value
    
    return result


# Global config instance
_config: Config | None = None


def get_config() -> Config:
    """Get global configuration instance."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: Config) -> None:
    """Set global configuration instance."""
    global _config
    _config = config
