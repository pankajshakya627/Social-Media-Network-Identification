# MLflow Complete Guide - Local Setup & Usage

> A comprehensive guide for setting up and using MLflow with the Social Media Network Identification project.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [MLflow Architecture](#mlflow-architecture)
3. [Local Setup](#local-setup)
4. [Experiment Tracking](#experiment-tracking)
5. [Model Registry](#model-registry)
6. [Advanced Features](#advanced-features)
7. [Production Deployment](#production-deployment)
8. [Troubleshooting](#troubleshooting)

---

## Quick Start

### 1. Train a Model (Creates MLflow Runs Automatically)

```bash
cd /Volumes/CrucialX9_MAC/Local_MCPs/social-media
source venv/bin/activate
python -m src.cli train --dataset cora --model gat --epochs 100
```

### 2. Launch MLflow UI

```bash
mlflow ui --port 5001
```

### 3. Open in Browser

Navigate to: **http://localhost:5001**

---

## MLflow Architecture

MLflow has **4 main components**:

| Component    | Description                         | Use Case               |
| ------------ | ----------------------------------- | ---------------------- |
| **Tracking** | Log parameters, metrics, artifacts  | Monitor training runs  |
| **Projects** | Package ML code reproducibly        | Share code with team   |
| **Models**   | Package models for deployment       | Serve predictions      |
| **Registry** | Central model store with versioning | Manage model lifecycle |

```
┌─────────────────────────────────────────────────────────────┐
│                      MLflow UI (Port 5001)                  │
├─────────────────────────────────────────────────────────────┤
│  Experiments  │  Runs  │  Models  │  Artifacts  │  Registry │
└───────────────┴────────┴──────────┴─────────────┴───────────┘
                              │
                    ┌─────────┴─────────┐
                    │    mlruns/        │  ← Local storage
                    │    (or SQLite DB) │
                    └───────────────────┘
```

---

## Local Setup

### Option 1: File-Based Storage (Default)

This is what the project uses by default. Runs are stored in the `mlruns/` directory.

```bash
# No additional setup needed!
# Just train a model and MLflow will create mlruns/ automatically
python -m src.cli train --dataset cora --model gat --epochs 50
```

**Pros:** Simple, no database setup
**Cons:** Not scalable, will be deprecated in 2026

### Option 2: SQLite Database (Recommended)

More robust and supports all MLflow features.

```bash
# Create a database-backed MLflow server
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --host 0.0.0.0 \
  --port 5000
```

Then update the project config (`configs/config.yaml`):

```yaml
mlflow:
  tracking_uri: "http://localhost:5000"
  experiment_name: "social-media-network-identification"
```

### Option 3: PostgreSQL (Production)

For team environments with multiple users:

```bash
# Using Docker
docker run -d \
  --name mlflow-postgres \
  -e POSTGRES_USER=mlflow \
  -e POSTGRES_PASSWORD=mlflow123 \
  -e POSTGRES_DB=mlflow \
  -p 5432:5432 \
  postgres:15

# Start MLflow with PostgreSQL
mlflow server \
  --backend-store-uri postgresql://mlflow:mlflow123@localhost:5432/mlflow \
  --default-artifact-root s3://your-bucket/mlflow \
  --host 0.0.0.0 \
  --port 5000
```

---

## Experiment Tracking

### What Gets Tracked Automatically

When you run `python -m src.cli train`, the following is logged:

| Category          | What's Logged                                                            |
| ----------------- | ------------------------------------------------------------------------ |
| **Parameters**    | model_name, model_params, epochs, learning_rate, device, mixed_precision |
| **Metrics**       | train_loss, val_loss, train_acc, val_acc, learning_rate (per epoch)      |
| **Final Metrics** | best_val_loss, best_val_acc, epochs_trained                              |

### Manual Logging (For Custom Scripts)

```python
import mlflow

# Start a run
with mlflow.start_run(run_name="my_experiment"):
    # Log parameters
    mlflow.log_param("model", "GAT")
    mlflow.log_param("hidden_dim", 64)
    mlflow.log_param("learning_rate", 0.01)

    # Log metrics (can log same metric multiple times with step)
    for epoch in range(100):
        train_loss = train_one_epoch()
        mlflow.log_metric("train_loss", train_loss, step=epoch)
        mlflow.log_metric("val_acc", val_acc, step=epoch)

    # Log artifacts (files)
    mlflow.log_artifact("model.pt")
    mlflow.log_artifact("training_curve.png")

    # Log a directory
    mlflow.log_artifacts("./outputs/")
```

### Organizing Experiments

```python
import mlflow

# Create/Set experiment
mlflow.set_experiment("GNN-Comparison")

# Run will be logged under this experiment
with mlflow.start_run(run_name="GAT-v2"):
    ...

# Create another experiment
mlflow.set_experiment("Hyperparameter-Tuning")
with mlflow.start_run(run_name="optuna-trial-1"):
    ...
```

### Comparing Runs in UI

1. Open MLflow UI → Select experiment
2. Check multiple runs using checkboxes
3. Click **"Compare"** button
4. View side-by-side metrics, parameters, and charts

---

## Model Registry

### Registering a Model

```python
import mlflow

# Method 1: During training
with mlflow.start_run():
    # ... training code ...

    # Register model directly
    mlflow.pytorch.log_model(
        model,
        "model",
        registered_model_name="GAT-Cora"
    )

# Method 2: Register an existing run's model
result = mlflow.register_model(
    model_uri="runs:/abc123def456/model",
    name="GAT-Cora"
)
```

### Model Lifecycle Stages

Models can be in one of these stages:

| Stage          | Description          |
| -------------- | -------------------- |
| **None**       | Newly registered     |
| **Staging**    | Ready for validation |
| **Production** | Deployed and serving |
| **Archived**   | Deprecated/replaced  |

```python
from mlflow import MlflowClient

client = MlflowClient()

# Transition model to staging
client.transition_model_version_stage(
    name="GAT-Cora",
    version=1,
    stage="Staging"
)

# Promote to production
client.transition_model_version_stage(
    name="GAT-Cora",
    version=1,
    stage="Production"
)
```

### Loading Models from Registry

```python
import mlflow.pytorch

# Load latest production model
model = mlflow.pytorch.load_model("models:/GAT-Cora/Production")

# Load specific version
model = mlflow.pytorch.load_model("models:/GAT-Cora/1")

# Load from run
model = mlflow.pytorch.load_model("runs:/abc123def456/model")
```

---

## Advanced Features

### 1. Autologging

Automatically log metrics without explicit calls:

```python
import mlflow

# Enable autolog for PyTorch
mlflow.pytorch.autolog()

# Now any PyTorch training will be logged automatically
trainer.fit(model, dataloader)
```

### 2. Nested Runs (For Hyperparameter Tuning)

```python
import mlflow
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    hidden = trial.suggest_int("hidden", 32, 256)

    with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
        mlflow.log_params({"lr": lr, "hidden": hidden})

        # Train and evaluate
        accuracy = train_and_evaluate(lr, hidden)
        mlflow.log_metric("accuracy", accuracy)

        return accuracy

# Parent run for the study
with mlflow.start_run(run_name="optuna-study"):
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)

    # Log best params
    mlflow.log_params(study.best_params)
    mlflow.log_metric("best_accuracy", study.best_value)
```

### 3. Custom Tags

```python
import mlflow

with mlflow.start_run():
    # Add searchable tags
    mlflow.set_tag("team", "ml-research")
    mlflow.set_tag("dataset_version", "v2.1")
    mlflow.set_tag("priority", "high")

    # System tags (auto-added)
    # mlflow.source.name, mlflow.user, mlflow.source.git.commit
```

### 4. Searching Runs Programmatically

```python
import mlflow

# Search for runs with specific criteria
runs = mlflow.search_runs(
    experiment_names=["social-media-network-identification"],
    filter_string="metrics.val_acc > 0.85 AND params.model_name = 'GAT'",
    order_by=["metrics.val_acc DESC"],
    max_results=10
)

print(runs[["params.model_name", "metrics.val_acc", "metrics.val_loss"]])
```

### 5. Logging Figures

```python
import matplotlib.pyplot as plt
import mlflow

with mlflow.start_run():
    # Create figure
    fig, ax = plt.subplots()
    ax.plot(history['train_loss'], label='Train')
    ax.plot(history['val_loss'], label='Val')
    ax.legend()

    # Log figure
    mlflow.log_figure(fig, "training_curves.png")
```

---

## Production Deployment

### Serving Models Locally

```bash
# Serve a registered model
mlflow models serve -m "models:/GAT-Cora/Production" -p 5002

# Test the endpoint
curl -X POST http://localhost:5002/invocations \
  -H "Content-Type: application/json" \
  -d '{"inputs": [[0.1, 0.2, ...]]}'
```

### Docker Deployment

```bash
# Build a Docker image for the model
mlflow models build-docker -m "models:/GAT-Cora/1" -n gat-cora-model

# Run the container
docker run -p 5002:8080 gat-cora-model
```

### Using with Our FastAPI Server

The project includes a FastAPI server that can load MLflow models:

```bash
# Start API server with a model
python -m src.cli serve --model models/gat_cora_best.pt --port 8000
```

---

## Troubleshooting

### Common Issues

| Issue                      | Solution                                      |
| -------------------------- | --------------------------------------------- |
| **"No experiments found"** | Train a model first or check `mlruns/` exists |
| **"Port already in use"**  | Use `--port 5002` or kill existing process    |
| **"Permission denied"**    | Check write permissions to `mlruns/`          |
| **Runs not appearing**     | Refresh browser or restart MLflow UI          |

### Checking MLflow Data Locations

```bash
# See what's stored
ls -la mlruns/

# Structure:
# mlruns/
# ├── 0/                    # Default experiment
# ├── 123456789/            # Experiment ID
# │   ├── abc123.../        # Run ID
# │   │   ├── metrics/      # Metric files
# │   │   ├── params/       # Parameter files
# │   │   ├── tags/         # Tag files
# │   │   └── artifacts/    # Saved artifacts
# │   └── meta.yaml         # Experiment metadata
# └── .trash/               # Deleted runs
```

### Reset MLflow Completely

```bash
# Delete all tracking data (CAREFUL!)
rm -rf mlruns/

# Train again to recreate
python -m src.cli train --dataset cora --model gat --epochs 50
```

### View Tracking URI Configuration

```python
import mlflow
print(mlflow.get_tracking_uri())
# Output: file:///path/to/mlruns or http://localhost:5000
```

---

## Project-Specific Commands

```bash
# Train with MLflow tracking (enabled by default)
python -m src.cli train --dataset cora --model gat --epochs 100

# Train WITHOUT MLflow (for quick benchmarks)
python -m src.cli benchmark --datasets cora --models gcn,gat

# View experiments
mlflow ui --port 5001

# List experiments programmatically
python -c "import mlflow; print(mlflow.search_experiments())"
```

---

## Best Practices

1. **Name your runs descriptively**: Use `run_name="gat-lr0.01-hidden64"`
2. **Organize with experiments**: Group related runs under the same experiment
3. **Tag strategically**: Add tags for filtering (team, priority, dataset)
4. **Log artifacts**: Save models, plots, configs as artifacts
5. **Use model registry**: For production models, use the registry for versioning
6. **Backup mlruns**: In production, use database backend or S3 storage

---

_Last updated: 2026-01-22_
