# Social Media Network Identification - Complete Project Guide

> End-to-end guide for running the ML pipeline locally.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Project Structure](#project-structure)
4. [Running the Pipeline](#running-the-pipeline)
5. [Training Models](#training-models)
6. [Benchmarking](#benchmarking)
7. [Experiment Tracking with MLflow](#experiment-tracking-with-mlflow)
8. [API Server](#api-server)
9. [Docker Deployment](#docker-deployment)
10. [Testing](#testing)
11. [Common Commands Reference](#common-commands-reference)

---

## Prerequisites

| Requirement       | Version | Check Command       |
| ----------------- | ------- | ------------------- |
| Python            | 3.10+   | `python3 --version` |
| pip               | Latest  | `pip --version`     |
| Git               | Any     | `git --version`     |
| Docker (optional) | 20+     | `docker --version`  |

---

## Installation

### Step 1: Navigate to Project

```bash
cd /Volumes/CrucialX9_MAC/Local_MCPs/social-media
```

### Step 2: Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# OR
.\venv\Scripts\activate   # On Windows
```

### Step 3: Install Dependencies

```bash
# Option A: Using pip (if you have issues, install torch first)
pip install --upgrade pip setuptools wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install -e ".[dev]"

# Option B: Using uv (faster)
uv pip install -e ".[dev]"
```

### Step 4: Verify Installation

```bash
python -m src.cli info
```

Expected output:

```
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Property        ┃ Value                 ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━┩
│ PyTorch Version │ 2.x.x                 │
│ CUDA Available  │ True/False            │
│ MPS Available   │ True (on Mac M1/M2)   │
│ Project Name    │ social-media-network..│
│ Version         │ 0.1.0                 │
└─────────────────┴───────────────────────┘
```

---

## Project Structure

```
social-media/
├── configs/
│   └── config.yaml          # Main configuration
├── data/
│   └── raw/                  # Downloaded datasets (auto-created)
├── docker/
│   ├── Dockerfile            # Container build
│   └── docker-compose.yml    # Service orchestration
├── docs/
│   └── MLFLOW_GUIDE.md       # MLflow documentation
├── mlruns/                   # MLflow tracking data (auto-created)
├── models/                   # Saved model checkpoints
├── src/
│   ├── cli.py               # Command line interface
│   ├── config.py            # Configuration loader
│   ├── data/                # Data loading & preprocessing
│   ├── features/            # Feature engineering
│   ├── models/              # GCN, GAT, GraphSAGE, HyGAT
│   ├── training/            # Training pipeline
│   ├── evaluation/          # Metrics & evaluation
│   ├── serving/             # FastAPI server
│   └── monitoring/          # Drift detection
├── tests/                   # Unit & integration tests
├── Makefile                 # Convenience commands
└── pyproject.toml           # Project dependencies
```

---

## Running the Pipeline

### The Complete Workflow

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   1. Load   │───▶│  2. Train   │───▶│ 3. Evaluate │───▶│  4. Serve   │
│    Data     │    │    Model    │    │    Model    │    │     API     │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
       │                  │                  │                  │
       ▼                  ▼                  ▼                  ▼
   Planetoid          MLflow            Benchmark           FastAPI
    (Cora)           Tracking            Results            Server
```

---

## Training Models

### Available Models

| Model       | Description                      | Parameters ~Cora |
| ----------- | -------------------------------- | ---------------- |
| `gcn`       | Graph Convolutional Network      | ~23K             |
| `gat`       | Graph Attention Network          | ~750K            |
| `graphsage` | Inductive Node Embedding         | ~50K             |
| `hygat`     | Hybrid GAT + Transformer (Novel) | ~2.4M            |

### Available Datasets

| Dataset    | Nodes  | Edges  | Classes | Features |
| ---------- | ------ | ------ | ------- | -------- |
| `cora`     | 2,708  | 10,556 | 7       | 1,433    |
| `citeseer` | 3,327  | 9,104  | 6       | 3,703    |
| `pubmed`   | 19,717 | 88,648 | 3       | 500      |
| `karate`   | 34     | 156    | 4       | 34       |

### Basic Training

```bash
# Train GAT on Cora (recommended starting point)
python -m src.cli train --dataset cora --model gat --epochs 100
```

### Training with Custom Parameters

```bash
# Full options
python -m src.cli train \
  --dataset cora \
  --model gat \
  --epochs 200 \
  --lr 0.01 \
  --hidden 64 \
  --output models/my_gat_model.pt
```

### Training All Models

```bash
# Train each model sequentially
python -m src.cli train --dataset cora --model gcn --epochs 100
python -m src.cli train --dataset cora --model gat --epochs 100
python -m src.cli train --dataset cora --model graphsage --epochs 100
```

### What Happens During Training

1. **Data Loading**: Downloads dataset (first run) → `data/raw/`
2. **Preprocessing**: Normalizes features, adds self-loops
3. **Splitting**: 60% train, 20% val, 20% test (stratified)
4. **Training**: Epochs with early stopping (patience=20)
5. **Tracking**: Logs to MLflow → `mlruns/`
6. **Saving**: Best model saved → `models/`

---

## Benchmarking

Run comparative benchmarks across models:

```bash
# Benchmark 3 models on Cora
python -m src.cli benchmark --datasets cora --models gcn,gat,graphsage
```

### Sample Output

```
                             Benchmark Results
┏━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃ Dataset ┃ Model     ┃ Accuracy ┃ F1-Macro ┃ Precision ┃ Recall ┃ MCC    ┃
┡━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
│ cora    │ gcn       │ 0.8376   │ 0.8246   │ 0.8333    │ 0.8195 │ 0.8022 │
│ cora    │ gat       │ 0.8668   │ 0.8663   │ 0.8834    │ 0.8525 │ 0.8372 │
│ cora    │ graphsage │ 0.8558   │ 0.8525   │ 0.8674    │ 0.8414 │ 0.8239 │
└─────────┴───────────┴──────────┴──────────┴───────────┴────────┴────────┘
```

### Multi-Dataset Benchmark

```bash
python -m src.cli benchmark --datasets cora,citeseer --models gcn,gat
```

---

## Experiment Tracking with MLflow

### Start MLflow UI

```bash
# Terminal 1: Start MLflow UI
mlflow ui --port 5001
```

Open browser: **http://localhost:5001**

### What's Tracked

| Category       | Metrics                                                 |
| -------------- | ------------------------------------------------------- |
| **Per Epoch**  | train_loss, val_loss, train_acc, val_acc, learning_rate |
| **Final**      | best_val_loss, best_val_acc, epochs_trained             |
| **Parameters** | model_name, epochs, learning_rate, device               |

### Train Multiple Runs to Compare

```bash
# Terminal 2: Run experiments
python -m src.cli train --dataset cora --model gat --epochs 100 --lr 0.01
python -m src.cli train --dataset cora --model gat --epochs 100 --lr 0.005
python -m src.cli train --dataset cora --model gat --epochs 100 --lr 0.001
```

Then compare runs in MLflow UI:

1. Select experiment "social-media-network-identification"
2. Check multiple runs
3. Click "Compare"
4. View training curves side-by-side

---

## API Server

### Start the Server

```bash
# Start API on port 8000 (no model loaded initially)
python -m src.cli serve --port 8000

# With a specific model loaded (IMPORTANT: specify --type!)
python -m src.cli serve --model models/gat_cora_best.pt --type gat --port 8000

# Other model types
python -m src.cli serve --model models/gcn_cora_best.pt --type gcn --port 8000
python -m src.cli serve --model models/graphsage_cora_best.pt --type graphsage --port 8000
```

### Load Model Dynamically (After Server Starts)

If you started the server without a model, load one via API:

```bash
# Load a GAT model
curl -X POST "http://localhost:8000/model/load?model_path=models/gat_cora_best.pt&model_type=gat"

# Response: {"status":"loaded","model":"gat"}
```

### API Endpoints

| Endpoint      | Method | Description                    |
| ------------- | ------ | ------------------------------ |
| `/health`     | GET    | Health check (always works)    |
| `/ready`      | GET    | Readiness (needs model loaded) |
| `/model/info` | GET    | Model information              |
| `/model/load` | POST   | Load a model dynamically       |
| `/predict`    | POST   | Make predictions               |
| `/metrics`    | GET    | Prometheus metrics             |
| `/docs`       | GET    | Swagger UI                     |

### Test the API

```bash
# Health check (works even without model)
curl http://localhost:8000/health
# {"status":"healthy","model_loaded":false,...}

# Load a model
curl -X POST "http://localhost:8000/model/load?model_path=models/gat_cora_best.pt&model_type=gat"

# Check readiness (works after model loaded)
curl http://localhost:8000/ready
# {"ready":true}

# Get model info
curl http://localhost:8000/model/info

# Interactive Swagger docs
open http://localhost:8000/docs
```

---

## Docker Deployment

### Build and Run with Docker Compose

```bash
# Start all services (API, MLflow, Prometheus, Grafana)
cd docker
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Access Services

| Service        | URL                   | Credentials   |
| -------------- | --------------------- | ------------- |
| **API**        | http://localhost:8000 | -             |
| **MLflow**     | http://localhost:5000 | -             |
| **Prometheus** | http://localhost:9090 | -             |
| **Grafana**    | http://localhost:3000 | admin / admin |

### Run Training in Docker

```bash
docker-compose run trainer python -m src.cli train --dataset cora --model gat
```

---

## Testing

### Run All Tests

```bash
# Using pytest directly
pytest tests/ -v

# Using Makefile
make test
```

### Run Specific Test Categories

```bash
# Unit tests only
pytest tests/unit/ -v

# Integration tests only
pytest tests/integration/ -v

# Tests with coverage
pytest tests/ -v --cov=src --cov-report=html
open htmlcov/index.html
```

### Code Quality

```bash
# Lint code
make lint

# Format code
make format

# Type check
make typecheck

# All quality checks
make quality
```

---

## Common Commands Reference

### Quick Reference Card

```bash
# ═══════════════════════════════════════════════════════════════
# ENVIRONMENT
# ═══════════════════════════════════════════════════════════════
source venv/bin/activate          # Activate virtual environment
make install-dev                   # Install all dependencies
python -m src.cli info            # Show system info

# ═══════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════
python -m src.cli train --dataset cora --model gat --epochs 100
python -m src.cli train --dataset citeseer --model gcn --epochs 200 --lr 0.005
python -m src.cli train --dataset cora --model graphsage -o models/sage.pt

# ═══════════════════════════════════════════════════════════════
# BENCHMARKING
# ═══════════════════════════════════════════════════════════════
python -m src.cli benchmark --datasets cora --models gcn,gat,graphsage
python -m src.cli benchmark --datasets cora,citeseer --models all

# ═══════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════
python -m src.cli evaluate models/gat_cora_best.pt --dataset cora --model gat

# ═══════════════════════════════════════════════════════════════
# SERVING
# ═══════════════════════════════════════════════════════════════
python -m src.cli serve --port 8000
python -m src.cli serve --model models/gat_cora_best.pt --type gat --port 8000
curl -X POST "http://localhost:8000/model/load?model_path=models/gat_cora_best.pt&model_type=gat"

# ═══════════════════════════════════════════════════════════════
# MLFLOW
# ═══════════════════════════════════════════════════════════════
mlflow ui --port 5001              # Start tracking UI

# ═══════════════════════════════════════════════════════════════
# DOCKER
# ═══════════════════════════════════════════════════════════════
make docker-up                     # Start all services
make docker-down                   # Stop all services
make docker-logs                   # View logs

# ═══════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════
make test                          # Run all tests
make lint                          # Check code style
make format                        # Auto-format code
```

---

## Typical Workflow

### Day-to-Day Development

```bash
# 1. Activate environment
cd /Volumes/CrucialX9_MAC/Local_MCPs/social-media
source venv/bin/activate

# 2. Start MLflow UI (keep running in separate terminal)
mlflow ui --port 5001

# 3. Train models and iterate
python -m src.cli train --dataset cora --model gat --epochs 100

# 4. Compare results in browser
open http://localhost:5001

# 5. Run benchmark when ready
python -m src.cli benchmark --datasets cora --models gcn,gat,graphsage

# 6. Start API for serving
python -m src.cli serve --model models/gat_cora_best.pt
```

### Before Committing

```bash
make quality    # Run lint + format + typecheck
make test       # Run all tests
```

---

## Troubleshooting

| Issue                 | Solution                                 |
| --------------------- | ---------------------------------------- |
| `ModuleNotFoundError` | Run `pip install -e ".[dev]"`            |
| `torch not found`     | Install torch first: `pip install torch` |
| `Port in use`         | Use different port: `--port 5002`        |
| `MLflow empty`        | Train a model first to create runs       |
| `CUDA error`          | Use CPU: Set `device: cpu` in config     |

---

_Last updated: 2026-01-22_
