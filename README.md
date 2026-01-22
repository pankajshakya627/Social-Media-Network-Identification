# Social Media Network Identification

> Production-grade ML pipeline for social network node classification using Graph Neural Networks.

## 🚀 Quick Start

```bash
# 1. Setup
cd /Volumes/CrucialX9_MAC/Local_MCPs/social-media
source venv/bin/activate

# 2. Train a model
python -m src.cli train --dataset cora --model gat --epochs 100

# 3. Start API server
python -m src.cli serve --model models/gat_cora_best.pt --type gat --port 8000

# 4. Make predictions
python predict.py
```

---

## 📋 Table of Contents

- [Installation](#installation)
- [Training](#training)
- [Evaluation](#evaluation)
- [API Server](#api-server)
- [MLflow Tracking](#mlflow-tracking)
- [Benchmarking](#benchmarking)
- [Docker Deployment](#docker-deployment)

---

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install -e ".[dev]"

# Verify
python -m src.cli info
```

---

## Training

### Available Models

| Model       | Description                 | Accuracy (Cora) |
| ----------- | --------------------------- | --------------- |
| `gcn`       | Graph Convolutional Network | ~84%            |
| `gat`       | Graph Attention Network     | ~87%            |
| `graphsage` | Inductive Node Embedding    | ~86%            |
| `hygat`     | Hybrid GAT + Transformer    | Research        |

### Available Datasets

| Dataset    | Nodes  | Features | Classes |
| ---------- | ------ | -------- | ------- |
| `cora`     | 2,708  | 1,433    | 7       |
| `citeseer` | 3,327  | 3,703    | 6       |
| `pubmed`   | 19,717 | 500      | 3       |

### Train a Model

```bash
# Basic training
python -m src.cli train --dataset cora --model gat --epochs 100

# With custom parameters
python -m src.cli train \
  --dataset cora \
  --model gat \
  --epochs 200 \
  --lr 0.01 \
  --hidden 64 \
  --output models/my_model.pt
```

---

## Evaluation

```bash
python -m src.cli evaluate models/gat_cora_best.pt --dataset cora --model gat
```

---

## API Server

### Start Server

```bash
# Without model (load later via API)
python -m src.cli serve --port 8000

# With model (ready to predict immediately)
python -m src.cli serve --model models/gat_cora_best.pt --type gat --port 8000
```

### API Endpoints

| Endpoint         | Method | Description             |
| ---------------- | ------ | ----------------------- |
| `/health`        | GET    | Health check            |
| `/ready`         | GET    | Readiness (needs model) |
| `/model/info`    | GET    | Model information       |
| `/model/load`    | POST   | Load model dynamically  |
| `/predict`       | POST   | Make predictions        |
| `/predict/batch` | POST   | Batch predictions       |
| `/metrics`       | GET    | Prometheus metrics      |
| `/docs`          | GET    | Swagger UI              |

### Load Model via API

```bash
curl -X POST "http://localhost:8000/model/load?model_path=models/gat_cora_best.pt&model_type=gat"
```

### Make Predictions

**Python:**

```python
import requests, random

# Generate test data (must match training features dimension)
features = [[random.random() for _ in range(1433)] for _ in range(3)]
edge_index = [[0, 1, 1, 2], [1, 0, 2, 1]]

response = requests.post(
    'http://localhost:8000/predict',
    json={'features': features, 'edge_index': edge_index}
)
print(response.json())
```

**Response:**

```json
{
  "predictions": [3, 3, 3],
  "probabilities": [[0.13, 0.08, 0.15, 0.31, 0.16, 0.11, 0.07], ...],
  "model_name": "gat",
  "latency_ms": 45.14
}
```

---

## MLflow Tracking

### Start MLflow UI

```bash
mlflow ui --port 5001
# Open: http://localhost:5001
```

### What's Tracked

- **Per Epoch:** train_loss, val_loss, train_acc, val_acc, learning_rate
- **Final:** best_val_loss, best_val_acc, epochs_trained
- **Parameters:** model_name, epochs, learning_rate, device

See [docs/MLFLOW_GUIDE.md](docs/MLFLOW_GUIDE.md) for advanced usage.

---

## Benchmarking

```bash
# Compare models on single dataset
python -m src.cli benchmark --datasets cora --models gcn,gat,graphsage

# Multi-dataset benchmark
python -m src.cli benchmark --datasets cora,citeseer,pubmed --models gcn,gat,graphsage
```

### Sample Output

```
                             Benchmark Results
┏━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃ Dataset ┃ Model     ┃ Accuracy ┃ F1-Macro ┃ Precision ┃ Recall ┃ MCC    ┃
┡━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
│ cora    │ gcn       │ 0.8504   │ 0.8389   │ 0.8494    │ 0.8333 │ 0.8179 │
│ cora    │ gat       │ 0.8704   │ 0.8720   │ 0.8872    │ 0.8601 │ 0.8418 │
│ cora    │ graphsage │ 0.8577   │ 0.8525   │ 0.8780    │ 0.8404 │ 0.8276 │
└─────────┴───────────┴──────────┴──────────┴───────────┴────────┴────────┘
```

---

## Docker Deployment

```bash
# Start all services (API, MLflow, Prometheus, Grafana)
cd docker && docker-compose up -d

# Access services
# API:        http://localhost:8000
# MLflow:     http://localhost:5000
# Grafana:    http://localhost:3000 (admin/admin)
# Prometheus: http://localhost:9090
```

---

## Command Reference

```bash
# Training
python -m src.cli train --dataset cora --model gat --epochs 100

# Evaluation
python -m src.cli evaluate models/gat_cora_best.pt --dataset cora --model gat

# Serve
python -m src.cli serve --model models/gat_cora_best.pt --type gat --port 8000

# Benchmark
python -m src.cli benchmark --datasets cora --models gcn,gat,graphsage

# System Info
python -m src.cli info

# MLflow UI
mlflow ui --port 5001
```

---

## Documentation

| Guide                                     | Description                   |
| ----------------------------------------- | ----------------------------- |
| [PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) | Complete end-to-end guide     |
| [MLFLOW_GUIDE.md](docs/MLFLOW_GUIDE.md)   | MLflow setup & advanced usage |

---

## License

MIT License
