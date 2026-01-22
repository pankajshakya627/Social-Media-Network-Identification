"""
FastAPI-based model serving.

Provides RESTful API endpoints for model inference,
health checks, and monitoring.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest

from src.config import get_config

logger = logging.getLogger(__name__)

# Prometheus metrics
PREDICTION_COUNT = Counter(
    "prediction_requests_total",
    "Total number of prediction requests",
    ["model_name", "status"],
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction request latency",
    ["model_name"],
)


# Request/Response models
class NodeFeatures(BaseModel):
    """Node features for prediction."""
    
    features: list[list[float]] = Field(..., description="Node feature matrix")
    edge_index: list[list[int]] = Field(..., description="Edge indices [2, num_edges]")
    node_ids: list[int] | None = Field(None, description="Optional node IDs to predict")


class PredictionResponse(BaseModel):
    """Prediction response."""
    
    predictions: list[int] = Field(..., description="Predicted class labels")
    probabilities: list[list[float]] = Field(..., description="Class probabilities")
    model_name: str = Field(..., description="Model used for prediction")
    latency_ms: float = Field(..., description="Prediction latency in milliseconds")


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    model_loaded: bool
    model_name: str | None
    device: str


class ModelInfo(BaseModel):
    """Model information."""
    
    name: str
    num_parameters: int
    num_classes: int
    device: str


# Global model state
class ModelState:
    """Hold model state."""
    
    def __init__(self):
        self.model = None
        self.model_name = None
        self.device = None
        self.num_classes = None


model_state = ModelState()


def load_model(model_path: str | Path, model_type: str = "hygat") -> None:
    """
    Load model for serving.
    
    Args:
        model_path: Path to saved model.
        model_type: Type of model to load.
    """
    from src.models import GCN, GAT, GraphSAGE, HyGAT
    
    cfg = get_config()
    
    # Determine device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get model config from checkpoint or use defaults
    model_config = checkpoint.get("model_config", {})
    
    # Create model based on type
    model_classes = {
        "gcn": GCN,
        "gat": GAT,
        "graphsage": GraphSAGE,
        "hygat": HyGAT,
    }
    
    if model_type not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Initialize model (you'd need to pass correct parameters)
    # This is a simplified version - in production, save full config
    in_channels = model_config.get("in_channels", 1433)
    num_classes = model_config.get("num_classes", 7)
    
    if model_type == "hygat":
        model = HyGAT(in_channels=in_channels, num_classes=num_classes)
    elif model_type == "gcn":
        model = GCN(in_channels=in_channels, out_channels=num_classes)
    elif model_type == "gat":
        model = GAT(in_channels=in_channels, out_channels=num_classes)
    else:
        model = GraphSAGE(in_channels=in_channels, out_channels=num_classes)
    
    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    # Update global state
    model_state.model = model
    model_state.model_name = model_type
    model_state.device = device
    model_state.num_classes = num_classes
    
    logger.info(f"Loaded {model_type} model on {device}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting API server")
    
    # Try to load default model if specified
    cfg = get_config()
    default_model = Path("models/best_model.pt")
    if default_model.exists():
        try:
            load_model(default_model)
        except Exception as e:
            logger.warning(f"Could not load default model: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down API server")


def create_app() -> FastAPI:
    """Create FastAPI application."""
    cfg = get_config()
    
    app = FastAPI(
        title="Social Media Network Identification API",
        description="API for social network identification using GNN models",
        version="0.1.0",
        lifespan=lifespan,
    )
    
    # CORS middleware
    if cfg.serving.cors_enabled if hasattr(cfg.serving, 'cors_enabled') else True:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    # Health check endpoint
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Check API health status."""
        return HealthResponse(
            status="healthy",
            model_loaded=model_state.model is not None,
            model_name=model_state.model_name,
            device=str(model_state.device) if model_state.device else "none",
        )
    
    # Readiness check
    @app.get("/ready")
    async def readiness_check():
        """Check if API is ready to serve predictions."""
        if model_state.model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        return {"ready": True}
    
    # Model info endpoint
    @app.get("/model/info", response_model=ModelInfo)
    async def get_model_info():
        """Get information about loaded model."""
        if model_state.model is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No model loaded",
            )
        
        return ModelInfo(
            name=model_state.model_name,
            num_parameters=model_state.model.count_parameters(),
            num_classes=model_state.num_classes,
            device=str(model_state.device),
        )
    
    # Prediction endpoint
    @app.post("/predict", response_model=PredictionResponse)
    async def predict(request: NodeFeatures):
        """
        Make predictions on graph data.
        
        Accepts node features and edge indices, returns predictions.
        """
        if model_state.model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        
        start_time = time.time()
        
        try:
            # Convert to tensors
            x = torch.tensor(request.features, dtype=torch.float32)
            edge_index = torch.tensor(request.edge_index, dtype=torch.long)
            
            # Move to device
            x = x.to(model_state.device)
            edge_index = edge_index.to(model_state.device)
            
            # Make prediction
            with torch.no_grad():
                output = model_state.model(x, edge_index)
                
                if isinstance(output, dict):
                    logits = output.get("node", output.get("logits"))
                else:
                    logits = output
                
                probs = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)
            
            # Filter by node IDs if specified
            if request.node_ids is not None:
                preds = preds[request.node_ids]
                probs = probs[request.node_ids]
            
            latency_ms = (time.time() - start_time) * 1000
            
            # Update metrics
            PREDICTION_COUNT.labels(
                model_name=model_state.model_name, status="success"
            ).inc()
            PREDICTION_LATENCY.labels(
                model_name=model_state.model_name
            ).observe(latency_ms / 1000)
            
            return PredictionResponse(
                predictions=preds.cpu().tolist(),
                probabilities=probs.cpu().tolist(),
                model_name=model_state.model_name,
                latency_ms=latency_ms,
            )
        
        except Exception as e:
            PREDICTION_COUNT.labels(
                model_name=model_state.model_name or "unknown", status="error"
            ).inc()
            
            logger.error(f"Prediction error: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(e),
            )
    
    # Batch prediction endpoint
    @app.post("/predict/batch")
    async def predict_batch(requests: list[NodeFeatures]):
        """Make batch predictions."""
        results = []
        for req in requests:
            result = await predict(req)
            results.append(result)
        return results
    
    # Metrics endpoint (Prometheus)
    @app.get("/metrics")
    async def metrics():
        """Prometheus metrics endpoint."""
        from fastapi.responses import Response
        return Response(
            content=generate_latest(),
            media_type="text/plain",
        )
    
    # Model loading endpoint
    @app.post("/model/load")
    async def load_model_endpoint(
        model_path: str,
        model_type: str = "hygat",
    ):
        """Load a model from disk."""
        try:
            load_model(model_path, model_type)
            return {"status": "loaded", "model": model_type}
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e),
            )
    
    return app


# Create default app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    cfg = get_config()
    uvicorn.run(
        "src.serving.api:app",
        host=cfg.serving.host,
        port=cfg.serving.port,
        workers=cfg.serving.workers,
        reload=False,
    )
