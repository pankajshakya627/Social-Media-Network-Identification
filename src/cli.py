"""
Command Line Interface for the ML pipeline.

Provides commands for training, evaluation, serving, and benchmarking.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger = logging.getLogger(__name__)
console = Console()

app = typer.Typer(
    name="smni",
    help="Social Media Network Identification - ML Pipeline CLI",
    add_completion=False,
)


@app.command()
def train(
    dataset: str = typer.Option("cora", "--dataset", "-d", help="Dataset name"),
    model: str = typer.Option("hygat", "--model", "-m", help="Model type"),
    epochs: int = typer.Option(200, "--epochs", "-e", help="Number of epochs"),
    lr: float = typer.Option(0.01, "--lr", help="Learning rate"),
    hidden: int = typer.Option(64, "--hidden", help="Hidden dimension"),
    tune: bool = typer.Option(False, "--tune", help="Run hyperparameter tuning"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output path"),
):
    """Train a model on the specified dataset."""
    import torch
    
    from src.config import get_config
    from src.data.data_loader import load_dataset
    from src.data.preprocessor import preprocess_data
    from src.models import GCN, GAT, GraphSAGE, HyGAT
    from src.training.trainer import Trainer
    
    console.print(f"[bold blue]Training {model} on {dataset}[/bold blue]")
    
    # Load and preprocess data
    console.print("Loading dataset...")
    data = load_dataset(dataset)
    data = preprocess_data(data)
    
    console.print(f"  Nodes: {data.num_nodes}, Edges: {data.num_edges}")
    console.print(f"  Features: {data.x.shape[1]}, Classes: {data.y.max().item() + 1}")
    
    # Create model
    in_channels = data.x.shape[1]
    num_classes = data.y.max().item() + 1
    
    model_classes = {
        "gcn": GCN,
        "gat": GAT,
        "graphsage": GraphSAGE,
        "hygat": HyGAT,
    }
    
    if model not in model_classes:
        console.print(f"[red]Unknown model: {model}[/red]")
        raise typer.Exit(1)
    
    console.print(f"Creating {model} model...")
    if model == "hygat":
        net = HyGAT(in_channels=in_channels, num_classes=num_classes)
    else:
        net = model_classes[model](
            in_channels=in_channels,
            out_channels=num_classes,
            hidden_channels=[hidden, hidden // 2],
        )
    
    console.print(f"  Parameters: {net.count_parameters():,}")
    
    # Train
    console.print("Training...")
    trainer = Trainer(
        model=net,
        learning_rate=lr,
        epochs=epochs,
        patience=20,
    )
    
    history = trainer.train(data)
    
    # Evaluate
    console.print("Evaluating...")
    results = trainer.evaluate(data, mask_type="test")
    
    console.print(f"\n[bold green]Results:[/bold green]")
    console.print(f"  Test Accuracy: {results['accuracy']:.4f}")
    console.print(f"  Test Loss: {results['loss']:.4f}")
    
    # Save model
    if output:
        output_path = Path(output)
    else:
        output_path = Path("models") / f"{model}_{dataset}_best.pt"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(output_path)
    console.print(f"\n[bold]Model saved to {output_path}[/bold]")


@app.command()
def evaluate(
    model_path: str = typer.Argument(..., help="Path to saved model"),
    dataset: str = typer.Option("cora", "--dataset", "-d", help="Dataset name"),
    model_type: str = typer.Option("hygat", "--model", "-m", help="Model type"),
):
    """Evaluate a trained model."""
    import torch
    
    from src.data.data_loader import load_dataset
    from src.data.preprocessor import preprocess_data
    from src.evaluation.evaluator import ModelEvaluator
    from src.models import GCN, GAT, GraphSAGE, HyGAT
    
    console.print(f"[bold blue]Evaluating model on {dataset}[/bold blue]")
    
    # Load data
    data = load_dataset(dataset)
    data = preprocess_data(data)
    
    # Create and load model
    in_channels = data.x.shape[1]
    num_classes = data.y.max().item() + 1
    
    model_classes = {
        "gcn": GCN,
        "gat": GAT,
        "graphsage": GraphSAGE,
        "hygat": HyGAT,
    }
    
    if model_type == "hygat":
        model = HyGAT(in_channels=in_channels, num_classes=num_classes)
    else:
        model = model_classes[model_type](
            in_channels=in_channels,
            out_channels=num_classes,
        )
    
    model.load(model_path)
    
    # Evaluate
    evaluator = ModelEvaluator()
    results = evaluator.evaluate(model, data, mask="test")
    
    # Display results
    table = Table(title="Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    for key, value in results.items():
        if isinstance(value, float):
            table.add_row(key, f"{value:.4f}")
    
    console.print(table)


@app.command()
def benchmark(
    datasets: str = typer.Option("cora", "--datasets", "-d", help="Comma-separated datasets"),
    models: str = typer.Option("all", "--models", "-m", help="Comma-separated models or 'all'"),
):
    """Benchmark models on multiple datasets."""
    import torch
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef
    
    console.print("[bold blue]Running Benchmark[/bold blue]")
    
    dataset_list = [d.strip() for d in datasets.split(",")]
    
    if models == "all":
        model_list = ["gcn", "gat", "graphsage", "hygat"]
    else:
        model_list = [m.strip() for m in models.split(",")]
    
    console.print(f"Datasets: {dataset_list}")
    console.print(f"Models: {model_list}")
    
    # Results table with more metrics
    table = Table(title="Benchmark Results")
    table.add_column("Dataset", style="cyan")
    table.add_column("Model", style="magenta")
    table.add_column("Accuracy", style="green")
    table.add_column("F1-Macro", style="green")
    table.add_column("Precision", style="green")
    table.add_column("Recall", style="green")
    table.add_column("MCC", style="green")
    
    for dataset in dataset_list:
        for model in model_list:
            console.print(f"\nTraining {model} on {dataset}...")
            
            try:
                # Quick training for benchmark
                from src.data.data_loader import load_dataset
                from src.data.preprocessor import preprocess_data
                from src.models import GCN, GAT, GraphSAGE, HyGAT
                from src.training.trainer import Trainer
                
                data = load_dataset(dataset)
                data = preprocess_data(data)
                
                in_channels = data.x.shape[1]
                num_classes = data.y.max().item() + 1
                
                if model == "hygat":
                    net = HyGAT(in_channels=in_channels, num_classes=num_classes)
                elif model == "gcn":
                    net = GCN(in_channels=in_channels, out_channels=num_classes)
                elif model == "gat":
                    net = GAT(in_channels=in_channels, out_channels=num_classes)
                else:
                    net = GraphSAGE(in_channels=in_channels, out_channels=num_classes)
                
                trainer = Trainer(
                    model=net,
                    epochs=100,
                    patience=10,
                    use_mlflow=False,
                )
                
                trainer.train(data)
                
                # Get predictions for metrics
                net.eval()
                device = next(net.parameters()).device
                data = data.to(device)
                
                with torch.no_grad():
                    out = net(data.x, data.edge_index)
                    if isinstance(out, dict):
                        logits = out.get("node", out.get("logits"))
                    else:
                        logits = out
                    
                    preds = logits[data.test_mask].argmax(dim=1).cpu().numpy()
                    labels = data.y[data.test_mask].cpu().numpy()
                
                # Compute metrics
                acc = accuracy_score(labels, preds)
                f1 = f1_score(labels, preds, average="macro", zero_division=0)
                prec = precision_score(labels, preds, average="macro", zero_division=0)
                rec = recall_score(labels, preds, average="macro", zero_division=0)
                mcc = matthews_corrcoef(labels, preds)
                
                table.add_row(
                    dataset,
                    model,
                    f"{acc:.4f}",
                    f"{f1:.4f}",
                    f"{prec:.4f}",
                    f"{rec:.4f}",
                    f"{mcc:.4f}",
                )
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                table.add_row(dataset, model, "Error", "Error", "Error", "Error", "Error")
    
    console.print("\n")
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Host address"),
    port: int = typer.Option(8000, "--port", "-p", help="Port number"),
    workers: int = typer.Option(1, "--workers", "-w", help="Number of workers"),
    model_path: Optional[str] = typer.Option(None, "--model", "-m", help="Model to load"),
    model_type: str = typer.Option("gat", "--type", "-t", help="Model type (gcn, gat, graphsage, hygat)"),
):
    """Start the API server."""
    import uvicorn
    
    from src.serving.api import app as api_app, load_model
    
    console.print(f"[bold blue]Starting API server on {host}:{port}[/bold blue]")
    
    if model_path:
        console.print(f"Loading {model_type} model from {model_path}")
        load_model(model_path, model_type)
    
    uvicorn.run(
        "src.serving.api:app",
        host=host,
        port=port,
        workers=workers,
        reload=False,
    )


@app.command()
def info():
    """Display system and configuration information."""
    import torch
    
    from src.config import get_config
    
    console.print("[bold blue]System Information[/bold blue]")
    
    table = Table()
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    
    # PyTorch info
    table.add_row("PyTorch Version", torch.__version__)
    table.add_row("CUDA Available", str(torch.cuda.is_available()))
    
    if torch.cuda.is_available():
        table.add_row("CUDA Version", torch.version.cuda)
        table.add_row("GPU Device", torch.cuda.get_device_name(0))
    
    table.add_row("MPS Available", str(torch.backends.mps.is_available()))
    
    # Config info
    cfg = get_config()
    table.add_row("Project Name", cfg.project.name)
    table.add_row("Version", cfg.project.version)
    
    console.print(table)


if __name__ == "__main__":
    app()
