.PHONY: install install-dev test lint format clean train serve docker-build docker-up docs help

# Variables
PYTHON := python
PIP := pip
PROJECT := social-media-network-identification

# Colors for output
BLUE := \033[36m
GREEN := \033[32m
YELLOW := \033[33m
RESET := \033[0m

help: ## Show this help message
	@echo "$(BLUE)$(PROJECT)$(RESET)"
	@echo ""
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-15s$(RESET) %s\n", $$1, $$2}'

# Installation
install: ## Install production dependencies
	$(PIP) install -e .

install-dev: ## Install development dependencies
	$(PIP) install -e ".[dev]"
	pre-commit install

# Testing
test: ## Run all tests
	pytest tests/ -v --cov=src --cov-report=term-missing

test-unit: ## Run unit tests only
	pytest tests/unit/ -v

test-integration: ## Run integration tests only
	pytest tests/integration/ -v --timeout=300

test-cov: ## Run tests with coverage report
	pytest tests/ -v --cov=src --cov-report=html
	@echo "Coverage report: htmlcov/index.html"

# Code Quality
lint: ## Run linting
	ruff check src tests

lint-fix: ## Fix linting issues
	ruff check src tests --fix

format: ## Format code
	ruff format src tests

format-check: ## Check code formatting
	ruff format --check src tests

typecheck: ## Run type checking
	mypy src --ignore-missing-imports

quality: lint format-check typecheck ## Run all quality checks

# Training
train: ## Train default model on Cora
	$(PYTHON) -m src.cli train --dataset cora --model hygat --epochs 200

train-all: ## Train all models for benchmarking
	$(PYTHON) -m src.cli benchmark --datasets cora,citeseer --models all

# Serving
serve: ## Start API server
	$(PYTHON) -m src.cli serve --host 0.0.0.0 --port 8000

serve-dev: ## Start API server in development mode
	uvicorn src.serving.api:app --host 0.0.0.0 --port 8000 --reload

# Docker
docker-build: ## Build Docker image
	docker build -t smni:latest -f docker/Dockerfile --target production .

docker-build-dev: ## Build development Docker image
	docker build -t smni:dev -f docker/Dockerfile --target development .

docker-up: ## Start all services with Docker Compose
	cd docker && docker-compose up -d

docker-down: ## Stop all Docker services
	cd docker && docker-compose down

docker-logs: ## View Docker logs
	cd docker && docker-compose logs -f

# Documentation
docs: ## Build documentation
	mkdocs build

docs-serve: ## Serve documentation locally
	mkdocs serve

# Cleaning
clean: ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .ruff_cache
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

clean-data: ## Clean cached data
	rm -rf .cache/
	rm -rf data/processed/*

clean-models: ## Clean saved models
	rm -rf models/*.pt
	rm -rf mlruns/

clean-all: clean clean-data clean-models ## Clean everything

# Development
setup: install-dev ## Setup development environment
	mkdir -p data/raw data/processed data/external
	mkdir -p models logs mlruns
	@echo "$(GREEN)Development environment ready!$(RESET)"

check: quality test ## Run all checks

# Release
version: ## Show current version
	@$(PYTHON) -c "from src import __version__; print(__version__)"

release-patch: ## Create patch release
	bump2version patch

release-minor: ## Create minor release
	bump2version minor

release-major: ## Create major release
	bump2version major
