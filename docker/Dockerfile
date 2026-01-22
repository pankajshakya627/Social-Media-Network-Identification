# Multi-stage Dockerfile for Social Media Network Identification

# ============================================
# Stage 1: Base image with dependencies
# ============================================
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# ============================================
# Stage 2: Dependencies
# ============================================
FROM base as dependencies

# Copy requirements
COPY pyproject.toml .

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install torch-geometric && \
    pip install -e .

# ============================================
# Stage 3: Development image
# ============================================
FROM dependencies as development

# Install dev dependencies
RUN pip install -e ".[dev]"

# Copy source code
COPY . .

# Set ownership
RUN chown -R appuser:appuser /app

USER appuser

# Default command for development
CMD ["python", "-m", "pytest", "tests/", "-v"]

# ============================================
# Stage 4: Training image
# ============================================
FROM dependencies as training

# Copy source code
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

# Create directories
RUN mkdir -p data models logs mlruns

# Set ownership
RUN chown -R appuser:appuser /app

USER appuser

# Training entrypoint
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["train", "--dataset", "cora", "--model", "hygat"]

# ============================================
# Stage 5: Production image
# ============================================
FROM dependencies as production

# Copy only necessary files
COPY src/ ./src/
COPY configs/ ./configs/

# Create directories
RUN mkdir -p models logs

# Set ownership
RUN chown -R appuser:appuser /app

USER appuser

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Production entrypoint
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
