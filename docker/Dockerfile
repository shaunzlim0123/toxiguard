# ToxiGuard Production Dockerfile
# Multi-stage build for optimized image size

# =============================================================================
# Stage 1: Build stage
# =============================================================================
FROM python:3.11-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir build && \
    pip wheel --no-cache-dir --wheel-dir /wheels \
    torch --index-url https://download.pytorch.org/whl/cpu && \
    pip wheel --no-cache-dir --wheel-dir /wheels \
    transformers \
    onnxruntime \
    fastapi \
    uvicorn[standard] \
    pydantic \
    pydantic-settings \
    prometheus-client \
    structlog \
    httpx \
    tenacity \
    python-dotenv \
    python-multipart

# =============================================================================
# Stage 2: Production stage
# =============================================================================
FROM python:3.11-slim as production

WORKDIR /app

# Create non-root user
RUN groupadd -r toxiguard && useradd -r -g toxiguard toxiguard

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy wheels and install
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# Copy application code
COPY src/ ./src/
COPY configs/ ./configs/

# Copy model (this will be overridden by volume mount or CI/CD)
# COPY models/onnx/ ./models/onnx/

# Create directories for models
RUN mkdir -p models/onnx

# Set ownership
RUN chown -R toxiguard:toxiguard /app

# Switch to non-root user
USER toxiguard

# Environment variables
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    ENV=prod \
    MODEL_PATH=/app/models/onnx/model_quantized.onnx \
    PORT=8080

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Run the application
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
