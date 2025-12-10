"""FastAPI application for ToxiGuard toxic content classification."""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.middleware import RateLimitMiddleware, RequestLoggingMiddleware
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    LabelPrediction,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    PredictionResult,
)
from src.models.inference import ONNXInference, get_inference_engine, reset_inference_engine
from src.utils.config import Settings, get_settings
from src.utils.logging import get_logger, setup_logging
from src.utils.metrics import (
    MODEL_LOADED,
    init_metrics,
    record_batch_size,
    record_inference_latency,
    record_prediction,
)

logger = get_logger(__name__)

# Global inference engine
inference_engine: ONNXInference | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global inference_engine

    # Startup
    logger.info("Starting ToxiGuard API")

    settings = get_settings()

    # Set up logging
    setup_logging(
        level=settings.monitoring.logging.level,
        format_type=settings.monitoring.logging.format,
        correlation_id=settings.monitoring.logging.correlation_id,
    )

    # Load model
    model_path = os.getenv("MODEL_PATH", "models/onnx/model_quantized.onnx")

    if Path(model_path).exists():
        try:
            inference_engine = ONNXInference(
                model_path=model_path,
                num_threads=settings.inference.num_threads,
            )

            # Warmup
            warmup_stats = inference_engine.warmup()
            logger.info("Model warmup complete", **warmup_stats)

            MODEL_LOADED.set(1)
            init_metrics(version="1.0.0", model_name=settings.model.name)

            logger.info("Model loaded successfully", model_path=model_path)

        except Exception as e:
            logger.error("Failed to load model", error=str(e))
            MODEL_LOADED.set(0)
    else:
        logger.warning("Model not found, running in degraded mode", model_path=model_path)
        MODEL_LOADED.set(0)

    yield

    # Shutdown
    logger.info("Shutting down ToxiGuard API")
    reset_inference_engine()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create FastAPI application.

    Args:
        settings: Optional settings override

    Returns:
        FastAPI application
    """
    settings = settings or get_settings()

    app = FastAPI(
        title="ToxiGuard API",
        description="Real-time toxic content classification API",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Add middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=settings.api.rate_limit.requests_per_minute,
        burst=settings.api.rate_limit.burst,
    )

    # Exception handlers
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": exc.detail,
                "error_type": "http_error",
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Internal server error",
                "error_type": "internal_error",
            },
        )

    return app


# Create default app
app = create_app()


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Health check endpoint.

    Returns service health status and model availability.
    """
    return HealthResponse(
        status="healthy" if inference_engine else "degraded",
        model_loaded=inference_engine is not None,
        version="1.0.0",
    )


@app.get("/model_info", response_model=ModelInfoResponse, tags=["Info"])
async def model_info() -> ModelInfoResponse:
    """Get model information.

    Returns details about the loaded model.
    """
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Model not loaded")

    info = inference_engine.get_model_info()

    return ModelInfoResponse(
        model_name="distilbert-base-uncased",
        model_path=info["model_path"],
        num_labels=info["num_labels"],
        labels=info["labels"],
        max_length=info["max_length"],
        inference_threads=info["num_threads"],
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Prediction"],
)
async def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict toxicity for a single text.

    Analyzes the input text and returns toxicity scores for each category.
    """
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.perf_counter()

    try:
        # Run inference
        result = inference_engine.predict(
            request.text,
            threshold=request.threshold,
            return_latency=True,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Record metrics
        record_inference_latency(result["latency"]["inference_ms"] / 1000)
        record_batch_size(1)

        settings = get_settings()
        record_prediction(
            labels=settings.model.labels,
            scores=result["probabilities"],
            threshold=request.threshold,
        )

        # Format response
        predictions = {
            label: LabelPrediction(
                probability=pred["probability"],
                is_toxic=pred["is_toxic"],
            )
            for label, pred in result["predictions"].items()
        }

        return PredictionResponse(
            success=True,
            result=PredictionResult(
                predictions=predictions,
                toxic_labels=result["toxic_labels"],
                is_toxic=result["is_toxic"],
                max_toxicity=result["max_toxicity"],
            ),
            latency_ms=latency_ms,
        )

    except Exception as e:
        logger.error("Prediction failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post(
    "/predict_batch",
    response_model=BatchPredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Prediction"],
)
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict toxicity for multiple texts.

    Analyzes a batch of texts and returns toxicity scores for each.
    Optimized for throughput with batch processing.
    """
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.perf_counter()

    try:
        # Run batch inference
        result = inference_engine.predict(
            request.texts,
            threshold=request.threshold,
            return_latency=True,
        )

        total_latency_ms = (time.perf_counter() - start_time) * 1000

        # Record metrics
        record_inference_latency(result["latency"]["inference_ms"] / 1000)
        record_batch_size(len(request.texts))

        # Format results
        results = []
        for item in result["results"]:
            predictions = {
                label: LabelPrediction(
                    probability=pred["probability"],
                    is_toxic=pred["is_toxic"],
                )
                for label, pred in item["predictions"].items()
            }

            results.append(
                PredictionResult(
                    predictions=predictions,
                    toxic_labels=item["toxic_labels"],
                    is_toxic=item["is_toxic"],
                    max_toxicity=item["max_toxicity"],
                )
            )

        return BatchPredictionResponse(
            success=True,
            results=results,
            total_latency_ms=total_latency_ms,
            per_sample_latency_ms=total_latency_ms / len(request.texts),
        )

    except Exception as e:
        logger.error("Batch prediction failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint.

    Exports metrics in Prometheus format for monitoring.
    """
    from fastapi.responses import Response

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


def run_server():
    """Run the API server."""
    import uvicorn

    settings = get_settings()

    uvicorn.run(
        "src.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        workers=settings.api.workers,
        reload=settings.api.reload,
        log_level=settings.api.log_level,
    )


if __name__ == "__main__":
    run_server()
