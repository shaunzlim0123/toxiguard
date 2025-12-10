"""Prometheus metrics for monitoring."""

from prometheus_client import Counter, Gauge, Histogram, Info

# Application info
APP_INFO = Info("toxiguard", "ToxiGuard application information")

# Request metrics
REQUEST_COUNT = Counter(
    "toxiguard_requests_total",
    "Total number of requests",
    ["endpoint", "method", "status"],
)

REQUEST_LATENCY = Histogram(
    "toxiguard_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint", "method"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0),
)

# Inference metrics
INFERENCE_LATENCY = Histogram(
    "toxiguard_inference_latency_seconds",
    "Model inference latency in seconds",
    ["model_type"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.5),
)

INFERENCE_BATCH_SIZE = Histogram(
    "toxiguard_inference_batch_size",
    "Batch size for inference requests",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128),
)

# Prediction metrics
PREDICTIONS_TOTAL = Counter(
    "toxiguard_predictions_total",
    "Total number of predictions made",
    ["label"],
)

TOXIC_CONTENT_DETECTED = Counter(
    "toxiguard_toxic_content_detected_total",
    "Total count of toxic content detected",
    ["category"],
)

CONFIDENCE_SCORE = Histogram(
    "toxiguard_confidence_score",
    "Distribution of prediction confidence scores",
    ["label"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
)

# Model metrics
MODEL_LOADED = Gauge(
    "toxiguard_model_loaded",
    "Whether the model is loaded (1) or not (0)",
)

MODEL_VERSION = Info(
    "toxiguard_model",
    "Model version information",
)

# Error metrics
ERROR_COUNT = Counter(
    "toxiguard_errors_total",
    "Total number of errors",
    ["error_type", "endpoint"],
)

# Rate limiting metrics
RATE_LIMIT_EXCEEDED = Counter(
    "toxiguard_rate_limit_exceeded_total",
    "Number of requests that exceeded rate limit",
    ["client_ip"],
)


def init_metrics(version: str, model_name: str) -> None:
    """Initialize application metrics.

    Args:
        version: Application version
        model_name: Name of the loaded model
    """
    APP_INFO.info({"version": version})
    MODEL_VERSION.info({"name": model_name, "type": "onnx"})


def record_prediction(
    labels: list[str],
    scores: list[float],
    threshold: float = 0.5,
) -> None:
    """Record prediction metrics.

    Args:
        labels: List of label names
        scores: List of prediction scores
        threshold: Threshold for considering content toxic
    """
    for label, score in zip(labels, scores):
        PREDICTIONS_TOTAL.labels(label=label).inc()
        CONFIDENCE_SCORE.labels(label=label).observe(score)

        if score >= threshold:
            TOXIC_CONTENT_DETECTED.labels(category=label).inc()


def record_inference_latency(latency: float, model_type: str = "onnx") -> None:
    """Record inference latency.

    Args:
        latency: Latency in seconds
        model_type: Type of model (onnx, pytorch, etc.)
    """
    INFERENCE_LATENCY.labels(model_type=model_type).observe(latency)


def record_batch_size(batch_size: int) -> None:
    """Record batch size for inference.

    Args:
        batch_size: Size of the inference batch
    """
    INFERENCE_BATCH_SIZE.observe(batch_size)


def record_request(
    endpoint: str,
    method: str,
    status: int,
    latency: float,
) -> None:
    """Record request metrics.

    Args:
        endpoint: API endpoint path
        method: HTTP method
        status: Response status code
        latency: Request latency in seconds
    """
    REQUEST_COUNT.labels(endpoint=endpoint, method=method, status=status).inc()
    REQUEST_LATENCY.labels(endpoint=endpoint, method=method).observe(latency)


def record_error(error_type: str, endpoint: str) -> None:
    """Record error metrics.

    Args:
        error_type: Type of error
        endpoint: API endpoint where error occurred
    """
    ERROR_COUNT.labels(error_type=error_type, endpoint=endpoint).inc()
