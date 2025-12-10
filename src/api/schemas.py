"""Pydantic schemas for API request/response validation."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """Request schema for single prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Text to analyze for toxic content",
        examples=["This is a sample text to analyze."],
    )
    threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Classification threshold",
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        """Validate and clean text input."""
        v = v.strip()
        if not v:
            raise ValueError("Text cannot be empty or whitespace only")
        return v


class BatchPredictionRequest(BaseModel):
    """Request schema for batch prediction."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to analyze",
    )
    threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Classification threshold",
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, v: list[str]) -> list[str]:
        """Validate and clean text inputs."""
        cleaned = []
        for text in v:
            text = text.strip()
            if not text:
                raise ValueError("Texts cannot be empty or whitespace only")
            if len(text) > 10000:
                raise ValueError("Individual text length cannot exceed 10000 characters")
            cleaned.append(text)
        return cleaned


class LabelPrediction(BaseModel):
    """Prediction for a single label."""

    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability score for this label",
    )
    is_toxic: bool = Field(
        ...,
        description="Whether this label is above the threshold",
    )


class PredictionResult(BaseModel):
    """Result for a single prediction."""

    predictions: dict[str, LabelPrediction] = Field(
        ...,
        description="Predictions for each toxicity label",
    )
    toxic_labels: list[str] = Field(
        ...,
        description="List of labels marked as toxic",
    )
    is_toxic: bool = Field(
        ...,
        description="Whether any toxic content was detected",
    )
    max_toxicity: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Maximum toxicity probability across all labels",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "predictions": {
                    "toxic": {"probability": 0.85, "is_toxic": True},
                    "severe_toxic": {"probability": 0.12, "is_toxic": False},
                    "obscene": {"probability": 0.45, "is_toxic": False},
                    "threat": {"probability": 0.03, "is_toxic": False},
                    "insult": {"probability": 0.72, "is_toxic": True},
                    "identity_hate": {"probability": 0.08, "is_toxic": False},
                },
                "toxic_labels": ["toxic", "insult"],
                "is_toxic": True,
                "max_toxicity": 0.85,
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for single prediction."""

    success: bool = True
    result: PredictionResult
    latency_ms: float = Field(
        ...,
        description="Total request latency in milliseconds",
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction."""

    success: bool = True
    results: list[PredictionResult]
    total_latency_ms: float = Field(
        ...,
        description="Total batch latency in milliseconds",
    )
    per_sample_latency_ms: float = Field(
        ...,
        description="Average latency per sample in milliseconds",
    )


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str = Field(
        ...,
        description="Service health status",
        examples=["healthy"],
    )
    model_loaded: bool = Field(
        ...,
        description="Whether the model is loaded",
    )
    version: str = Field(
        ...,
        description="API version",
    )


class ModelInfoResponse(BaseModel):
    """Response schema for model information."""

    model_name: str = Field(
        ...,
        description="Name of the base model",
    )
    model_path: str = Field(
        ...,
        description="Path to the ONNX model",
    )
    num_labels: int = Field(
        ...,
        description="Number of output labels",
    )
    labels: list[str] = Field(
        ...,
        description="List of label names",
    )
    max_length: int = Field(
        ...,
        description="Maximum input sequence length",
    )
    inference_threads: int = Field(
        ...,
        description="Number of inference threads",
    )


class ErrorResponse(BaseModel):
    """Response schema for errors."""

    success: bool = False
    error: str = Field(
        ...,
        description="Error message",
    )
    error_type: str = Field(
        ...,
        description="Error type/code",
    )
    details: dict[str, Any] | None = Field(
        default=None,
        description="Additional error details",
    )
