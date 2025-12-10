"""Unit tests for API schemas and validation."""

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    BatchPredictionRequest,
    PredictionRequest,
    PredictionResponse,
    PredictionResult,
    LabelPrediction,
)


class TestPredictionRequest:
    """Tests for PredictionRequest schema."""

    def test_valid_request(self):
        """Test valid prediction request."""
        request = PredictionRequest(text="Hello world", threshold=0.5)
        assert request.text == "Hello world"
        assert request.threshold == 0.5

    def test_default_threshold(self):
        """Test default threshold value."""
        request = PredictionRequest(text="Hello world")
        assert request.threshold == 0.5

    def test_empty_text_rejected(self):
        """Test that empty text is rejected."""
        with pytest.raises(ValidationError):
            PredictionRequest(text="")

    def test_whitespace_only_text_rejected(self):
        """Test that whitespace-only text is rejected."""
        with pytest.raises(ValidationError):
            PredictionRequest(text="   ")

    def test_text_stripped(self):
        """Test that text is stripped."""
        request = PredictionRequest(text="  Hello world  ")
        assert request.text == "Hello world"

    def test_threshold_bounds(self):
        """Test threshold bounds validation."""
        # Valid bounds
        PredictionRequest(text="test", threshold=0.0)
        PredictionRequest(text="test", threshold=1.0)

        # Invalid bounds
        with pytest.raises(ValidationError):
            PredictionRequest(text="test", threshold=-0.1)

        with pytest.raises(ValidationError):
            PredictionRequest(text="test", threshold=1.1)

    def test_max_text_length(self):
        """Test maximum text length validation."""
        # Just under limit should work
        long_text = "a" * 9999
        request = PredictionRequest(text=long_text)
        assert len(request.text) == 9999

        # Over limit should fail
        with pytest.raises(ValidationError):
            PredictionRequest(text="a" * 10001)


class TestBatchPredictionRequest:
    """Tests for BatchPredictionRequest schema."""

    def test_valid_batch_request(self):
        """Test valid batch prediction request."""
        request = BatchPredictionRequest(
            texts=["Hello", "World"],
            threshold=0.5,
        )
        assert len(request.texts) == 2

    def test_empty_list_rejected(self):
        """Test that empty list is rejected."""
        with pytest.raises(ValidationError):
            BatchPredictionRequest(texts=[])

    def test_max_batch_size(self):
        """Test maximum batch size validation."""
        # Just at limit should work
        texts = ["text"] * 100
        request = BatchPredictionRequest(texts=texts)
        assert len(request.texts) == 100

        # Over limit should fail
        with pytest.raises(ValidationError):
            BatchPredictionRequest(texts=["text"] * 101)

    def test_empty_text_in_batch_rejected(self):
        """Test that empty text in batch is rejected."""
        with pytest.raises(ValidationError):
            BatchPredictionRequest(texts=["valid", "", "also valid"])

    def test_long_text_in_batch_rejected(self):
        """Test that overly long text in batch is rejected."""
        with pytest.raises(ValidationError):
            BatchPredictionRequest(texts=["valid", "a" * 10001])


class TestPredictionResult:
    """Tests for PredictionResult schema."""

    def test_valid_result(self):
        """Test valid prediction result."""
        predictions = {
            "toxic": LabelPrediction(probability=0.8, is_toxic=True),
            "severe_toxic": LabelPrediction(probability=0.1, is_toxic=False),
        }
        result = PredictionResult(
            predictions=predictions,
            toxic_labels=["toxic"],
            is_toxic=True,
            max_toxicity=0.8,
        )
        assert result.is_toxic
        assert len(result.toxic_labels) == 1

    def test_no_toxic_labels(self):
        """Test result with no toxic labels."""
        predictions = {
            "toxic": LabelPrediction(probability=0.2, is_toxic=False),
        }
        result = PredictionResult(
            predictions=predictions,
            toxic_labels=[],
            is_toxic=False,
            max_toxicity=0.2,
        )
        assert not result.is_toxic
        assert len(result.toxic_labels) == 0


class TestLabelPrediction:
    """Tests for LabelPrediction schema."""

    def test_valid_prediction(self):
        """Test valid label prediction."""
        pred = LabelPrediction(probability=0.75, is_toxic=True)
        assert pred.probability == 0.75
        assert pred.is_toxic

    def test_probability_bounds(self):
        """Test probability bounds validation."""
        LabelPrediction(probability=0.0, is_toxic=False)
        LabelPrediction(probability=1.0, is_toxic=True)

        with pytest.raises(ValidationError):
            LabelPrediction(probability=-0.1, is_toxic=False)

        with pytest.raises(ValidationError):
            LabelPrediction(probability=1.1, is_toxic=False)
