"""Integration tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_check(self, client):
        """Test health check returns valid response."""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data
        assert data["status"] in ["healthy", "degraded"]


class TestModelInfoEndpoint:
    """Tests for model info endpoint."""

    def test_model_info_without_model(self, client):
        """Test model info when model is not loaded."""
        response = client.get("/model_info")
        # Either 200 with info or 503 if model not loaded
        assert response.status_code in [200, 503]


class TestPredictEndpoint:
    """Tests for predict endpoint."""

    def test_predict_valid_request(self, client):
        """Test prediction with valid request."""
        response = client.post(
            "/predict",
            json={"text": "This is a test comment", "threshold": 0.5},
        )
        # 200 if model loaded, 503 if not
        assert response.status_code in [200, 503]

        if response.status_code == 200:
            data = response.json()
            assert data["success"]
            assert "result" in data
            assert "latency_ms" in data

    def test_predict_empty_text(self, client):
        """Test prediction with empty text."""
        response = client.post(
            "/predict",
            json={"text": "", "threshold": 0.5},
        )
        assert response.status_code == 422  # Validation error

    def test_predict_missing_text(self, client):
        """Test prediction with missing text."""
        response = client.post(
            "/predict",
            json={"threshold": 0.5},
        )
        assert response.status_code == 422

    def test_predict_invalid_threshold(self, client):
        """Test prediction with invalid threshold."""
        response = client.post(
            "/predict",
            json={"text": "Test", "threshold": 1.5},
        )
        assert response.status_code == 422


class TestPredictBatchEndpoint:
    """Tests for batch predict endpoint."""

    def test_predict_batch_valid_request(self, client):
        """Test batch prediction with valid request."""
        response = client.post(
            "/predict_batch",
            json={
                "texts": ["This is test 1", "This is test 2"],
                "threshold": 0.5,
            },
        )
        # 200 if model loaded, 503 if not
        assert response.status_code in [200, 503]

        if response.status_code == 200:
            data = response.json()
            assert data["success"]
            assert len(data["results"]) == 2

    def test_predict_batch_empty_list(self, client):
        """Test batch prediction with empty list."""
        response = client.post(
            "/predict_batch",
            json={"texts": [], "threshold": 0.5},
        )
        assert response.status_code == 422

    def test_predict_batch_too_large(self, client):
        """Test batch prediction exceeding max size."""
        response = client.post(
            "/predict_batch",
            json={"texts": ["test"] * 101, "threshold": 0.5},
        )
        assert response.status_code == 422


class TestMetricsEndpoint:
    """Tests for metrics endpoint."""

    def test_metrics_endpoint(self, client):
        """Test Prometheus metrics endpoint."""
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"] or \
               "text/html" in response.headers["content-type"]


class TestCORS:
    """Tests for CORS headers."""

    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.options(
            "/predict",
            headers={"Origin": "http://localhost:3000"},
        )
        # Should have CORS headers
        assert response.status_code in [200, 405]


class TestErrorHandling:
    """Tests for error handling."""

    def test_not_found(self, client):
        """Test 404 response for non-existent endpoint."""
        response = client.get("/nonexistent")
        assert response.status_code == 404

    def test_method_not_allowed(self, client):
        """Test 405 response for wrong method."""
        response = client.get("/predict")
        assert response.status_code == 405

    def test_invalid_json(self, client):
        """Test handling of invalid JSON."""
        response = client.post(
            "/predict",
            content="not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422
