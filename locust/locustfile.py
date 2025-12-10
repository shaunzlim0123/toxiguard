"""Locust load testing for ToxiGuard API.

Simulates 1M+ daily requests to validate system stability.

Run with:
    locust -f locustfile.py --host http://localhost:8080

Or for headless mode:
    locust -f locustfile.py --host http://localhost:8080 \
           --users 100 --spawn-rate 10 --run-time 5m --headless
"""

import json
import random
import time
from typing import Any

from locust import HttpUser, between, events, task
from locust.runners import MasterRunner, WorkerRunner

# Sample texts for testing
SAMPLE_TEXTS = [
    "This is a normal comment about the weather.",
    "Great job on this project! Really impressive work.",
    "I disagree with your point, but I respect your opinion.",
    "The movie was okay, nothing special.",
    "Can you help me understand this concept better?",
    "I hate this so much, it's terrible!",
    "You're such an idiot, how can you be so stupid?",
    "This is the worst thing I've ever seen!",
    "Go away, nobody wants you here!",
    "That's a really dumb idea.",
    "I'm going to report this content.",
    "Why would anyone think this is a good idea?",
    "This article is very informative and well-written.",
    "I learned a lot from this tutorial, thanks!",
    "The customer service was excellent.",
]

TOXIC_TEXTS = [
    "You're a complete moron and should be ashamed!",
    "I hope something terrible happens to you!",
    "This is the stupidest thing ever written!",
    "Get out of here, you worthless piece of garbage!",
    "Nobody likes you, just disappear!",
]

LONG_TEXTS = [
    " ".join(["This is a longer text that simulates real-world content."] * 50),
    " ".join(["The quick brown fox jumps over the lazy dog."] * 100),
]


class ToxiGuardUser(HttpUser):
    """Simulated user for ToxiGuard API load testing."""

    wait_time = between(0.1, 0.5)  # Wait 100-500ms between requests
    weight = 10

    def on_start(self):
        """Called when a simulated user starts."""
        # Warm up with a health check
        self.client.get("/health")

    @task(50)
    def predict_single_normal(self):
        """Test single prediction with normal text (most common case)."""
        text = random.choice(SAMPLE_TEXTS)
        with self.client.post(
            "/predict",
            json={"text": text, "threshold": 0.5},
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    response.success()
                else:
                    response.failure(f"API returned success=false: {data}")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(20)
    def predict_single_toxic(self):
        """Test single prediction with toxic text."""
        text = random.choice(TOXIC_TEXTS)
        with self.client.post(
            "/predict",
            json={"text": text, "threshold": 0.5},
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("success") and data.get("result", {}).get("is_toxic"):
                    response.success()
                elif data.get("success"):
                    # Toxic text not detected - might be okay, just log
                    response.success()
                else:
                    response.failure(f"API returned success=false: {data}")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(15)
    def predict_batch_small(self):
        """Test batch prediction with small batch (5 texts)."""
        texts = random.sample(SAMPLE_TEXTS, min(5, len(SAMPLE_TEXTS)))
        with self.client.post(
            "/predict_batch",
            json={"texts": texts, "threshold": 0.5},
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("success") and len(data.get("results", [])) == len(texts):
                    response.success()
                else:
                    response.failure(f"Batch result mismatch or failure: {data}")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(10)
    def predict_batch_medium(self):
        """Test batch prediction with medium batch (20 texts)."""
        texts = (SAMPLE_TEXTS + TOXIC_TEXTS) * 2
        texts = random.sample(texts, min(20, len(texts)))
        with self.client.post(
            "/predict_batch",
            json={"texts": texts, "threshold": 0.5},
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    response.success()
                else:
                    response.failure(f"Batch failure: {data}")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(3)
    def predict_batch_large(self):
        """Test batch prediction with large batch (50 texts)."""
        texts = (SAMPLE_TEXTS + TOXIC_TEXTS) * 5
        texts = texts[:50]
        with self.client.post(
            "/predict_batch",
            json={"texts": texts, "threshold": 0.5},
            catch_response=True,
            timeout=30,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    response.success()
                else:
                    response.failure(f"Large batch failure: {data}")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(5)
    def predict_long_text(self):
        """Test prediction with long text."""
        text = random.choice(LONG_TEXTS)
        with self.client.post(
            "/predict",
            json={"text": text, "threshold": 0.5},
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    response.success()
                else:
                    response.failure(f"Long text failure: {data}")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(5)
    def health_check(self):
        """Test health endpoint."""
        with self.client.get("/health", catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("status") in ["healthy", "degraded"]:
                    response.success()
                else:
                    response.failure(f"Unexpected health status: {data}")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(2)
    def model_info(self):
        """Test model info endpoint."""
        with self.client.get("/model_info", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 503:
                # Model not loaded - acceptable in some scenarios
                response.success()
            else:
                response.failure(f"Status code: {response.status_code}")


class HighThroughputUser(HttpUser):
    """High-throughput user for stress testing."""

    wait_time = between(0.01, 0.05)  # Very short wait times
    weight = 3

    @task
    def rapid_predictions(self):
        """Rapid-fire single predictions."""
        text = random.choice(SAMPLE_TEXTS)
        self.client.post(
            "/predict",
            json={"text": text},
        )


class BurstUser(HttpUser):
    """User that sends bursts of requests."""

    wait_time = between(1, 3)
    weight = 1

    @task
    def burst_predictions(self):
        """Send a burst of predictions."""
        texts = random.sample(SAMPLE_TEXTS, 10)
        for text in texts:
            self.client.post(
                "/predict",
                json={"text": text},
            )


# Statistics tracking
latency_stats: dict[str, list[float]] = {
    "single": [],
    "batch": [],
}


@events.request.add_listener
def on_request(
    request_type: str,
    name: str,
    response_time: float,
    response_length: int,
    response: Any,
    exception: Exception | None,
    **kwargs,
):
    """Track request statistics."""
    if exception is None and response is not None:
        if name == "/predict":
            latency_stats["single"].append(response_time)
        elif name == "/predict_batch":
            latency_stats["batch"].append(response_time)


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    """Print statistics when test stops."""
    if not isinstance(environment.runner, WorkerRunner):
        print("\n" + "=" * 60)
        print("LOAD TEST SUMMARY")
        print("=" * 60)

        for endpoint, latencies in latency_stats.items():
            if latencies:
                import numpy as np

                latencies = np.array(latencies)
                print(f"\n{endpoint.upper()} Predictions:")
                print(f"  Total requests: {len(latencies)}")
                print(f"  Mean latency: {np.mean(latencies):.2f} ms")
                print(f"  P50 latency: {np.percentile(latencies, 50):.2f} ms")
                print(f"  P95 latency: {np.percentile(latencies, 95):.2f} ms")
                print(f"  P99 latency: {np.percentile(latencies, 99):.2f} ms")
                print(f"  Max latency: {np.max(latencies):.2f} ms")

                # Check if we meet the target
                p95 = np.percentile(latencies, 95)
                if endpoint == "single":
                    target = 50
                    status = "✓" if p95 < target else "✗"
                    print(f"  Target (<{target}ms p95): {status}")

        print("\n" + "=" * 60)
