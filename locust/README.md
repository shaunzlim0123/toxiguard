# ToxiGuard Load Testing

This directory contains Locust load testing scripts to validate system stability under load.

## Quick Start

### Running Locally

1. Start the ToxiGuard API:
```bash
docker-compose up api
```

2. Run Locust with Web UI:
```bash
cd locust
locust -f locustfile.py --host http://localhost:8080
```

3. Open http://localhost:8089 in your browser

### Headless Mode

For CI/CD or automated testing:

```bash
# Simulate 100 users with 10 users spawned per second for 5 minutes
locust -f locustfile.py \
    --host http://localhost:8080 \
    --users 100 \
    --spawn-rate 10 \
    --run-time 5m \
    --headless \
    --csv=results/load_test
```

## Test Scenarios

### User Types

1. **ToxiGuardUser** (weight=10): Standard user behavior
   - 50% single normal text predictions
   - 20% single toxic text predictions
   - 15% small batch predictions (5 texts)
   - 10% medium batch predictions (20 texts)
   - 3% large batch predictions (50 texts)
   - 5% long text predictions
   - 5% health checks
   - 2% model info requests

2. **HighThroughputUser** (weight=3): Stress testing
   - Rapid-fire single predictions with minimal wait time

3. **BurstUser** (weight=1): Burst testing
   - Sends bursts of 10 requests at once

### Targets

| Metric | Target | Description |
|--------|--------|-------------|
| P95 Latency (single) | <50ms | 95th percentile for single predictions |
| P99 Latency (single) | <100ms | 99th percentile for single predictions |
| Error Rate | <0.1% | Percentage of failed requests |
| Throughput | >1000 RPS | Requests per second at 100 users |

## Simulating 1M+ Daily Requests

To validate the system can handle 1M+ daily requests:

```bash
# 1M requests / 86400 seconds ≈ 12 RPS average
# Peak load (10x average) = 120 RPS

# Run sustained load test
locust -f locustfile.py \
    --host http://localhost:8080 \
    --users 50 \
    --spawn-rate 5 \
    --run-time 1h \
    --headless \
    --csv=results/sustained_load

# Run peak load test
locust -f locustfile.py \
    --host http://localhost:8080 \
    --users 200 \
    --spawn-rate 20 \
    --run-time 15m \
    --headless \
    --csv=results/peak_load
```

## Results

Results are saved to CSV files:
- `results/load_test_stats.csv`: Overall statistics
- `results/load_test_stats_history.csv`: Time-series data
- `results/load_test_failures.csv`: Failed requests

## Docker Compose

Run load tests using Docker Compose:

```bash
docker-compose --profile loadtest up
```

This starts:
- ToxiGuard API service
- Locust with Web UI at http://localhost:8089
