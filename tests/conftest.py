"""Pytest configuration and fixtures."""

import os
import sys
from pathlib import Path

import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def sample_texts():
    """Sample texts for testing."""
    return [
        "This is a normal comment about the weather.",
        "Great job on this project!",
        "I hate this so much!",
        "You're such an idiot!",
        "The movie was okay.",
    ]


@pytest.fixture(scope="session")
def toxic_texts():
    """Toxic texts for testing."""
    return [
        "You're a complete moron!",
        "I hope something terrible happens to you!",
        "This is the stupidest thing ever!",
    ]


@pytest.fixture(scope="session")
def normal_texts():
    """Normal (non-toxic) texts for testing."""
    return [
        "This is a great article.",
        "I learned a lot from this tutorial.",
        "The customer service was excellent.",
    ]


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def temp_model_dir(tmp_path):
    """Create temporary model directory."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir


@pytest.fixture
def env_vars():
    """Set up test environment variables."""
    original_env = os.environ.copy()

    os.environ["ENV"] = "test"
    os.environ["LOG_LEVEL"] = "DEBUG"

    yield

    os.environ.clear()
    os.environ.update(original_env)
