"""Configuration management with environment-based settings."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class ModelConfig(BaseSettings):
    """Model configuration."""

    name: str = "distilbert-base-uncased"
    max_length: int = 256
    num_labels: int = 6
    labels: list[str] = Field(
        default=[
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ]
    )
    dropout: float = 0.3


class TrainingConfig(BaseSettings):
    """Training configuration."""

    batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    fp16: bool = True
    gradient_accumulation_steps: int = 2
    early_stopping_patience: int = 3
    seed: int = 42


class ImbalanceConfig(BaseSettings):
    """Class imbalance handling configuration."""

    strategy: str = "focal_loss"  # class_weights, focal_loss, oversampling
    focal_loss_gamma: float = 2.0
    focal_loss_alpha: float = 0.25
    class_weight_power: float = 0.5


class DataConfig(BaseSettings):
    """Data configuration."""

    train_file: str = "data/processed/train.parquet"
    val_file: str = "data/processed/val.parquet"
    test_file: str = "data/processed/test.parquet"
    text_column: str = "comment_text"
    label_columns: list[str] = Field(
        default=[
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ]
    )
    val_split: float = 0.1
    test_split: float = 0.1
    max_samples: int | None = None


class ONNXConfig(BaseSettings):
    """ONNX optimization configuration."""

    opset_version: int = 14
    optimize: bool = True
    quantize: bool = True
    quantization_type: str = "dynamic"


class InferenceConfig(BaseSettings):
    """Inference configuration."""

    batch_size: int = 32
    max_latency_ms: int = 50
    confidence_threshold: float = 0.5
    num_threads: int = 4


class MLflowConfig(BaseSettings):
    """MLflow configuration."""

    tracking_uri: str = "mlruns"
    experiment_name: str = "toxiguard-experiments"
    registry_uri: str | None = None


class RateLimitConfig(BaseSettings):
    """Rate limiting configuration."""

    requests_per_minute: int = 1000
    burst: int = 100


class APIConfig(BaseSettings):
    """API configuration."""

    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 4
    reload: bool = False
    log_level: str = "info"
    cors_origins: list[str] = Field(default=["*"])
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)


class PrometheusConfig(BaseSettings):
    """Prometheus monitoring configuration."""

    enabled: bool = True
    port: int = 9090


class LoggingConfig(BaseSettings):
    """Logging configuration."""

    level: str = "INFO"
    format: str = "json"
    correlation_id: bool = True


class MonitoringConfig(BaseSettings):
    """Monitoring configuration."""

    prometheus: PrometheusConfig = Field(default_factory=PrometheusConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class CloudRunConfig(BaseSettings):
    """Cloud Run configuration."""

    service_name: str = "toxiguard-api"
    memory: str = "2Gi"
    cpu: str = "2"
    min_instances: int = 1
    max_instances: int = 100
    concurrency: int = 80


class GCPConfig(BaseSettings):
    """GCP configuration."""

    project_id: str = ""
    region: str = "us-central1"
    cloud_run: CloudRunConfig = Field(default_factory=CloudRunConfig)
    container_registry: str = ""
    cloud_storage_bucket: str = "toxiguard-models"


class Settings(BaseSettings):
    """Main settings class combining all configurations."""

    # Environment
    env: str = Field(default="dev", validation_alias="ENV")

    # Sub-configurations
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    imbalance: ImbalanceConfig = Field(default_factory=ImbalanceConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    onnx: ONNXConfig = Field(default_factory=ONNXConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    gcp: GCPConfig = Field(default_factory=GCPConfig)

    # Paths
    base_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent)
    model_dir: Path = Field(default=Path("models"))
    data_dir: Path = Field(default=Path("data"))

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    @classmethod
    def from_yaml(cls, config_path: Path | None = None, env: str | None = None) -> "Settings":
        """Load settings from YAML configuration file."""
        env = env or os.getenv("ENV", "dev")
        base_dir = Path(__file__).parent.parent.parent

        # Load base config
        base_config_path = config_path or base_dir / "configs" / "config.yaml"
        config_data = cls._load_yaml(base_config_path)

        # Load environment-specific config
        env_config_path = base_dir / "configs" / f"config_{env}.yaml"
        if env_config_path.exists():
            env_config = cls._load_yaml(env_config_path)
            config_data = cls._deep_merge(config_data, env_config)

        # Flatten nested configs for pydantic
        settings_dict = {"env": env, "base_dir": base_dir}

        for key, value in config_data.items():
            if isinstance(value, dict):
                # Handle nested configs
                config_class = cls._get_config_class(key)
                if config_class:
                    settings_dict[key] = config_class(**value)
            else:
                settings_dict[key] = value

        return cls(**settings_dict)

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        """Load YAML file."""
        with open(path) as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def _deep_merge(base: dict, override: dict) -> dict:
        """Deep merge two dictionaries."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = Settings._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    @staticmethod
    def _get_config_class(key: str):
        """Get configuration class by key."""
        mapping = {
            "model": ModelConfig,
            "training": TrainingConfig,
            "imbalance": ImbalanceConfig,
            "data": DataConfig,
            "onnx": ONNXConfig,
            "inference": InferenceConfig,
            "mlflow": MLflowConfig,
            "api": APIConfig,
            "monitoring": MonitoringConfig,
            "gcp": GCPConfig,
        }
        return mapping.get(key)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings.from_yaml()


def get_settings_for_env(env: str) -> Settings:
    """Get settings for a specific environment."""
    return Settings.from_yaml(env=env)
