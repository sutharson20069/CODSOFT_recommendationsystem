"""
Configuration management for the movie recommendation system.
"""

import os
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict


@dataclass
class RecommendationConfig:
    """Configuration settings for the recommendation system."""

    # Recommendation settings
    default_top_n: int = 3
    min_similarity_threshold: float = 0.1
    max_top_n: int = 10

    # Data settings
    default_data_file: Optional[str] = None
    cache_enabled: bool = True
    cache_ttl_minutes: int = 60

    # Logging settings
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Performance settings
    enable_parallel_processing: bool = False
    batch_size: int = 100

    # API settings (for future extensions)
    api_rate_limit: int = 100
    api_timeout_seconds: int = 30


class ConfigManager:
    """Manages configuration for the recommendation system."""

    _instance: Optional["ConfigManager"] = None
    _config: RecommendationConfig = RecommendationConfig()

    def __new__(cls) -> "ConfigManager":
        """Singleton pattern implementation."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self) -> None:
        """Load configuration from environment variables."""
        # Recommendation settings
        self._config.default_top_n = int(
            os.getenv("RECOMMENDATION_TOP_N", self._config.default_top_n)
        )
        self._config.min_similarity_threshold = float(
            os.getenv(
                "RECOMMENDATION_MIN_SIMILARITY", self._config.min_similarity_threshold
            )
        )
        self._config.max_top_n = int(
            os.getenv("RECOMMENDATION_MAX_TOP_N", self._config.max_top_n)
        )

        # Data settings
        self._config.default_data_file = os.getenv("RECOMMENDATION_DATA_FILE")
        self._config.cache_enabled = (
            os.getenv("RECOMMENDATION_CACHE_ENABLED", "true").lower() == "true"
        )
        self._config.cache_ttl_minutes = int(
            os.getenv("RECOMMENDATION_CACHE_TTL", self._config.cache_ttl_minutes)
        )

        # Logging settings
        self._config.log_level = os.getenv(
            "RECOMMENDATION_LOG_LEVEL", self._config.log_level
        ).upper()
        self._config.log_format = os.getenv(
            "RECOMMENDATION_LOG_FORMAT", self._config.log_format
        )

        # Performance settings
        self._config.enable_parallel_processing = (
            os.getenv("RECOMMENDATION_PARALLEL", "false").lower() == "true"
        )
        self._config.batch_size = int(
            os.getenv("RECOMMENDATION_BATCH_SIZE", self._config.batch_size)
        )

        # API settings
        self._config.api_rate_limit = int(
            os.getenv("RECOMMENDATION_API_RATE_LIMIT", self._config.api_rate_limit)
        )
        self._config.api_timeout_seconds = int(
            os.getenv("RECOMMENDATION_API_TIMEOUT", self._config.api_timeout_seconds)
        )

        # Validate configuration
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate configuration values."""
        if self._config.default_top_n < 1:
            raise ValueError("default_top_n must be at least 1")

        if self._config.default_top_n > self._config.max_top_n:
            raise ValueError("default_top_n cannot exceed max_top_n")

        if not 0.0 <= self._config.min_similarity_threshold <= 1.0:
            raise ValueError("min_similarity_threshold must be between 0.0 and 1.0")

        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self._config.log_level not in valid_log_levels:
            raise ValueError(f"log_level must be one of: {valid_log_levels}")

        if self._config.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        if self._config.api_rate_limit < 1:
            raise ValueError("api_rate_limit must be at least 1")

        if self._config.api_timeout_seconds < 1:
            raise ValueError("api_timeout_seconds must be at least 1")

    @property
    def config(self) -> RecommendationConfig:
        """Get the current configuration."""
        return self._config

    def update_config(self, **kwargs) -> None:
        """
        Update configuration values.

        Args:
            **kwargs: Configuration values to update.
        """
        for key, value in kwargs.items():
            if hasattr(self._config, key):
                setattr(self._config, key, value)
            else:
                raise ValueError(f"Unknown configuration key: {key}")

        # Validate updated configuration
        self._validate_config()

    def reset_to_defaults(self) -> None:
        """Reset configuration to default values."""
        self._config = RecommendationConfig()
        self._load_config()  # Reload from environment

    def get_config_dict(self) -> Dict[str, Any]:
        """
        Get configuration as a dictionary.

        Returns:
            Dict[str, Any]: Configuration dictionary.
        """
        return asdict(self._config)

    def save_config_to_file(self, file_path: str) -> None:
        """
        Save configuration to a JSON file.

        Args:
            file_path (str): Path to save the configuration.
        """
        import json

        config_dict = self.get_config_dict()

        with open(file_path, "w") as f:
            json.dump(config_dict, f, indent=2)

    def load_config_from_file(self, file_path: str) -> None:
        """
        Load configuration from a JSON file.

        Args:
            file_path (str): Path to the configuration file.
        """
        import json

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Configuration file not found: {file_path}")

        with open(file_path, "r") as f:
            config_dict = json.load(f)

        self.update_config(**config_dict)


# Global configuration instance
config_manager = ConfigManager()


def get_config() -> RecommendationConfig:
    """
    Get the global configuration instance.

    Returns:
        RecommendationConfig: Current configuration.
    """
    return config_manager.config


def update_config(**kwargs) -> None:
    """
    Update the global configuration.

    Args:
        **kwargs: Configuration values to update.
    """
    config_manager.update_config(**kwargs)
