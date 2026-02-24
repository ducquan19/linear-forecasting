"""Configuration management for FPT Forecast."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


class Config:
    """Configuration manager for FPT Forecast project.

    Loads and manages configuration from YAML files with dot notation access.

    Examples:
        >>> config = Config.from_yaml('configs/config.yaml')
        >>> print(config.data.train_path)
        >>> print(config.model.xgb.n_estimators)
    """

    def __init__(self, config_dict: Dict[str, Any]):
        """Initialize config from dictionary.

        Args:
            config_dict: Configuration dictionary
        """
        self._config = config_dict
        self._make_nested_accessible(config_dict)

    def _make_nested_accessible(self, d: Dict[str, Any], parent: Optional[str] = None):
        """Make nested dictionary accessible via dot notation."""
        for key, value in d.items():
            if isinstance(value, dict):
                nested_config = Config(value)
                setattr(self, key, nested_config)
            else:
                setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value with default.

        Args:
            key: Configuration key (supports dot notation, e.g., 'model.xgb.n_estimators')
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key.split(".")
        value = self._config

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary.

        Returns:
            Configuration as dictionary
        """
        return self._config.copy()

    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> "Config":
        """Load configuration from YAML file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            Config instance

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)

        return cls(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create config from dictionary.

        Args:
            config_dict: Configuration dictionary

        Returns:
            Config instance
        """
        return cls(config_dict)

    def save(self, output_path: Union[str, Path]):
        """Save configuration to YAML file.

        Args:
            output_path: Path to save configuration
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            yaml.dump(self._config, f, default_flow_style=False, sort_keys=False)

    def update(self, key: str, value: Any):
        """Update configuration value.

        Args:
            key: Configuration key (supports dot notation)
            value: New value
        """
        keys = key.split(".")
        d = self._config

        for k in keys[:-1]:
            d = d.setdefault(k, {})

        d[keys[-1]] = value

        # Refresh attributes
        self._make_nested_accessible(self._config)

    def __repr__(self) -> str:
        return f"Config({self._config})"

    def __str__(self) -> str:
        return yaml.dump(self._config, default_flow_style=False, sort_keys=False)


def load_config(config_path: Optional[Union[str, Path]] = None) -> Config:
    """Load configuration from file or use default.

    Args:
        config_path: Path to configuration file. If None, looks for config.yaml
                    in configs/ directory

    Returns:
        Config instance
    """
    if config_path is None:
        # Try to find config in standard location
        possible_paths = [
            Path("configs/config.yaml"),
            Path("../configs/config.yaml"),
            Path("../../configs/config.yaml"),
        ]

        for path in possible_paths:
            if path.exists():
                config_path = path
                break

        if config_path is None:
            raise FileNotFoundError(
                "No config file specified and couldn't find config.yaml in standard locations"
            )

    return Config.from_yaml(config_path)
