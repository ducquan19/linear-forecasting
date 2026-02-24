"""Helper utility functions for FPT Forecast."""

import logging
import random
from typing import Optional

import numpy as np


def set_seed(seed: int = 42):
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)

    # Try to set seeds for other libraries if available
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(
    name: str, level: str = "INFO", log_format: Optional[str] = None
) -> logging.Logger:
    """Get configured logger.

    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Custom log format string

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Avoid adding multiple handlers
    if logger.handlers:
        return logger

    # Set level
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)

    # Create formatter
    if log_format is None:
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    formatter = logging.Formatter(log_format)
    console_handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(console_handler)

    return logger


def format_number(num: float, decimals: int = 2) -> str:
    """Format number with thousands separator.

    Args:
        num: Number to format
        decimals: Number of decimal places

    Returns:
        Formatted string
    """
    return f"{num:,.{decimals}f}"


def calculate_percentage_change(
    current: float, previous: float, decimals: int = 2
) -> str:
    """Calculate percentage change.

    Args:
        current: Current value
        previous: Previous value
        decimals: Number of decimal places

    Returns:
        Formatted percentage change string
    """
    if previous == 0:
        return "N/A"

    change = ((current - previous) / abs(previous)) * 100
    sign = "+" if change >= 0 else ""
    return f"{sign}{change:.{decimals}f}%"


def ensure_dir(directory: str):
    """Create directory if it doesn't exist.

    Args:
        directory: Directory path to create
    """
    import os

    os.makedirs(directory, exist_ok=True)
