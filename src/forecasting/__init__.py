"""Forecasting package for generating predictions.

This package contains:
- Hybrid forecasting engine (math + ML)
- Uncertainty quantification
- Recursive forecast generation

Example:
    >>> from src.forecasting import (
    ...     HybridForecaster,
    ...     UncertaintyBand
    ... )
"""

from src.forecasting.engine import (
    HybridForecaster,
    build_raw_base_path_hybrid,
)
from src.forecasting.uncertainty import (
    UncertaintyBand,
    build_uncertainty_band,
)

__all__ = [
    # Engine
    "HybridForecaster",
    "build_raw_base_path_hybrid",
    # Uncertainty
    "UncertaintyBand",
    "build_uncertainty_band",
]
