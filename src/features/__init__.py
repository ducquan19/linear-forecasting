"""Feature engineering modules for FPT stock prediction.

This package provides comprehensive technical analysis and feature engineering:

Technical Indicators (technical.py):
- PriceActionFeatures: OHLC patterns, candlestick analysis
- VolumeFeatures: Volume analysis, OBV, money flow
- STLFeatures: Seasonal-Trend decomposition
- ReturnFeatures: Returns and momentum
- TrendFeatures: Trend analysis and slopes
- ResidualFeatures: Statistical features
- TechnicalIndicators: Main orchestrator

Feature Building (builder.py):
- FeatureBuilder: Main pipeline for feature engineering
- TargetBuilder: Constructs training targets
- build_modeling_df: Convenience function

Example:
    >>> from src.features import FeatureBuilder, build_modeling_df
    >>>
    >>> # Option 1: Use builder class
    >>> builder = FeatureBuilder(stl_period=20, horizon=1)
    >>> df_features = builder.build_features(df)
    >>> df_with_targets = builder.build_targets(df_features)
    >>>
    >>> # Option 2: Use convenience function
    >>> df_feat, df_model, feature_cols = build_modeling_df(
    ...     df_train, stl_period=20, horizon=1
    ... )
"""

from src.features.builder import (
    FeatureBuilder,
    TargetBuilder,
    build_modeling_df,
    get_feature_cols,
)
from src.features.technical import (
    PriceActionFeatures,
    ResidualFeatures,
    ReturnFeatures,
    STLFeatures,
    TechnicalIndicators,
    TrendFeatures,
    VolumeFeatures,
    add_stl_ohlcv_features,
)

__all__ = [
    # Builder classes
    "FeatureBuilder",
    "TargetBuilder",
    "build_modeling_df",
    "get_feature_cols",
    # Technical indicator classes
    "TechnicalIndicators",
    "PriceActionFeatures",
    "VolumeFeatures",
    "STLFeatures",
    "ReturnFeatures",
    "TrendFeatures",
    "ResidualFeatures",
    # Legacy functions
    "add_stl_ohlcv_features",
]
