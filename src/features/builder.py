"""Feature engineering pipeline for FPT stock forecasting.

This module provides:
- FeatureBuilder: Main class for feature engineering
- TargetBuilder: Constructs training targets (future returns, math backbone, residuals)
- build_modeling_df: Convenience function for complete modeling pipeline

Example:
    >>> from src.features.builder import FeatureBuilder
    >>> builder = FeatureBuilder(stl_period=20, horizon=1)
    >>> df_features = builder.build_features(df)
    >>> df_with_targets = builder.build_targets(df_features)
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features.technical import TechnicalIndicators
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class TargetBuilder:
    """Build training targets for supervised learning.

    Creates three types of targets:
    1. future_ret: Actual future return (log price change)
    2. math_ret: Mathematical trend forecast (linear)
    3. resid_ret: Residual to learn (future_ret - math_ret)

    The hybrid model learns to predict resid_ret, then combines it
    with math_ret to get the final forecast.
    """

    def __init__(self, horizon: int = 1):
        """Initialize target builder.

        Args:
            horizon: Number of periods ahead to forecast
        """
        self.horizon = horizon

    def build_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all target variables.

        Args:
            df: DataFrame with features (must have 'close_log')

        Returns:
            DataFrame with added target columns
        """
        df = df.copy()

        if "close_log" not in df.columns:
            raise ValueError("DataFrame must have 'close_log' column")

        # 1. Future return (actual target)
        df = self._add_future_return(df)

        # 2. Mathematical backbone (linear trend forecast)
        df = self._add_math_return(df)

        # 3. Residual target (what ML model learns)
        df = self._add_residual_return(df)

        logger.info(
            f"Built targets with horizon={self.horizon}: "
            f"future_ret, math_ret, resid_ret"
        )

        return df

    def _add_future_return(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add future return target."""
        df["time_future"] = df["time"].shift(-self.horizon)
        df["close_log_future"] = df["close_log"].shift(-self.horizon)
        df["future_ret"] = df["close_log_future"] - df["close_log"]
        return df

    def _add_math_return(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add mathematical backbone forecast.

        Fits a linear trend on log prices, then forecasts horizon steps ahead.
        This provides a simple trend-following baseline.
        """
        # Fit linear regression on time index vs log price
        time_idx = np.arange(len(df)).reshape(-1, 1)
        y_log = df["close_log"].values.reshape(-1, 1)

        lr = LinearRegression()
        lr.fit(time_idx, y_log)

        # Predict trend for all points
        trend_log = lr.predict(time_idx).flatten()

        df["trend_log"] = trend_log
        df["trend_log_future"] = df["trend_log"].shift(-self.horizon)
        df["math_ret"] = df["trend_log_future"] - df["trend_log"]

        logger.info(
            f"Math backbone: slope={lr.coef_[0][0]:.6f}, "
            f"intercept={lr.intercept_[0]:.6f}"
        )

        return df

    def _add_residual_return(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add residual return (target for ML model).

        resid_ret = future_ret - math_ret

        This is what the XGBoost model learns to predict.
        """
        df["resid_ret"] = df["future_ret"] - df["math_ret"]
        return df

    @staticmethod
    def get_target_columns() -> List[str]:
        """Get list of target column names."""
        return [
            "time_future", "close_log_future", "future_ret",
            "trend_log", "trend_log_future", "math_ret", "resid_ret"
        ]


class FeatureBuilder:
    """Main feature engineering pipeline.

    Orchestrates feature calculation and target construction.

    Example:
        >>> builder = FeatureBuilder(stl_period=20, horizon=1)
        >>>
        >>> # Just features
        >>> df_features = builder.build_features(df_train)
        >>>
        >>> # Features + targets
        >>> df_with_targets = builder.build_targets(df_features)
        >>>
        >>> # Get feature names for modeling
        >>> feature_cols = builder.get_modeling_features()
    """

    def __init__(
        self,
        stl_period: int = 20,
        horizon: int = 1,
        eps: float = 1e-6
    ):
        """Initialize feature builder.

        Args:
            stl_period: Period for STL decomposition
            horizon: Forecast horizon for targets
            eps: Small epsilon for numerical stability
        """
        self.stl_period = stl_period
        self.horizon = horizon
        self.eps = eps

        self.technical_indicators = TechnicalIndicators(
            stl_period=stl_period,
            eps=eps
        )
        self.target_builder = TargetBuilder(horizon=horizon)

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all features (without targets).

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with all technical features
        """
        df = df.copy()
        df = df.sort_values("time").reset_index(drop=True)

        logger.info("Building features...")
        df = self.technical_indicators.calculate_all(df)

        return df

    def build_targets(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """Build target variables for training.

        Args:
            df_features: DataFrame with features

        Returns:
            DataFrame with features and targets
        """
        logger.info("Building targets...")
        return self.target_builder.build_targets(df_features)

    def build_features_and_targets(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """Build features and targets in one call.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with features and targets
        """
        df = self.build_features(df)
        df = self.build_targets(df)
        return df

    def get_modeling_features(self) -> List[str]:
        """Get list of feature names to use in modeling.

        Returns subset of all features that are most predictive.
        """
        # Core features used in original implementation
        return [
            "close_log",
            "ret_1d",
            "ret_5d",
            "ret_10d",
            "up_1d",
            "down_1d",
            "up_3streak",
            "down_3streak",
            "trend_stl",
            "trend_slope_1",
            "trend_slope_3",
            "trend_slope_7",
            "trend_accel_3",
            "trend_mean_21",
            "trend_std_21",
            "resid_std_10",
            "resid_std_20",
            "z_trend_21",
            "body",
            "range",
            "upper_shadow",
            "lower_shadow",
            "body_rel",
            "close_pos",
            "gap_oc",
            "gap_prev_close",
            "range_pct",
            "range_ma_10",
            "range_expansion",
            "body_lag1",
            "body_lag2",
            "close_pos_lag1",
            "true_range",
            "atr_14",
            "park_vol",
            "volume",
            "vol_ma_5",
            "vol_ma_20",
            "vol_ratio",
            "vol_ratio_lag1",
            "money_flow",
            "money_flow_5",
            "vol_z_20",
            "obv",
            "obv_diff_1d",
        ]

    def get_all_feature_names(self) -> List[str]:
        """Get all available feature names."""
        return self.technical_indicators.get_all_feature_names()


def build_modeling_df(
    df_slice: pd.DataFrame,
    stl_period: int,
    horizon: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Build complete modeling dataframe with features and targets.

    This is a convenience function that:
    1. Builds all features
    2. Builds all targets
    3. Drops rows with missing values
    4. Returns clean modeling dataframe

    Args:
        df_slice: Input DataFrame with OHLCV data
        stl_period: Period for STL decomposition
        horizon: Forecast horizon

    Returns:
        Tuple of:
        - df_feat: Full dataframe with all features and targets
        - df_model: Clean modeling dataframe (no missing values)
        - feature_cols: List of feature column names to use

    Example:
        >>> df_feat, df_model, features = build_modeling_df(
        ...     df_train,
        ...     stl_period=20,
        ...     horizon=1
        ... )
        >>>
        >>> # df_feat has all rows (with some NaN from rolling windows)
        >>> # df_model is clean and ready for modeling
        >>> # features is the list of columns to use as X
        >>>
        >>> X = df_model[features]
        >>> y = df_model['resid_ret']
    """
    # Initialize builder
    builder = FeatureBuilder(stl_period=stl_period, horizon=horizon)

    # Sort by time
    df_slice = df_slice.sort_values("time").reset_index(drop=True)

    # Build features and targets
    logger.info("Building features and targets...")
    df_feat = builder.build_features_and_targets(df_slice)

    # Get feature columns
    feature_cols = builder.get_modeling_features()

    # Create modeling dataframe (drop missing values)
    required_cols = feature_cols + ["future_ret", "math_ret", "resid_ret", "time_future"]
    df_model = df_feat.dropna(subset=required_cols).reset_index(drop=True)

    logger.info(
        f"Modeling DF: {df_model.shape[0]} rows × {df_model.shape[1]} cols "
        f"(from {df_feat.shape[0]} original rows)"
    )

    return df_feat, df_model, feature_cols


def get_feature_cols() -> List[str]:
    """Legacy function for backward compatibility.

    Returns the same feature list as original implementation.
    """
    builder = FeatureBuilder()
    return builder.get_modeling_features()
