"""Technical indicators and price action features for stock data.

This module provides comprehensive technical analysis features organized into classes:
- PriceActionFeatures: OHLC patterns, body, range, shadows, ATR
- VolumeFeatures: Volume analysis, OBV, money flow
- STLFeatures: Seasonal-Trend decomposition
- ReturnFeatures: Returns and momentum
- TrendFeatures: Trend slopes, acceleration, z-scores
- ResidualFeatures: Residual statistics

Example:
    >>> from src.features.technical import TechnicalIndicators
    >>> calculator = TechnicalIndicators(stl_period=20)
    >>> df_with_features = calculator.calculate_all(df)
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from src.utils.helpers import get_logger

logger = get_logger(__name__)


class PriceActionFeatures:
    """Calculate price action features from OHLC data."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all price action features."""
        df = df.copy()

        if not all(c in df.columns for c in ["open", "high", "low", "close"]):
            logger.warning("Missing OHLC columns, filling with zeros")
            return self._fill_zeros(df)

        # Ensure numeric
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)

        # Body and range
        df["body"] = df["close"] - df["open"]
        df["range"] = df["high"] - df["low"]
        df["body_rel"] = df["body"] / (df["range"].abs() + self.eps)

        # Shadows
        df["upper_shadow"] = df["high"] - df[["open", "close"]].max(axis=1)
        df["lower_shadow"] = df[["open", "close"]].min(axis=1) - df["low"]
        df["close_pos"] = (df["close"] - df["low"]) / (df["range"].abs() + self.eps)

        # Gaps
        df["gap_oc"] = df["open"] - df["close"]
        df["gap_prev_close"] = df["open"] - df["close"].shift(1)
        prev_close = df["close"].shift(1)
        df["range_pct"] = df["range"] / (prev_close.abs() + self.eps)

        # True Range and ATR
        tr1 = (df["high"] - df["low"]).abs()
        tr2 = (df["high"] - prev_close).abs()
        tr3 = (df["low"] - prev_close).abs()
        df["true_range"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["atr_14"] = df["true_range"].rolling(14).mean()

        # Parkinson volatility
        ratio_hl = (df["high"] / (df["low"] + self.eps)).clip(lower=self.eps)
        df["park_vol"] = (1.0 / (4.0 * np.log(2.0))) * (np.log(ratio_hl) ** 2)

        # Range expansion
        df["range_ma_10"] = df["range"].rolling(10).mean()
        df["range_expansion"] = (
            df["range"] > 1.5 * (df["range_ma_10"].abs() + self.eps)
        ).astype(float)

        # Lags
        df["body_lag1"] = df["body"].shift(1)
        df["body_lag2"] = df["body"].shift(2)
        df["close_pos_lag1"] = df["close_pos"].shift(1)

        return df

    def _fill_zeros(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.get_feature_names():
            df[col] = 0.0
        return df

    @staticmethod
    def get_feature_names() -> List[str]:
        return [
            "body", "range", "upper_shadow", "lower_shadow", "body_rel",
            "close_pos", "gap_oc", "gap_prev_close", "range_pct",
            "true_range", "atr_14", "park_vol", "range_ma_10",
            "range_expansion", "body_lag1", "body_lag2", "close_pos_lag1"
        ]


class VolumeFeatures:
    """Calculate volume-based features."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all volume features."""
        df = df.copy()

        if "volume" not in df.columns:
            logger.warning("Missing volume column, filling with zeros")
            return self._fill_zeros(df)

        df["volume"] = df["volume"].astype(float)

        # Moving averages
        df["vol_ma_5"] = df["volume"].rolling(5).mean()
        df["vol_ma_20"] = df["volume"].rolling(20).mean()
        df["vol_ratio"] = df["volume"] / (df["vol_ma_20"].abs() + self.eps)

        # Money flow
        df["money_flow"] = df["close"] * df["volume"]
        df["money_flow_5"] = df["money_flow"].rolling(5).mean()

        # Volume z-score
        df["vol_z_20"] = (
            (df["volume"] - df["vol_ma_20"]) / (df["vol_ma_20"].abs() + self.eps)
        )

        # On-Balance Volume
        sign = np.sign(df["close"].diff(1))
        df["obv"] = (sign * df["volume"]).fillna(0).cumsum()
        df["obv_diff_1d"] = df["obv"].diff(1)

        # Lags
        df["vol_ratio_lag1"] = df["vol_ratio"].shift(1)

        return df

    def _fill_zeros(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.get_feature_names():
            df[col] = 0.0
        return df

    @staticmethod
    def get_feature_names() -> List[str]:
        return [
            "volume", "vol_ma_5", "vol_ma_20", "vol_ratio",
            "money_flow", "money_flow_5", "vol_z_20",
            "obv", "vol_ratio_lag1", "obv_diff_1d"
        ]


class STLFeatures:
    """Calculate STL decomposition features."""

    def __init__(self, period: int = 20, robust: bool = True):
        self.period = period
        self.robust = robust

    def calculate(
        self,
        df: pd.DataFrame,
        target_col: str = "close_log"
    ) -> pd.DataFrame:
        """Calculate STL decomposition."""
        df = df.copy()

        if target_col not in df.columns:
            raise ValueError(f"Column '{target_col}' not found")

        # Handle missing values
        series = df[target_col].copy()
        if series.isna().any():
            series = series.fillna(method="ffill").fillna(method="bfill")

        # Fit STL
        stl_result = STL(series.values, period=self.period, robust=self.robust).fit()

        df["trend_stl"] = stl_result.trend
        df["seasonal_stl"] = stl_result.seasonal
        df["resid_stl"] = stl_result.resid

        return df

    @staticmethod
    def get_feature_names() -> List[str]:
        return ["trend_stl", "seasonal_stl", "resid_stl"]


class ReturnFeatures:
    """Calculate return-based features."""

    def calculate(
        self,
        df: pd.DataFrame,
        price_col: str = "close_log"
    ) -> pd.DataFrame:
        """Calculate return features."""
        df = df.copy()

        # Returns
        df["ret_1d"] = df[price_col].diff(1)
        df["ret_5d"] = df[price_col].diff(5)
        df["ret_10d"] = df[price_col].diff(10)

        # Direction
        df["up_1d"] = (df["ret_1d"] > 0).astype(float)
        df["down_1d"] = (df["ret_1d"] < 0).astype(float)

        # Streaks
        df["up_3streak"] = (
            (df["ret_1d"] > 0) &
            (df["ret_1d"].shift(1) > 0) &
            (df["ret_1d"].shift(2) > 0)
        ).astype(float)

        df["down_3streak"] = (
            (df["ret_1d"] < 0) &
            (df["ret_1d"].shift(1) < 0) &
            (df["ret_1d"].shift(2) < 0)
        ).astype(float)

        return df

    @staticmethod
    def get_feature_names() -> List[str]:
        return [
            "ret_1d", "ret_5d", "ret_10d",
            "up_1d", "down_1d", "up_3streak", "down_3streak"
        ]


class TrendFeatures:
    """Calculate trend-based features."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def calculate(
        self,
        df: pd.DataFrame,
        trend_col: str = "trend_stl"
    ) -> pd.DataFrame:
        """Calculate trend features."""
        df = df.copy()

        # Slopes
        df["trend_slope_1"] = df[trend_col].diff(1)
        df["trend_slope_3"] = df[trend_col].diff(3)
        df["trend_slope_7"] = df[trend_col].diff(7)

        # Acceleration
        df["trend_accel_3"] = df["trend_slope_1"] - df["trend_slope_1"].shift(3)

        # Statistics
        df["trend_mean_21"] = df[trend_col].rolling(21).mean()
        df["trend_std_21"] = df[trend_col].rolling(21).std(ddof=0)

        # Z-score
        df["z_trend_21"] = (
            (df[trend_col] - df["trend_mean_21"]) / (df["trend_std_21"] + self.eps)
        )

        return df

    @staticmethod
    def get_feature_names() -> List[str]:
        return [
            "trend_slope_1", "trend_slope_3", "trend_slope_7",
            "trend_accel_3", "trend_mean_21", "trend_std_21", "z_trend_21"
        ]


class ResidualFeatures:
    """Calculate residual statistics."""

    def calculate(
        self,
        df: pd.DataFrame,
        resid_col: str = "resid_stl"
    ) -> pd.DataFrame:
        """Calculate residual features."""
        df = df.copy()

        df["resid_std_10"] = df[resid_col].rolling(10).std(ddof=0)
        df["resid_std_20"] = df[resid_col].rolling(20).std(ddof=0)

        return df

    @staticmethod
    def get_feature_names() -> List[str]:
        return ["resid_std_10", "resid_std_20"]


class TechnicalIndicators:
    """Main orchestrator for all technical indicators.

    Example:
        >>> indicators = TechnicalIndicators(stl_period=20)
        >>> df_features = indicators.calculate_all(df)
        >>> feature_names = indicators.get_all_feature_names()
    """

    def __init__(
        self,
        stl_period: int = 20,
        stl_robust: bool = True,
        eps: float = 1e-6
    ):
        """Initialize technical indicators.

        Args:
            stl_period: Period for STL decomposition
            stl_robust: Use robust STL fitting
            eps: Small value to avoid division by zero
        """
        self.eps = eps

        self.price_action = PriceActionFeatures(eps=eps)
        self.volume = VolumeFeatures(eps=eps)
        self.stl = STLFeatures(period=stl_period, robust=stl_robust)
        self.returns = ReturnFeatures()
        self.trend = TrendFeatures(eps=eps)
        self.residual = ResidualFeatures()

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical features.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with all technical features
        """
        df = df.copy()

        if "close" not in df.columns:
            raise ValueError("DataFrame must have 'close' column")

        df["close"] = df["close"].astype(float)
        df["close_log"] = np.log(df["close"] + 1e-8)

        logger.info("Calculating technical features...")
        df = self.price_action.calculate(df)
        df = self.volume.calculate(df)
        df = self.stl.calculate(df, target_col="close_log")
        df = self.returns.calculate(df, price_col="close_log")
        df = self.trend.calculate(df, trend_col="trend_stl")
        df = self.residual.calculate(df, resid_col="resid_stl")

        logger.info("✅ Technical features complete")
        return df

    @staticmethod
    def get_all_feature_names() -> List[str]:
        """Get all feature names."""
        features = ["close_log", "trend_stl", "seasonal_stl", "resid_stl"]
        features.extend(PriceActionFeatures.get_feature_names())
        features.extend(VolumeFeatures.get_feature_names())
        features.extend(ReturnFeatures.get_feature_names())
        features.extend(TrendFeatures.get_feature_names())
        features.extend(ResidualFeatures.get_feature_names())
        return features


# Legacy compatibility function
def add_stl_ohlcv_features(
    df_raw: pd.DataFrame,
    stl_period: int = 20
) -> pd.DataFrame:
    """Legacy function - use TechnicalIndicators class instead."""
    calculator = TechnicalIndicators(stl_period=stl_period)
    return calculator.calculate_all(df_raw)
