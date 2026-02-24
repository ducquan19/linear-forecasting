"""Forecasting engine for generating price predictions.

This module implements the hybrid forecasting approach:
1. Mathematical backbone (linear trend on log-prices)
2. XGBoost residual predictions
3. Recursive feature generation
4. Final forecast = math_trend + xgb_residual

The engine handles the complexity of:
- Extending the dataframe recursively
- Recalculating features at each step
- Combining mathematical and ML forecasts
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.features.technical import add_stl_ohlcv_features
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class HybridForecaster:
    """Hybrid forecaster combining math backbone and XGBoost residuals.

    The forecasting process:
    1. Fit linear trend on historical log-prices
    2. For each future step:
       a. Add new row to dataframe
       b. Recalculate all features
       c. Get XGBoost residual prediction
       d. Combine: return = math_trend + xgb_residual
       e. Update price

    This recursive approach ensures features are properly calculated
    at each step using the growing forecast history.

    Example:
        >>> forecaster = HybridForecaster(
        ...     xgb=trained_xgb,
        ...     scaler=fitted_scaler,
        ...     feature_cols=features
        ... )
        >>>
        >>> prices, rets = forecaster.forecast(
        ...     df_hist=historical_data,
        ...     total_days=100,
        ...     stl_period=20
        ... )
    """

    def __init__(
        self,
        xgb: XGBRegressor,
        scaler: StandardScaler,
        feature_cols: List[str],
    ):
        """Initialize hybrid forecaster.

        Args:
            xgb: Trained XGBoost residual model
            scaler: Fitted feature scaler
            feature_cols: List of feature column names
        """
        self.xgb = xgb
        self.scaler = scaler
        self.feature_cols = feature_cols

    def forecast(
        self,
        df_hist: pd.DataFrame,
        total_days: int,
        stl_period: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate hybrid forecast for specified number of days.

        Args:
            df_hist: Historical OHLCV data
            total_days: Number of days to forecast
            stl_period: STL period for feature calculation

        Returns:
            Tuple of:
            - prices: Forecasted prices (total_days,)
            - returns: Forecasted log-returns (total_days,)
        """
        logger.info(f"Generating {total_days}-day hybrid forecast...")

        # Prepare state (will be extended recursively)
        df_state = self._prepare_state(df_hist)

        # Fit mathematical backbone
        math_rets_forecast = self._fit_math_backbone(df_state, total_days)

        # Forecast recursively
        prices, returns = self._forecast_recursive(
            df_state=df_state,
            total_days=total_days,
            math_rets_forecast=math_rets_forecast,
            stl_period=stl_period,
        )

        logger.info(f"✅ Forecast complete: {len(prices)} days")

        return prices, returns

    def _prepare_state(self, df_hist: pd.DataFrame) -> pd.DataFrame:
        """Prepare initial state from historical data."""
        df_state = df_hist.sort_values("time").reset_index(drop=True).copy()
        df_state["close"] = df_state["close"].astype(float)
        df_state["close_log"] = np.log(df_state["close"] + 1e-8)
        return df_state

    def _fit_math_backbone(
        self,
        df_state: pd.DataFrame,
        total_days: int,
    ) -> np.ndarray:
        """Fit linear trend and compute forecast returns.

        The math backbone provides a simple but stable baseline
        by fitting a linear trend on log-prices.
        """
        N_hist = len(df_state)

        # Fit on historical data
        time_idx_hist = np.arange(N_hist).reshape(-1, 1)
        y_log_hist = df_state["close_log"].values.reshape(-1, 1)

        lr_trend = LinearRegression()
        lr_trend.fit(time_idx_hist, y_log_hist)

        logger.info(
            f"Math backbone: slope={lr_trend.coef_[0][0]:.6f}, "
            f"intercept={lr_trend.intercept_[0]:.6f}"
        )

        # Extend trend to future
        total_len = N_hist + total_days
        time_idx_full = np.arange(total_len).reshape(-1, 1)
        trend_log_full = lr_trend.predict(time_idx_full).flatten()

        # Compute forecast returns
        math_rets_forecast = np.zeros(total_days, dtype=float)
        for k in range(total_days):
            base_idx = N_hist - 1 + k
            if base_idx + 1 < len(trend_log_full):
                math_rets_forecast[k] = (
                    trend_log_full[base_idx + 1] - trend_log_full[base_idx]
                )
            else:
                # Fallback: use last computed return
                math_rets_forecast[k] = (
                    math_rets_forecast[k - 1] if k > 0 else 0.0
                )

        return math_rets_forecast

    def _forecast_recursive(
        self,
        df_state: pd.DataFrame,
        total_days: int,
        math_rets_forecast: np.ndarray,
        stl_period: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Recursively generate forecast."""
        raw_prices: List[float] = []
        raw_rets: List[float] = []

        for step_idx in range(total_days):
            if step_idx % 20 == 0:
                logger.info(f"Forecasting day {step_idx + 1}/{total_days}...")

            # Get current state
            last_close = df_state["close"].iloc[-1]
            last_time = df_state["time"].iloc[-1]

            # Create new row (placeholder values)
            new_row = self._create_new_row(df_state, last_time, last_close)

            # Extend state
            df_state = pd.concat(
                [df_state, pd.DataFrame([new_row])],
                ignore_index=True
            )
            df_state["close"] = df_state["close"].astype(float)
            df_state["close_log"] = np.log(df_state["close"] + 1e-8)

            # Recalculate features
            df_state_feat = add_stl_ohlcv_features(df_state, stl_period=stl_period)

            # Extract features for last row
            feat_vals = self._extract_features(df_state_feat.iloc[-1])

            # Get XGBoost prediction
            X_last = np.array(feat_vals, dtype=np.float32).reshape(1, -1)
            X_last_s = self.scaler.transform(X_last)
            resid_pred = float(self.xgb.predict(X_last_s)[0])

            # Combine math + residual
            math_ret = float(math_rets_forecast[step_idx])
            final_ret = math_ret + resid_pred

            # Update price
            next_price = self._update_price(df_state, final_ret)

            # Store results
            raw_prices.append(next_price)
            raw_rets.append(final_ret)

        return np.array(raw_prices, dtype=float), np.array(raw_rets, dtype=float)

    def _create_new_row(
        self,
        df_state: pd.DataFrame,
        last_time: pd.Timestamp,
        last_close: float,
    ) -> dict:
        """Create new row with placeholder values."""
        new_row = {
            "time": last_time + BDay(1),
            "close": last_close,
        }

        # Add volume if exists
        if "volume" in df_state.columns:
            new_row["volume"] = df_state["volume"].iloc[-1]

        # Add OHLC if exists
        if all(c in df_state.columns for c in ["open", "high", "low"]):
            new_row["open"] = last_close
            new_row["high"] = last_close
            new_row["low"] = last_close

        return new_row

    def _extract_features(self, last_row: pd.Series) -> List[float]:
        """Extract feature values from row, filling NaN with 0."""
        feat_vals = []
        for col in self.feature_cols:
            v = last_row.get(col, np.nan)
            if pd.isna(v):
                v = 0.0
            feat_vals.append(v)
        return feat_vals

    def _update_price(
        self,
        df_state: pd.DataFrame,
        final_ret: float,
    ) -> float:
        """Update price in state based on forecasted return."""
        last_log = df_state["close_log"].iloc[-2]
        next_log = last_log + final_ret
        next_price = float(np.exp(next_log))

        # Update last row
        last_idx = df_state.index[-1]
        df_state.at[last_idx, "close"] = next_price
        df_state.at[last_idx, "close_log"] = np.log(next_price + 1e-8)

        # Update OHLC if exists
        if all(c in df_state.columns for c in ["open", "high", "low"]):
            df_state.at[last_idx, "open"] = next_price
            df_state.at[last_idx, "high"] = next_price
            df_state.at[last_idx, "low"] = next_price

        return next_price


# Legacy compatibility function
def build_raw_base_path_hybrid(
    df_hist: pd.DataFrame,
    xgb: XGBRegressor,
    scaler_X: StandardScaler,
    feature_cols: List[str],
    total_days: int,
    stl_period: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Legacy function for hybrid forecasting.

    This wraps the HybridForecaster class for backward compatibility.
    """
    forecaster = HybridForecaster(xgb, scaler_X, feature_cols)
    return forecaster.forecast(df_hist, total_days, stl_period)
