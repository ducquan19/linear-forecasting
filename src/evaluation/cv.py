"""Time-series cross-validation for model evaluation.

This module implements time-series CV with multiple cutoff dates
to evaluate pricing layer parameters and overall model performance.

The CV strategy:
1. Select cutoff dates (end of quarters: Mar, Jun, Sep, Dec)
2. For each cutoff:
   - Train model on data ≤ cutoff
   - Generate forecast for next H days
   - Evaluate against actual prices
3. Average metrics across cutoffs
"""

from typing import List, Optional

import pandas as pd
from pandas.tseries.offsets import BDay

from src.models.structures import CutoffModel, PricingParams
from src.models.residual import train_xgb_on_dfmodel
from src.features.builder import build_modeling_df
from src.forecasting.engine import build_raw_base_path_hybrid
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class TimeSeriesCV:
    """Time-series cross-validation with multiple cutoffs.

    Example:
        >>> cv = TimeSeriesCV(
        ...     start_year=2020,
        ...     end_year=2024,
        ...     cutoff_months=[3, 6, 9, 12],
        ...     horizon=100
        ... )
        >>>
        >>> cutoffs = cv.get_cutoffs(df_train)
        >>> models = cv.build_cutoff_models(df_train, cutoffs)
    """

    def __init__(
        self,
        start_year: int,
        end_year: int,
        cutoff_months: List[int],
        horizon: int,
    ):
        """Initialize CV.

        Args:
            start_year: Start year for cutoffs
            end_year: End year for cutoffs
            cutoff_months: Months for cutoffs (e.g., [3, 6, 9, 12])
            horizon: Forecast horizon in days
        """
        self.start_year = start_year
        self.end_year = end_year
        self.cutoff_months = cutoff_months
        self.horizon = horizon

    def get_cutoffs(self, df_train: pd.DataFrame) -> List[pd.Timestamp]:
        """Get valid cutoff dates from training data.

        A cutoff is valid if:
        - It's the last date in one of the cutoff months
        - cutoff + horizon days still falls within training data

        Args:
            df_train: Training dataframe with 'time' column

        Returns:
            List of cutoff timestamps
        """
        df = df_train.sort_values("time").reset_index(drop=True)
        last_date = df["time"].max()
        cutoffs: List[pd.Timestamp] = []

        for year in range(self.start_year, self.end_year + 1):
            df_year = df[df["time"].dt.year == year]
            if df_year.empty:
                continue

            for month in self.cutoff_months:
                df_month = df_year[df_year["time"].dt.month == month]
                if df_month.empty:
                    continue

                # Get last date in this month
                candidate = df_month["time"].max()

                # Check if we have enough future data
                if candidate + BDay(self.horizon) <= last_date:
                    cutoffs.append(candidate)

        cutoffs = sorted(list(set(cutoffs)))

        logger.info(f"Found {len(cutoffs)} valid cutoffs:")
        for c in cutoffs:
            logger.info(f"  - {c.date()}")

        return cutoffs

    def build_cutoff_models(
        self,
        df_train: pd.DataFrame,
        cutoffs: List[pd.Timestamp],
        stl_period: int = 20,
        model_horizon: int = 1,
    ) -> List[CutoffModel]:
        """Build models for each cutoff.

        For each cutoff:
        1. Train XGBoost on data ≤ cutoff
        2. Generate hybrid forecast for CV horizon
        3. Store in CutoffModel

        Args:
            df_train: Full training data
            cutoffs: List of cutoff dates
            stl_period: STL period for features
            model_horizon: Model training horizon

        Returns:
            List of CutoffModel objects
        """
        models: List[CutoffModel] = []

        for i, cutoff in enumerate(cutoffs, 1):
            logger.info(f"\n[CV {i}/{len(cutoffs)}] Cutoff: {cutoff.date()}")

            # Get historical data up to cutoff
            df_hist = df_train[df_train["time"] <= cutoff].copy()
            df_hist = df_hist.reset_index(drop=True)

            # Need enough data to train
            if len(df_hist) < 250:
                logger.warning(f"Skipping {cutoff.date()}: insufficient data")
                continue

            # Build features and train model
            df_feat, df_model, feature_cols = build_modeling_df(
                df_hist,
                stl_period=stl_period,
                horizon=model_horizon,
            )

            if len(df_model) < 200:
                logger.warning(f"Skipping {cutoff.date()}: insufficient modeling samples")
                continue

            # Train XGBoost
            xgb, scaler_X, _, _ = train_xgb_on_dfmodel(df_model, feature_cols)

            # Generate hybrid forecast for CV
            raw_prices_cv, raw_rets_cv = build_raw_base_path_hybrid(
                df_hist=df_hist,
                xgb=xgb,
                scaler_X=scaler_X,
                feature_cols=feature_cols,
                total_days=self.horizon,
                stl_period=stl_period,
            )

            # Store model
            models.append(
                CutoffModel(
                    cutoff_time=cutoff,
                    xgb=xgb,
                    scaler_X=scaler_X,
                    feature_cols=feature_cols,
                    df_hist=df_hist,
                    df_feat=df_feat,
                    raw_base_prices_cv=raw_prices_cv,
                    raw_base_rets_cv=raw_rets_cv,
                )
            )

        logger.info(f"\n✅ Built {len(models)} cutoff models")

        return models


# Legacy compatibility functions
def build_cv_cutoffs(
    df_train: pd.DataFrame,
    start_year: int,
    end_year: int,
    horizon_days: int,
    cutoff_months: List[int] = [3, 6, 9, 12],
) -> List[pd.Timestamp]:
    """Legacy function for building CV cutoffs."""
    cv = TimeSeriesCV(
        start_year=start_year,
        end_year=end_year,
        cutoff_months=cutoff_months,
        horizon=horizon_days,
    )
    return cv.get_cutoffs(df_train)


def build_cutoff_models(
    df_train: pd.DataFrame,
    cv_cutoffs: List[pd.Timestamp],
    stl_period: int,
    horizon: int,
) -> List[CutoffModel]:
    """Legacy function for building cutoff models."""
    cv = TimeSeriesCV(
        start_year=2020,  # Dummy, not used
        end_year=2024,
        cutoff_months=[3, 6, 9, 12],
        horizon=100,  # Will use cv_cutoffs directly
    )
    return cv.build_cutoff_models(
        df_train=df_train,
        cutoffs=cv_cutoffs,
        stl_period=stl_period,
        model_horizon=horizon,
    )
