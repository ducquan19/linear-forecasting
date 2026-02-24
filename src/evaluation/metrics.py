"""Evaluation metrics for forecasting.

This module provides:
1. Standard metrics (MSE, MAE, RMSE)
2. Weighted metrics for different horizons
3. Pricing parameter evaluation via CV
4. Random search for optimal pricing parameters
"""

import random
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.structures import CutoffModel, PricingParams
from src.models.pricing import apply_pricing_on_raw_path, sample_pricing_params
from src.utils.helpers import get_logger

logger = get_logger(__name__)


def mse_at_horizon(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon: int,
) -> float:
    """Calculate MSE up to specified horizon.

    Args:
        y_true: True values
        y_pred: Predicted values
        horizon: Number of steps to evaluate

    Returns:
        MSE for first horizon steps
    """
    n = min(horizon, len(y_true), len(y_pred))
    return mean_squared_error(y_true[:n], y_pred[:n])


def weighted_horizon_mse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_50: int = 50,
    horizon_100: int = 100,
    weight_50: float = 0.5,
    weight_100: float = 0.5,
) -> float:
    """Calculate weighted MSE across different horizons.

    This metric gives more importance to near-term accuracy
    while still considering long-term performance.

    Args:
        y_true: True values
        y_pred: Predicted values
        horizon_50: Short-term horizon
        horizon_100: Long-term horizon
        weight_50: Weight for short-term MSE
        weight_100: Weight for long-term MSE

    Returns:
        Weighted MSE
    """
    mse_50 = mse_at_horizon(y_true, y_pred, horizon_50)
    mse_100 = mse_at_horizon(y_true, y_pred, horizon_100)

    return weight_50 * mse_50 + weight_100 * mse_100


class PricingEvaluator:
    """Evaluate pricing parameters using cross-validation.

    The evaluator:
    1. Takes pricing parameters
    2. Applies them to raw forecasts from each cutoff
    3. Compares adjusted forecasts to actual prices
    4. Returns average metric across cutoffs

    Example:
        >>> evaluator = PricingEvaluator(
        ...     cutoff_models=models,
        ...     df_train=df_train,
        ...     horizon=100
        ... )
        >>>
        >>> score = evaluator.evaluate(pricing_params)
        >>> print(f"CV Metric: {score:.4f}")
    """

    def __init__(
        self,
        cutoff_models: List[CutoffModel],
        df_train: pd.DataFrame,
        horizon: int,
    ):
        """Initialize pricing evaluator.

        Args:
            cutoff_models: List of models trained at different cutoffs
            df_train: Full training dataframe
            horizon: Evaluation horizon
        """
        self.cutoff_models = cutoff_models
        self.df_train = df_train
        self.horizon = horizon

    def evaluate(self, pricing: PricingParams) -> float:
        """Evaluate pricing parameters.

        Args:
            pricing: Pricing parameters to evaluate

        Returns:
            Average metric across cutoffs (lower is better)
        """
        metrics = []

        for cm in self.cutoff_models:
            # Get actual future prices
            df_future = (
                self.df_train[self.df_train["time"] > cm.cutoff_time]
                .copy()
                .reset_index(drop=True)
            )

            if df_future.empty:
                continue

            close_true = df_future["close"].values.astype(float)
            n_eval = min(self.horizon, len(close_true))

            if n_eval <= 5:
                continue

            # Apply pricing to raw returns
            hist_close = cm.df_hist["close"].values.astype(float)

            prices_pred = apply_pricing_on_raw_path(
                hist_close=hist_close,
                df_feat_hist=cm.df_feat,
                raw_rets=cm.raw_base_rets_cv[:n_eval],
                pricing=pricing,
            )

            # Calculate weighted metric
            metric = weighted_horizon_mse(
                y_true=close_true,
                y_pred=prices_pred,
                horizon_50=min(50, n_eval),
                horizon_100=n_eval,
                weight_50=0.5,
                weight_100=0.5,
            )

            metrics.append(metric)

        if not metrics:
            return np.inf

        return float(np.mean(metrics))


class RandomSearchOptimizer:
    """Random search optimizer for pricing parameters.

    Performs random search over pricing parameter space to find
    the best parameters according to CV metric.

    Example:
        >>> optimizer = RandomSearchOptimizer(
        ...     evaluator=evaluator,
        ...     n_trials=120
        ... )
        >>>
        >>> best_params = optimizer.optimize()
        >>> print(f"Best params: {best_params}")
    """

    def __init__(
        self,
        evaluator: PricingEvaluator,
        n_trials: int = 120,
        seed: int = 98,
    ):
        """Initialize optimizer.

        Args:
            evaluator: Pricing evaluator
            n_trials: Number of random trials
            seed: Random seed
        """
        self.evaluator = evaluator
        self.n_trials = n_trials
        random.seed(seed)

    def optimize(self) -> PricingParams:
        """Run random search optimization.

        Returns:
            Best pricing parameters found
        """
        best_params: Optional[PricingParams] = None
        best_score = np.inf

        logger.info(f"Starting random search ({self.n_trials} trials)...")

        for trial in range(1, self.n_trials + 1):
            # Sample random parameters
            params = sample_pricing_params()

            # Evaluate
            score = self.evaluator.evaluate(params)

            logger.info(
                f"[Trial {trial:3d}/{self.n_trials}] " f"Metric={score:.4f} | {params}"
            )

            # Update best
            if score < best_score:
                best_score = score
                best_params = params
                logger.info(f"  ✨ New best! Metric={best_score:.4f}")

        logger.info(f"\n{'='*60}")
        logger.info("BEST PRICING PARAMS (Hybrid + Regime)")
        logger.info(f"{'='*60}")
        logger.info(f"{best_params}")
        logger.info(f"CV Metric: {best_score:.4f}")
        logger.info(f"{'='*60}\n")

        return best_params


# Legacy compatibility functions
def cv_mse_for_pricing(
    models: List[CutoffModel],
    df_train: pd.DataFrame,
    horizon: int,
    pricing: PricingParams,
) -> float:
    """Legacy function for evaluating pricing params."""
    evaluator = PricingEvaluator(models, df_train, horizon)
    return evaluator.evaluate(pricing)


def random_search_pricing(
    cutoff_models: List[CutoffModel],
    df_train: pd.DataFrame,
    horizon: int,
    n_trials: int,
) -> PricingParams:
    """Legacy function for random search."""
    evaluator = PricingEvaluator(cutoff_models, df_train, horizon)
    optimizer = RandomSearchOptimizer(evaluator, n_trials)
    return optimizer.optimize()


class PricingOptimizer:
    """Convenience wrapper for pricing parameter optimization.

    Combines PricingEvaluator and RandomSearchOptimizer for easy use.
    """

    def __init__(
        self,
        cutoff_models: List[CutoffModel],
        df_train: pd.DataFrame,
        horizon: int,
    ):
        """Initialize optimizer.

        Args:
            cutoff_models: List of models trained at different cutoffs
            df_train: Full training dataframe
            horizon: Evaluation horizon
        """
        self.evaluator = PricingEvaluator(cutoff_models, df_train, horizon)

    def random_search(self, n_trials: int = 120, seed: int = 98) -> PricingParams:
        """Run random search optimization.

        Args:
            n_trials: Number of random trials
            seed: Random seed

        Returns:
            Best pricing parameters found
        """
        optimizer = RandomSearchOptimizer(self.evaluator, n_trials, seed)
        return optimizer.optimize()
