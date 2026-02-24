"""Uncertainty quantification for forecasts.

This module provides analytical uncertainty bands based on
the random walk assumption with residual volatility.

The uncertainty grows with √t (square root of time), which is
consistent with random walk behavior in financial time series.
"""

from typing import Tuple

import numpy as np

from src.utils.helpers import get_logger

logger = get_logger(__name__)


class UncertaintyBand:
    """Calculate analytical uncertainty bands for forecasts.

    The bands are based on random walk theory:
    - σ(t) = σ_residual * √t
    - Bands at ±z * σ(t)

    Where:
    - σ_residual: Historical residual standard deviation
    - z: Z-score for confidence level (e.g., 1.28 for 90%)
    - t: Time steps ahead

    Example:
        >>> band = UncertaintyBand(z_score=1.28)  # 90% confidence
        >>> center, lower, upper = band.calculate(
        ...     base_path=forecasted_prices,
        ...     resid_std=0.015,
        ...     resid_mean=0.0
        ... )
    """

    def __init__(self, z_score: float = 1.28155):
        """Initialize uncertainty band calculator.

        Args:
            z_score: Z-score for confidence interval
                    1.28 ≈ 90% CI
                    1.645 ≈ 95% CI
                    1.96 ≈ 95% CI (two-tailed)
                    2.576 ≈ 99% CI
        """
        self.z_score = z_score

    def calculate(
        self,
        base_path: np.ndarray,
        resid_std: float,
        resid_mean: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate uncertainty bands.

        Args:
            base_path: Base forecast prices (H,)
            resid_std: Standard deviation of residuals
            resid_mean: Mean of residuals (for bias correction)

        Returns:
            Tuple of:
            - center: Center forecast (H,)
            - lower: Lower band (H,)
            - upper: Upper band (H,)
        """
        H = len(base_path)
        steps = np.arange(1, H + 1, dtype=float)

        # Convert to log space
        base_log = np.log(base_path + 1e-8)

        # Random walk uncertainty: σ(t) = σ * √t
        sigma_h = resid_std * np.sqrt(steps)

        # Confidence bands in log space
        lower_log = base_log - self.z_score * sigma_h
        upper_log = base_log + self.z_score * sigma_h

        # Center (can add bias correction if needed)
        # For now, we ignore residual mean drift
        center_log = base_log + resid_mean * steps * 0.0

        # Convert back to price space
        lower = np.exp(lower_log)
        upper = np.exp(upper_log)
        center = np.exp(center_log)

        logger.info(
            f"Uncertainty bands: {self.z_score:.2f}σ, " f"σ_resid={resid_std:.6f}"
        )

        return center, lower, upper

    def calculate_percentiles(
        self,
        base_path: np.ndarray,
        resid_std: float,
        percentiles: list = [10, 25, 50, 75, 90],
    ) -> dict:
        """Calculate multiple percentile bands.

        Args:
            base_path: Base forecast prices
            resid_std: Residual standard deviation
            percentiles: List of percentiles to calculate

        Returns:
            Dictionary mapping percentile to price array
        """
        from scipy import stats

        H = len(base_path)
        steps = np.arange(1, H + 1, dtype=float)
        base_log = np.log(base_path + 1e-8)

        results = {}

        for p in percentiles:
            # Convert percentile to z-score
            z = stats.norm.ppf(p / 100.0)

            # Calculate band
            sigma_h = resid_std * np.sqrt(steps)
            band_log = base_log + z * sigma_h
            band_prices = np.exp(band_log)

            results[f"p{p}"] = band_prices

        return results


def build_uncertainty_band(
    base_path: np.ndarray,
    resid_std: float,
    resid_mean: float = 0.0,
    z_score: float = 1.28155,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Legacy function for building uncertainty bands.

    This wraps the UncertaintyBand class for backward compatibility.

    Args:
        base_path: Base forecast prices
        resid_std: Residual standard deviation
        resid_mean: Residual mean
        z_score: Z-score for confidence interval

    Returns:
        Tuple of (center, lower, upper) bands
    """
    band = UncertaintyBand(z_score=z_score)
    return band.calculate(base_path, resid_std, resid_mean)


# Alias for convenience
UncertaintyEstimator = UncertaintyBand
