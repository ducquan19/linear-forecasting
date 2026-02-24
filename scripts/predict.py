# -*- coding: utf-8 -*-
"""
Prediction Script - FPT Stock Forecasting
==========================================

Generate forecasts using trained models.

Usage:
    python predict.py --model-version latest
    python predict.py --model-version 20240115_143022 --days 100
    python predict.py --output predictions/forecast.csv
"""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay
from sklearn.linear_model import LinearRegression

from src.data.loader import load_fpt_data
from src.data.preprocessing import preprocess_fpt_train
from src.features.technical import add_stl_ohlcv_features
from src.forecasting.engine import HybridForecaster
from src.forecasting.uncertainty import UncertaintyEstimator
from src.models.pricing import PricingLayer
from src.utils.constants import (
    CLIP_LOGRET,
    DO_CLIP,
    ENSEMBLE_WEIGHTS,
    FPT_TRAIN_PATH,
    FORCE_TRAIN_END_DATE,
    STL_PERIOD,
    TOTAL_PREDICT_DAYS,
    UNCERT_Z,
)
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class PredictionPipeline:
    """Prediction pipeline for generating forecasts."""

    def __init__(self, model_dir: str = "models", model_version: str = "latest"):
        """
        Initialize prediction pipeline.

        Args:
            model_dir: Directory containing models
            model_version: Model version to load
        """
        self.model_dir = Path(model_dir)
        self.model_version = model_version
        self.version_dir = self.model_dir / model_version

        if not self.version_dir.exists():
            raise ValueError(f"Model version not found: {self.version_dir}")

        logger.info("=" * 70)
        logger.info("FPT FORECASTING - PREDICTION PIPELINE")
        logger.info("=" * 70)
        logger.info(f"Model version: {model_version}")
        logger.info(f"Loading from: {self.version_dir}")

        # Load artifacts
        self.artifacts = self._load_artifacts()

    def _load_artifacts(self) -> dict:
        """Load model artifacts."""
        logger.info("\n[1/4] Loading model artifacts...")

        artifacts = {}

        # Load XGBoost model
        with open(self.version_dir / "xgb_model.pkl", "rb") as f:
            artifacts["xgb"] = pickle.load(f)

        # Load scaler
        with open(self.version_dir / "scaler.pkl", "rb") as f:
            artifacts["scaler"] = pickle.load(f)

        # Load pricing params
        with open(self.version_dir / "pricing_params.pkl", "rb") as f:
            artifacts["pricing_params"] = pickle.load(f)

        # Load metadata
        with open(self.version_dir / "metadata.json", "r") as f:
            artifacts["metadata"] = json.load(f)

        logger.info("✅ Artifacts loaded")
        logger.info(f"  Train end: {artifacts['metadata']['train_end_date']}")
        logger.info(f"  Features: {len(artifacts['metadata']['feature_cols'])}")

        return artifacts

    def load_training_data(self) -> pd.DataFrame:
        """Load and preprocess training data."""
        logger.info("\n[2/4] Loading training data...")

        df_raw = load_fpt_data(FPT_TRAIN_PATH)
        df_clean, _ = preprocess_fpt_train(
            df_raw, clip_logret=CLIP_LOGRET, do_clip=DO_CLIP, verbose=False
        )

        if FORCE_TRAIN_END_DATE:
            cutoff_dt = pd.to_datetime(FORCE_TRAIN_END_DATE)
            df_clean = df_clean[df_clean["time"] <= cutoff_dt].copy()

        logger.info(
            f"Training data: {len(df_clean)} rows, "
            f"{df_clean['time'].min().date()} → {df_clean['time'].max().date()}"
        )

        return df_clean

    def generate_forecast(
        self, df_train: pd.DataFrame, forecast_days: int = TOTAL_PREDICT_DAYS
    ) -> dict:
        """Generate forecast."""
        logger.info(f"\n[3/4] Generating {forecast_days}-day forecast...")

        metadata = self.artifacts["metadata"]
        stl_period = metadata.get("stl_period", STL_PERIOD)

        # 1. Raw hybrid forecast
        logger.info("  → Building raw hybrid path...")
        forecaster = HybridForecaster(
            xgb=self.artifacts["xgb"],
            scaler=self.artifacts["scaler"],
            feature_cols=metadata["feature_cols"],
        )

        raw_prices, raw_rets = forecaster.forecast(
            df_hist=df_train, total_days=forecast_days, stl_period=stl_period
        )

        # 2. Apply pricing layer
        logger.info("  → Applying pricing adjustments...")

        # Add necessary features for pricing layer (especially 'ret_1d' for regime detection)
        df_train_with_features = add_stl_ohlcv_features(df_train, stl_period=stl_period)

        pricing_layer = PricingLayer(self.artifacts["pricing_params"])

        base_path = pricing_layer.apply(
            hist_close=df_train["close"].values.astype(float),
            df_feat_hist=df_train_with_features,  # Now includes ret_1d and other features
            raw_rets=raw_rets,
        )

        # 3. Trend forecast
        logger.info("  → Computing trend forecast...")
        df_trend = df_train.sort_values("time").reset_index(drop=True).copy()
        df_trend["time_idx"] = np.arange(len(df_trend))

        lr = LinearRegression()
        lr.fit(df_trend[["time_idx"]].values, df_trend["close"].values.astype(float))

        last_idx = int(df_trend["time_idx"].iloc[-1])
        future_idx = np.arange(last_idx + 1, last_idx + 1 + forecast_days).reshape(
            -1, 1
        )
        trend_price = lr.predict(future_idx)

        # 4. Uncertainty bands
        logger.info("  → Calculating uncertainty bands...")
        uncertainty_est = UncertaintyEstimator(z_score=UNCERT_Z)

        uncert_center, uncert_lower, uncert_upper = uncertainty_est.calculate(
            base_path=base_path,
            resid_std=metadata["resid_std"],
            resid_mean=metadata["resid_mean"],
        )

        # 5. Ensemble forecast
        logger.info("  → Creating ensemble forecast...")
        central_det = (
            ENSEMBLE_WEIGHTS["base"] * base_path
            + ENSEMBLE_WEIGHTS["trend"] * trend_price
            + ENSEMBLE_WEIGHTS["uncert"] * uncert_center
        )

        bull = np.maximum(base_path, trend_price)
        bear = np.minimum(base_path, trend_price)

        # Generate dates
        train_end = pd.to_datetime(metadata["train_end_date"])
        start_date = train_end + BDay(1)
        future_dates = pd.bdate_range(start=start_date, periods=forecast_days)

        forecast_dict = {
            "dates": future_dates,
            "base_path": base_path,
            "trend_price": trend_price,
            "central_det": central_det,
            "uncert_center": uncert_center,
            "uncert_lower": uncert_lower,
            "uncert_upper": uncert_upper,
            "bull": bull,
            "bear": bear,
            "raw_prices": raw_prices,
        }

        logger.info("✅ Forecast generated")
        return forecast_dict

    def save_forecast(
        self, forecast_dict: dict, output_path: str = "outputs/forecast.csv"
    ):
        """Save forecast to CSV."""
        logger.info(f"\n[4/4] Saving forecast to {output_path}...")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        forecast_df = pd.DataFrame(
            {
                "time": forecast_dict["dates"],
                "central_det": forecast_dict["central_det"],
                "base": forecast_dict["base_path"],
                "trend": forecast_dict["trend_price"],
                "bull": forecast_dict["bull"],
                "bear": forecast_dict["bear"],
                "uncert_center": forecast_dict["uncert_center"],
                "uncert_lower": forecast_dict["uncert_lower"],
                "uncert_upper": forecast_dict["uncert_upper"],
            }
        )

        forecast_df.to_csv(output_path, index=False)
        logger.info(f"✅ Saved {len(forecast_df)} forecasts")

        # Also save submission format
        submission_path = output_path.parent / "submission.csv"
        submission_df = pd.DataFrame(
            {
                "id": np.arange(1, len(forecast_dict["central_det"]) + 1),
                "close": forecast_dict["central_det"],
            }
        )
        submission_df.to_csv(submission_path, index=False)
        logger.info(f"✅ Saved submission: {submission_path}")

        return forecast_df

    def plot_forecast(
        self,
        forecast_dict: dict,
        df_train: pd.DataFrame,
        output_path: str = "outputs/forecast_plot.png",
    ):
        """Create forecast visualization."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(14, 7))

        # Historical
        plt.plot(
            df_train["time"],
            df_train["close"],
            label="Historical",
            alpha=0.4,
            color="gray",
        )

        # Train end marker
        train_end = df_train["time"].max()
        plt.axvline(train_end, color="black", linestyle="--", alpha=0.5)

        # Forecast
        dates = forecast_dict["dates"]
        plt.plot(dates, forecast_dict["base_path"], ":", label="BASE", alpha=0.7)
        plt.plot(dates, forecast_dict["trend_price"], "--", label="TREND", alpha=0.7)
        plt.plot(
            dates,
            forecast_dict["central_det"],
            linewidth=2.5,
            label="FORECAST",
            color="red",
        )

        # Uncertainty
        plt.fill_between(
            dates,
            forecast_dict["uncert_lower"],
            forecast_dict["uncert_upper"],
            alpha=0.15,
            label="90% CI",
            color="blue",
        )

        plt.title(
            f"FPT {len(dates)}-Day Forecast (Model: {self.model_version})",
            fontsize=14,
        )
        plt.xlabel("Time")
        plt.ylabel("Price (VND)")
        plt.grid(alpha=0.3)
        plt.legend(loc="best")
        plt.tight_layout()

        plt.savefig(output_path, dpi=150)
        plt.close()

        logger.info(f"✅ Plot saved: {output_path}")

    def predict(
        self,
        forecast_days: int = TOTAL_PREDICT_DAYS,
        output_csv: str = "outputs/forecast.csv",
        output_plot: str = "outputs/forecast_plot.png",
        save_plot: bool = True,
    ) -> pd.DataFrame:
        """Complete prediction pipeline."""
        # Load training data
        df_train = self.load_training_data()

        # Generate forecast
        forecast_dict = self.generate_forecast(df_train, forecast_days)

        # Save forecast
        forecast_df = self.save_forecast(forecast_dict, output_csv)

        # Plot
        if save_plot:
            self.plot_forecast(forecast_dict, df_train, output_plot)

        logger.info("\n" + "=" * 70)
        logger.info("✅ PREDICTION COMPLETE")
        logger.info("=" * 70)

        return forecast_df


def main():
    """Main entry point with CLI."""
    parser = argparse.ArgumentParser(description="Generate FPT forecasts")
    parser.add_argument(
        "--model-dir", type=str, default="models", help="Model directory"
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="latest",
        help="Model version to use",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=TOTAL_PREDICT_DAYS,
        help="Number of days to forecast",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/forecast.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default="outputs/forecast_plot.png",
        help="Output plot path",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation")

    args = parser.parse_args()

    # Run prediction
    pipeline = PredictionPipeline(
        model_dir=args.model_dir, model_version=args.model_version
    )

    forecast_df = pipeline.predict(
        forecast_days=args.days,
        output_csv=args.output,
        output_plot=args.plot,
        save_plot=not args.no_plot,
    )

    print(f"\n📊 Forecast summary:")
    print(f"  Days: {len(forecast_df)}")
    print(
        f"  Range: {forecast_df['central_det'].min():.2f} - {forecast_df['central_det'].max():.2f}"
    )
    print(f"  Mean: {forecast_df['central_det'].mean():.2f}")


if __name__ == "__main__":
    main()
