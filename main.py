# -*- coding: utf-8 -*-
"""
FPT Stock Forecasting - Main Pipeline
======================================

This script orchestrates the complete forecasting pipeline:
1. Load and preprocess data
2. Build features and targets
3. Train XGBoost residual model
4. Cross-validation for pricing parameters
5. Generate final forecasts
6. Save outputs

Author: FPT Forecasting Team
Date: 2024
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay
from sklearn.linear_model import LinearRegression

# Import project modules
from src.data.preprocessing import preprocess_fpt_train
from src.data.loader import load_fpt_data
from src.features.builder import build_modeling_df, FeatureBuilder
from src.models.structures import PricingParams, FinalBaseModel, ModelConfig
from src.models.residual import ResidualModel
from src.models.pricing import PricingLayer, RegimeDetector
from src.forecasting.engine import HybridForecaster
from src.forecasting.uncertainty import UncertaintyEstimator
from src.evaluation.cv import TimeSeriesCV
from src.evaluation.metrics import PricingOptimizer
from src.utils.config import load_config
from src.utils.constants import (
    SEED,
    FPT_TRAIN_PATH,
    FORCE_TRAIN_END_DATE,
    TOTAL_PREDICT_DAYS,
    HORIZON,
    STL_PERIOD,
    UNCERT_Z,
    CV_START_YEAR,
    CV_END_YEAR,
    CV_HORIZON,
    N_RANDOM_TRIALS,
    CUTOFF_MONTHS,
    XGB_CONFIG,
    TRAIN_RATIO,
    VAL_RATIO,
    CLIP_LOGRET,
    DO_CLIP,
    ENSEMBLE_WEIGHTS,
    set_random_seed,
)
from src.utils.helpers import get_logger

# Configure warnings and logging
warnings.filterwarnings("ignore")
logger = get_logger(__name__)


class FPTForecastingPipeline:
    """
    Main forecasting pipeline orchestrator.

    This class coordinates all steps of the forecasting process:
    - Data loading and preprocessing
    - Feature engineering
    - Model training
    - Cross-validation
    - Final forecast generation
    """

    def __init__(self, config_path: str = None):
        """
        Initialize the forecasting pipeline.

        Args:
            config_path: Optional path to config YAML file
        """
        # Load configuration
        if config_path:
            self.config = load_config(config_path)
        else:
            self.config = None

        # Set random seed for reproducibility
        set_random_seed(SEED)

        logger.info("=" * 60)
        logger.info("FPT FORECASTING PIPELINE - INITIALIZED")
        logger.info("=" * 60)

    def load_and_preprocess_data(self) -> pd.DataFrame:
        """
        Load raw data and apply preprocessing.

        Returns:
            Clean preprocessed dataframe
        """
        logger.info("\n[STEP 1/7] Loading and preprocessing data...")

        # Load raw data
        df_raw = load_fpt_data(FPT_TRAIN_PATH)
        logger.info(f"Loaded {len(df_raw)} rows from {FPT_TRAIN_PATH}")

        # Preprocess
        df_clean, report = preprocess_fpt_train(
            df_raw, clip_logret=CLIP_LOGRET, do_clip=DO_CLIP, verbose=True
        )

        # Optional: Force training end date
        if FORCE_TRAIN_END_DATE:
            cutoff_dt = pd.to_datetime(FORCE_TRAIN_END_DATE)
            orig_max = df_clean["time"].max()
            df_clean = df_clean[df_clean["time"] <= cutoff_dt].copy()
            logger.info(
                f"FORCE_TRAIN_END_DATE: {cutoff_dt.date()} "
                f"(original max: {orig_max.date()})"
            )

        logger.info(
            f"Data range: {df_clean['time'].min().date()} → "
            f"{df_clean['time'].max().date()}"
        )

        return df_clean

    def setup_cross_validation(self, df_train: pd.DataFrame) -> tuple[list, list]:
        """
        Set up cross-validation cutoffs and train cutoff models.

        Args:
            df_train: Training dataframe

        Returns:
            Tuple of (cutoff dates, cutoff models)
        """
        logger.info("\n[STEP 2/7] Setting up cross-validation...")

        # Initialize CV
        cv = TimeSeriesCV(
            start_year=CV_START_YEAR,
            end_year=CV_END_YEAR,
            cutoff_months=CUTOFF_MONTHS,
            horizon=CV_HORIZON,
        )

        # Get cutoff dates
        cutoffs = cv.get_cutoffs(df_train)
        logger.info(f"Found {len(cutoffs)} valid cutoff dates")

        if not cutoffs:
            logger.warning("No valid cutoffs found, will use default pricing params")
            return [], []

        # Build cutoff models
        cutoff_models = cv.build_cutoff_models(
            df_train=df_train,
            cutoffs=cutoffs,
            stl_period=STL_PERIOD,
            model_horizon=HORIZON
        )

        logger.info(f"Built {len(cutoff_models)} cutoff models")
        return cutoffs, cutoff_models

    def optimize_pricing_params(
        self, cutoff_models: list, df_train: pd.DataFrame
    ) -> PricingParams:
        """
        Optimize pricing parameters via random search CV.

        Args:
            cutoff_models: List of cutoff models
            df_train: Training dataframe

        Returns:
            Best pricing parameters
        """
        logger.info("\n[STEP 3/7] Optimizing pricing parameters...")

        if not cutoff_models:
            logger.warning("No cutoff models, using default pricing params")
            return PricingParams.default()

        # Initialize optimizer
        optimizer = PricingOptimizer(
            cutoff_models=cutoff_models, df_train=df_train, horizon=CV_HORIZON
        )

        # Random search
        best_params = optimizer.random_search(n_trials=N_RANDOM_TRIALS)

        logger.info("Best pricing parameters found:")
        logger.info(f"  ret_clip_quantile: {best_params.ret_clip_quantile:.4f}")
        logger.info(f"  half_life_days: {best_params.half_life_days}")
        logger.info(f"  mean_revert_alpha: {best_params.mean_revert_alpha:.4f}")
        logger.info(f"  mean_revert_start: {best_params.mean_revert_start}")
        logger.info(f"  fair_up_mult: {best_params.fair_up_mult:.2f}")
        logger.info(f"  fair_down_mult: {best_params.fair_down_mult:.2f}")

        return best_params

    def train_final_model(self, df_train: pd.DataFrame) -> FinalBaseModel:
        """
        Train final model on all available data.

        Args:
            df_train: Training dataframe

        Returns:
            Trained final model
        """
        logger.info("\n[STEP 4/7] Training final model on full data...")

        # Build modeling dataframe
        df_feat, df_model, feature_cols = build_modeling_df(
            df_train, stl_period=STL_PERIOD, horizon=HORIZON
        )

        logger.info(
            f"Modeling data: {len(df_model)} samples, {len(feature_cols)} features"
        )

        # Initialize and train residual model
        model_config = ModelConfig(**XGB_CONFIG)
        residual_model = ResidualModel(model_config)

        X = df_model[feature_cols].values
        y = df_model["resid_ret"].values

        xgb, scaler_X, resid_std, resid_mean = residual_model.fit(X, y)

        # Create final model structure
        final_model = FinalBaseModel(
            xgb=xgb,
            scaler_X=scaler_X,
            feature_cols=feature_cols,
            df_train=df_train.sort_values("time").reset_index(drop=True),
            df_feat=df_feat,
            train_end_date=df_train["time"].max(),
            resid_std=resid_std,
            resid_mean=resid_mean,
        )

        logger.info("Final model training complete")
        logger.info(f"  Residual std: {resid_std:.6f}")
        logger.info(f"  Residual mean: {resid_mean:.6f}")

        return final_model

    def generate_forecasts(
        self,
        final_model: FinalBaseModel,
        pricing_params: PricingParams,
        forecast_days: int = TOTAL_PREDICT_DAYS,
    ) -> dict:
        """
        Generate forecasts for specified number of days.

        Args:
            final_model: Trained final model
            pricing_params: Optimized pricing parameters
            forecast_days: Number of days to forecast

        Returns:
            Dictionary with forecast components
        """
        logger.info(f"\n[STEP 5/7] Generating {forecast_days}-day forecast...")

        # 1. Generate raw hybrid forecast
        logger.info("  → Building raw hybrid path...")
        forecaster = HybridForecaster(
            xgb=final_model.xgb,
            scaler=final_model.scaler_X,
            feature_cols=final_model.feature_cols,
        )

        raw_prices, raw_rets = forecaster.forecast(
            df_hist=final_model.df_train,
            total_days=forecast_days,
            stl_period=STL_PERIOD
        )

        # 2. Apply pricing layer
        logger.info("  → Applying pricing layer adjustments...")
        pricing_layer = PricingLayer(pricing_params)

        base_path = pricing_layer.apply(
            hist_close=final_model.df_train["close"].values,
            df_feat_hist=final_model.df_feat,
            raw_rets=raw_rets,
        )

        # 3. Generate trend forecast
        logger.info("  → Computing trend forecast...")
        df_trend = final_model.df_train.sort_values("time").reset_index(drop=True)
        df_trend["time_idx"] = np.arange(len(df_trend))

        lr = LinearRegression()
        lr.fit(df_trend[["time_idx"]].values, df_trend["close"].values)

        last_idx = int(df_trend["time_idx"].iloc[-1])
        future_idx = np.arange(last_idx + 1, last_idx + 1 + forecast_days).reshape(
            -1, 1
        )
        trend_price = lr.predict(future_idx)

        # 4. Generate uncertainty bands
        logger.info("  → Calculating uncertainty bands...")
        uncertainty_est = UncertaintyEstimator(z_score=UNCERT_Z)

        uncert_center, uncert_lower, uncert_upper = uncertainty_est.calculate(
            base_path=base_path,
            resid_std=final_model.resid_std,
            resid_mean=final_model.resid_mean,
        )

        # 5. Ensemble final forecast
        logger.info("  → Creating ensemble forecast...")
        central_det = (
            ENSEMBLE_WEIGHTS["base"] * base_path
            + ENSEMBLE_WEIGHTS["trend"] * trend_price
            + ENSEMBLE_WEIGHTS["uncert"] * uncert_center
        )

        bull = np.maximum(base_path, trend_price)
        bear = np.minimum(base_path, trend_price)

        # Generate future dates
        start_date = final_model.train_end_date + BDay(1)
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
        }

        logger.info("Forecast generation complete")
        return forecast_dict

    def save_outputs(
        self, forecast_dict: dict, df_train: pd.DataFrame, output_dir: str = "outputs"
    ):
        """
        Save forecast outputs and submission file.

        Args:
            forecast_dict: Dictionary with forecast components
            df_train: Training dataframe for plotting
            output_dir: Directory to save outputs
        """
        logger.info(f"\n[STEP 6/7] Saving outputs to {output_dir}/...")

        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 1. Save forecast CSV
        forecast_df = pd.DataFrame(
            {
                "time": forecast_dict["dates"],
                "base": forecast_dict["base_path"],
                "trend": forecast_dict["trend_price"],
                "uncert_center": forecast_dict["uncert_center"],
                "uncert_lower": forecast_dict["uncert_lower"],
                "uncert_upper": forecast_dict["uncert_upper"],
                "central_det": forecast_dict["central_det"],
                "bull": forecast_dict["bull"],
                "bear": forecast_dict["bear"],
            }
        )

        forecast_path = output_path / "FPT_forecast.csv"
        forecast_df.to_csv(forecast_path, index=False)
        logger.info(f"  ✓ Saved {forecast_path}")

        # 2. Save submission file
        submission_df = pd.DataFrame(
            {
                "id": np.arange(1, len(forecast_dict["central_det"]) + 1),
                "close": forecast_dict["central_det"],
            }
        )

        submission_path = output_path / "submission.csv"
        submission_df.to_csv(submission_path, index=False)
        logger.info(f"  ✓ Saved {submission_path}")

        # 3. Plot forecast
        self._plot_forecast(forecast_dict, df_train, output_path)

    def _plot_forecast(
        self, forecast_dict: dict, df_train: pd.DataFrame, output_path: Path
    ):
        """
        Create and save forecast visualization.

        Args:
            forecast_dict: Dictionary with forecast components
            df_train: Training dataframe
            output_path: Path to save plot
        """
        logger.info("  → Creating forecast plot...")

        plt.figure(figsize=(14, 7))

        # Historical data
        plt.plot(
            df_train["time"],
            df_train["close"],
            label="Historical (FPT Train)",
            alpha=0.4,
            color="gray",
        )

        # Mark train end
        train_end = df_train["time"].max()
        plt.axvline(
            train_end, color="black", linestyle="--", label="Train End", alpha=0.5
        )

        # Forecast components
        dates = forecast_dict["dates"]
        plt.plot(
            dates,
            forecast_dict["base_path"],
            label="BASE (Hybrid + Pricing)",
            linestyle=":",
            alpha=0.7,
        )
        plt.plot(
            dates,
            forecast_dict["trend_price"],
            label="TREND (Linear)",
            linestyle="--",
            alpha=0.7,
        )
        plt.plot(
            dates,
            forecast_dict["central_det"],
            label="CENTRAL_DET (Ensemble)",
            linewidth=2.5,
            color="red",
        )

        # Uncertainty bands
        plt.fill_between(
            dates,
            forecast_dict["uncert_lower"],
            forecast_dict["uncert_upper"],
            alpha=0.15,
            label="Uncertainty Band (90%)",
            color="blue",
        )

        plt.title("FPT 100-Day Forecast (Hybrid + Pricing + Regime)", fontsize=14)
        plt.xlabel("Time")
        plt.ylabel("Price (VND)")
        plt.grid(alpha=0.3)
        plt.legend(loc="best")
        plt.tight_layout()

        plot_path = output_path / "FPT_forecast_plot.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()

        logger.info(f"  ✓ Saved {plot_path}")

    def run(self):
        """
        Execute the complete forecasting pipeline.
        """
        try:
            # Step 1: Load and preprocess data
            df_train = self.load_and_preprocess_data()

            # Step 2: Cross-validation setup
            cutoffs, cutoff_models = self.setup_cross_validation(df_train)

            # Step 3: Optimize pricing parameters
            pricing_params = self.optimize_pricing_params(cutoff_models, df_train)

            # Step 4: Train final model
            final_model = self.train_final_model(df_train)

            # Step 5: Generate forecasts
            forecast_dict = self.generate_forecasts(final_model, pricing_params)

            # Step 6: Save outputs
            self.save_outputs(forecast_dict, df_train)

            # Done!
            logger.info("\n" + "=" * 60)
            logger.info("PIPELINE COMPLETE ✓")
            logger.info("=" * 60)
            logger.info("Outputs saved to: outputs/")
            logger.info("  - FPT_forecast.csv (detailed forecast)")
            logger.info("  - submission.csv (competition format)")
            logger.info("  - FPT_forecast_plot.png (visualization)")

        except Exception as e:
            logger.error(f"\n✗ Pipeline failed: {e}")
            raise


def main():
    """Main entry point."""
    # Initialize and run pipeline
    pipeline = FPTForecastingPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
