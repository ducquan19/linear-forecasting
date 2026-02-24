# -*- coding: utf-8 -*-
"""
Training Script - FPT Stock Forecasting
========================================

Train the complete forecasting model with cross-validation and save artifacts.

Usage:
    python train.py --config configs/config.yaml
    python train.py --experiment-name exp_001
    python train.py --cv-trials 120
"""

import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
import yaml

from src.data.loader import load_fpt_data
from src.data.preprocessing import preprocess_fpt_train
from src.evaluation.cv import TimeSeriesCV
from src.evaluation.metrics import PricingOptimizer
from src.features.builder import build_modeling_df
from src.models.residual import ResidualModel
from src.models.structures import FinalBaseModel, ModelConfig, PricingParams
from src.utils.config import load_config
from src.utils.constants import (
    CLIP_LOGRET,
    CV_END_YEAR,
    CV_HORIZON,
    CV_START_YEAR,
    CUTOFF_MONTHS,
    DO_CLIP,
    FPT_TRAIN_PATH,
    FORCE_TRAIN_END_DATE,
    HORIZON,
    N_RANDOM_TRIALS,
    SEED,
    STL_PERIOD,
    XGB_CONFIG,
    set_random_seed,
)
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """Training pipeline with experiment tracking and model versioning."""

    def __init__(
        self,
        config_path: str = None,
        experiment_name: str = None,
        output_dir: str = "models",
    ):
        """
        Initialize training pipeline.

        Args:
            config_path: Path to config file
            experiment_name: MLflow experiment name
            output_dir: Directory to save model artifacts
        """
        self.config_path = config_path
        self.experiment_name = experiment_name or f"fpt_training_{datetime.now():%Y%m%d_%H%M%S}"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set random seed
        set_random_seed(SEED)

        # Initialize MLflow
        mlflow.set_experiment(self.experiment_name)

        logger.info("=" * 70)
        logger.info("FPT FORECASTING - TRAINING PIPELINE")
        logger.info("=" * 70)
        logger.info(f"Experiment: {self.experiment_name}")
        logger.info(f"Output dir: {self.output_dir}")

    def load_and_preprocess_data(self) -> pd.DataFrame:
        """Load and preprocess training data."""
        logger.info("\n[1/5] Loading and preprocessing data...")

        df_raw = load_fpt_data(FPT_TRAIN_PATH)
        df_clean, report = preprocess_fpt_train(
            df_raw, clip_logret=CLIP_LOGRET, do_clip=DO_CLIP, verbose=True
        )

        # Optional: force training end date
        if FORCE_TRAIN_END_DATE:
            cutoff_dt = pd.to_datetime(FORCE_TRAIN_END_DATE)
            df_clean = df_clean[df_clean["time"] <= cutoff_dt].copy()
            logger.info(f"FORCE_TRAIN_END_DATE: {cutoff_dt.date()}")

        # Log data info
        mlflow.log_param("data_rows", len(df_clean))
        mlflow.log_param("data_start", df_clean["time"].min().date())
        mlflow.log_param("data_end", df_clean["time"].max().date())

        logger.info(
            f"Data: {len(df_clean)} rows, "
            f"{df_clean['time'].min().date()} → {df_clean['time'].max().date()}"
        )

        return df_clean

    def optimize_pricing_params(
        self, df_train: pd.DataFrame, n_trials: int = N_RANDOM_TRIALS
    ) -> PricingParams:
        """Cross-validation to optimize pricing parameters."""
        logger.info(f"\n[2/5] CV for pricing params ({n_trials} trials)...")

        # Setup CV
        cv = TimeSeriesCV(
            start_year=CV_START_YEAR,
            end_year=CV_END_YEAR,
            cutoff_months=CUTOFF_MONTHS,
            horizon=CV_HORIZON,
        )

        cutoffs = cv.get_cutoffs(df_train)
        logger.info(f"Found {len(cutoffs)} CV cutoffs")

        if not cutoffs:
            logger.warning("No cutoffs, using default pricing params")
            return PricingParams.default()

        # Build cutoff models
        cutoff_models = cv.build_cutoff_models(
            df_train=df_train,
            cutoffs=cutoffs,
            stl_period=STL_PERIOD,
            model_horizon=HORIZON,
        )

        # Optimize
        optimizer = PricingOptimizer(
            cutoff_models=cutoff_models, df_train=df_train, horizon=CV_HORIZON
        )

        best_params = optimizer.random_search(n_trials=n_trials, seed=SEED)

        # Log pricing params
        mlflow.log_params(
            {
                "pricing_ret_clip_quantile": best_params.ret_clip_quantile,
                "pricing_half_life_days": best_params.half_life_days,
                "pricing_mean_revert_alpha": best_params.mean_revert_alpha,
                "pricing_mean_revert_start": best_params.mean_revert_start,
                "pricing_fair_up_mult": best_params.fair_up_mult,
                "pricing_fair_down_mult": best_params.fair_down_mult,
                "pricing_trend_lookback": best_params.trend_lookback,
                "pricing_trend_ret_thresh": best_params.trend_ret_thresh,
            }
        )

        return best_params

    def train_final_model(self, df_train: pd.DataFrame) -> FinalBaseModel:
        """Train final model on all data."""
        logger.info("\n[3/5] Training final model...")

        # Build features
        df_feat, df_model, feature_cols = build_modeling_df(
            df_train, stl_period=STL_PERIOD, horizon=HORIZON
        )

        logger.info(f"Features: {len(feature_cols)} features, {len(df_model)} samples")

        # Train XGBoost
        model_config = ModelConfig(**XGB_CONFIG)
        residual_model = ResidualModel(model_config)

        X = df_model[feature_cols].values
        y = df_model["resid_ret"].values

        xgb, scaler_X, resid_std, resid_mean = residual_model.fit(X, y)

        # Log model metrics
        mlflow.log_params(
            {
                "n_features": len(feature_cols),
                "n_samples": len(df_model),
                "stl_period": STL_PERIOD,
                "horizon": HORIZON,
            }
        )

        mlflow.log_params(XGB_CONFIG)

        mlflow.log_metrics(
            {"residual_std": resid_std, "residual_mean": resid_mean}
        )

        # Create final model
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

        logger.info("✅ Model trained successfully")
        logger.info(f"  Residual std: {resid_std:.6f}")
        logger.info(f"  Residual mean: {resid_mean:.6f}")

        return final_model

    def save_artifacts(
        self,
        final_model: FinalBaseModel,
        pricing_params: PricingParams,
        version: str = None,
    ):
        """Save model artifacts and metadata."""
        logger.info("\n[4/5] Saving artifacts...")

        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
        version_dir = self.output_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Save model components
        artifacts = {
            "xgb_model": version_dir / "xgb_model.pkl",
            "scaler": version_dir / "scaler.pkl",
            "pricing_params": version_dir / "pricing_params.pkl",
            "metadata": version_dir / "metadata.json",
        }

        # Save XGBoost
        with open(artifacts["xgb_model"], "wb") as f:
            pickle.dump(final_model.xgb, f)

        # Save scaler
        with open(artifacts["scaler"], "wb") as f:
            pickle.dump(final_model.scaler_X, f)

        # Save pricing params
        with open(artifacts["pricing_params"], "wb") as f:
            pickle.dump(pricing_params, f)

        # Save metadata
        metadata = {
            "version": version,
            "train_end_date": final_model.train_end_date.isoformat(),
            "feature_cols": final_model.feature_cols,
            "resid_std": float(final_model.resid_std),
            "resid_mean": float(final_model.resid_mean),
            "seed": SEED,
            "stl_period": STL_PERIOD,
            "horizon": HORIZON,
            "xgb_config": XGB_CONFIG,
        }

        with open(artifacts["metadata"], "w") as f:
            json.dump(metadata, f, indent=2)

        # Log artifacts to MLflow
        mlflow.log_artifacts(str(version_dir))

        logger.info(f"✅ Artifacts saved to {version_dir}")

        # Create/update 'latest' symlink
        latest_link = self.output_dir / "latest"
        if latest_link.exists():
            latest_link.unlink()
        
        # For Windows compatibility, copy instead of symlink
        import shutil
        if latest_link.exists():
            shutil.rmtree(latest_link)
        shutil.copytree(version_dir, latest_link)
        
        logger.info(f"✅ 'latest' updated to {version}")

        return version, artifacts

    def run(self, n_cv_trials: int = N_RANDOM_TRIALS):
        """Execute complete training pipeline."""
        with mlflow.start_run(run_name=self.experiment_name):
            try:
                # 1. Load data
                df_train = self.load_and_preprocess_data()

                # 2. Optimize pricing
                pricing_params = self.optimize_pricing_params(df_train, n_cv_trials)

                # 3. Train final model
                final_model = self.train_final_model(df_train)

                # 4. Save artifacts
                version, artifacts = self.save_artifacts(final_model, pricing_params)

                # 5. Summary
                logger.info("\n" + "=" * 70)
                logger.info("✅ TRAINING COMPLETE")
                logger.info("=" * 70)
                logger.info(f"Model version: {version}")
                logger.info(f"Artifacts: {self.output_dir / version}")
                logger.info(f"MLflow run: {mlflow.active_run().info.run_id}")

                return final_model, pricing_params, version

            except Exception as e:
                logger.error(f"❌ Training failed: {e}")
                mlflow.log_param("status", "failed")
                raise


def main():
    """Main entry point with CLI."""
    parser = argparse.ArgumentParser(description="Train FPT forecasting model")
    parser.add_argument(
        "--config", type=str, default=None, help="Path to config file"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--output-dir", type=str, default="models", help="Output directory"
    )
    parser.add_argument(
        "--cv-trials",
        type=int,
        default=N_RANDOM_TRIALS,
        help="Number of CV trials for pricing optimization",
    )

    args = parser.parse_args()

    # Run training
    pipeline = TrainingPipeline(
        config_path=args.config,
        experiment_name=args.experiment_name,
        output_dir=args.output_dir,
    )

    pipeline.run(n_cv_trials=args.cv_trials)


if __name__ == "__main__":
    main()
