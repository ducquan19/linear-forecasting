# -*- coding: utf-8 -*-
"""
Evaluation Script - FPT Stock Forecasting
==========================================

Evaluate model performance on historical data using time-series CV.

Usage:
    python eval.py --model-version latest
    python eval.py --model-version 20240115_143022
    python eval.py --metric-report outputs/metrics.json
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data.loader import load_fpt_data
from src.data.preprocessing import preprocess_fpt_train
from src.evaluation.cv import TimeSeriesCV
from src.evaluation.metrics import PricingEvaluator, mse_at_horizon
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
    STL_PERIOD,
)
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class EvaluationPipeline:
    """Evaluation pipeline for model performance assessment."""

    def __init__(self, model_dir: str = "models", model_version: str = "latest"):
        """
        Initialize evaluation pipeline.

        Args:
            model_dir: Directory containing models
            model_version: Model version to evaluate
        """
        self.model_dir = Path(model_dir)
        self.model_version = model_version
        self.version_dir = self.model_dir / model_version

        if not self.version_dir.exists():
            raise ValueError(f"Model version not found: {self.version_dir}")

        logger.info("=" * 70)
        logger.info("FPT FORECASTING - MODEL EVALUATION")
        logger.info("=" * 70)
        logger.info(f"Model version: {model_version}")

        # Load metadata
        with open(self.version_dir / "metadata.json", "r") as f:
            self.metadata = json.load(f)

    def load_data(self) -> pd.DataFrame:
        """Load and preprocess data."""
        logger.info("\n[1/4] Loading data...")

        df_raw = load_fpt_data(FPT_TRAIN_PATH)
        df_clean, _ = preprocess_fpt_train(
            df_raw, clip_logret=CLIP_LOGRET, do_clip=DO_CLIP, verbose=False
        )

        if FORCE_TRAIN_END_DATE:
            cutoff_dt = pd.to_datetime(FORCE_TRAIN_END_DATE)
            df_clean = df_clean[df_clean["time"] <= cutoff_dt].copy()

        logger.info(f"Data: {len(df_clean)} rows")
        return df_clean

    def run_cv_evaluation(self, df_train: pd.DataFrame) -> dict:
        """Run cross-validation evaluation."""
        logger.info("\n[2/4] Running CV evaluation...")

        # Setup CV
        cv = TimeSeriesCV(
            start_year=CV_START_YEAR,
            end_year=CV_END_YEAR,
            cutoff_months=CUTOFF_MONTHS,
            horizon=CV_HORIZON,
        )

        cutoffs = cv.get_cutoffs(df_train)
        logger.info(f"CV cutoffs: {len(cutoffs)}")

        if not cutoffs:
            logger.warning("No cutoffs available for evaluation")
            return {}

        # Build cutoff models
        cutoff_models = cv.build_cutoff_models(
            df_train=df_train,
            cutoffs=cutoffs,
            stl_period=STL_PERIOD,
            model_horizon=HORIZON,
        )

        logger.info(f"Built {len(cutoff_models)} cutoff models")

        # Calculate metrics per cutoff
        cv_results = []

        for i, cm in enumerate(cutoff_models, 1):
            logger.info(f"  Evaluating cutoff {i}/{len(cutoff_models)}: {cm.cutoff_time.date()}")

            # Get actual future prices
            df_future = df_train[df_train["time"] > cm.cutoff_time].copy()
            df_future = df_future.reset_index(drop=True)

            if df_future.empty:
                continue

            close_true = df_future["close"].values.astype(float)
            n_eval = min(CV_HORIZON, len(close_true))

            if n_eval < 10:
                continue

            # Use raw forecast as baseline (you can enhance this)
            close_pred = cm.raw_base_prices_cv[:n_eval]

            # Calculate metrics
            metrics = {
                "cutoff": cm.cutoff_time.isoformat(),
                "n_days": n_eval,
                "mse": mean_squared_error(close_true[:n_eval], close_pred),
                "rmse": np.sqrt(mean_squared_error(close_true[:n_eval], close_pred)),
                "mae": mean_absolute_error(close_true[:n_eval], close_pred),
                "mape": np.mean(
                    np.abs((close_true[:n_eval] - close_pred) / close_true[:n_eval])
                )
                * 100,
                "mse_30d": mse_at_horizon(close_true, close_pred, 30),
                "mse_50d": mse_at_horizon(close_true, close_pred, 50),
                "mse_100d": mse_at_horizon(close_true, close_pred, 100),
            }

            cv_results.append(metrics)

            logger.info(
                f"    MSE: {metrics['mse']:.2f}, "
                f"RMSE: {metrics['rmse']:.2f}, "
                f"MAE: {metrics['mae']:.2f}, "
                f"MAPE: {metrics['mape']:.2f}%"
            )

        return {"cv_results": cv_results}

    def aggregate_metrics(self, cv_results: list) -> dict:
        """Aggregate CV metrics."""
        logger.info("\n[3/4] Aggregating metrics...")

        if not cv_results:
            return {}

        # Calculate averages
        metrics_agg = {
            "mean_mse": np.mean([r["mse"] for r in cv_results]),
            "mean_rmse": np.mean([r["rmse"] for r in cv_results]),
            "mean_mae": np.mean([r["mae"] for r in cv_results]),
            "mean_mape": np.mean([r["mape"] for r in cv_results]),
            "mean_mse_30d": np.mean([r["mse_30d"] for r in cv_results]),
            "mean_mse_50d": np.mean([r["mse_50d"] for r in cv_results]),
            "mean_mse_100d": np.mean([r["mse_100d"] for r in cv_results]),
            "std_mse": np.std([r["mse"] for r in cv_results]),
            "std_rmse": np.std([r["rmse"] for r in cv_results]),
            "std_mae": np.std([r["mae"] for r in cv_results]),
            "n_cutoffs": len(cv_results),
        }

        logger.info("📊 Aggregated Metrics:")
        logger.info(f"  MSE:  {metrics_agg['mean_mse']:.2f} ± {metrics_agg['std_mse']:.2f}")
        logger.info(f"  RMSE: {metrics_agg['mean_rmse']:.2f} ± {metrics_agg['std_rmse']:.2f}")
        logger.info(f"  MAE:  {metrics_agg['mean_mae']:.2f} ± {metrics_agg['std_mae']:.2f}")
        logger.info(f"  MAPE: {metrics_agg['mean_mape']:.2f}%")

        return metrics_agg

    def save_report(self, results: dict, output_path: str = "outputs/eval_report.json"):
        """Save evaluation report."""
        logger.info(f"\n[4/4] Saving report to {output_path}...")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "model_version": self.model_version,
            "metadata": self.metadata,
            "evaluation": results,
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"✅ Report saved")

    def plot_cv_metrics(
        self, cv_results: list, output_path: str = "outputs/cv_metrics.png"
    ):
        """Plot CV metrics across cutoffs."""
        if not cv_results:
            return

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cutoffs = [r["cutoff"][:10] for r in cv_results]
        mse = [r["mse"] for r in cv_results]
        mae = [r["mae"] for r in cv_results]
        mape = [r["mape"] for r in cv_results]

        fig, axes = plt.subplots(3, 1, figsize=(12, 10))

        # MSE
        axes[0].plot(cutoffs, mse, marker="o", linewidth=2)
        axes[0].set_ylabel("MSE")
        axes[0].set_title("Mean Squared Error Across CV Cutoffs")
        axes[0].grid(alpha=0.3)
        axes[0].tick_params(axis="x", rotation=45)

        # MAE
        axes[1].plot(cutoffs, mae, marker="o", linewidth=2, color="orange")
        axes[1].set_ylabel("MAE")
        axes[1].set_title("Mean Absolute Error Across CV Cutoffs")
        axes[1].grid(alpha=0.3)
        axes[1].tick_params(axis="x", rotation=45)

        # MAPE
        axes[2].plot(cutoffs, mape, marker="o", linewidth=2, color="green")
        axes[2].set_ylabel("MAPE (%)")
        axes[2].set_title("Mean Absolute Percentage Error Across CV Cutoffs")
        axes[2].grid(alpha=0.3)
        axes[2].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

        logger.info(f"✅ CV metrics plot saved: {output_path}")

    def evaluate(
        self,
        report_path: str = "outputs/eval_report.json",
        plot_path: str = "outputs/cv_metrics.png",
    ) -> dict:
        """Complete evaluation pipeline."""
        # Load data
        df_train = self.load_data()

        # Run CV evaluation
        eval_results = self.run_cv_evaluation(df_train)

        # Aggregate metrics
        if eval_results.get("cv_results"):
            metrics_agg = self.aggregate_metrics(eval_results["cv_results"])
            eval_results["metrics_summary"] = metrics_agg

            # Plot
            self.plot_cv_metrics(eval_results["cv_results"], plot_path)

        # Save report
        self.save_report(eval_results, report_path)

        logger.info("\n" + "=" * 70)
        logger.info("✅ EVALUATION COMPLETE")
        logger.info("=" * 70)

        return eval_results


def main():
    """Main entry point with CLI."""
    parser = argparse.ArgumentParser(description="Evaluate FPT forecasting model")
    parser.add_argument(
        "--model-dir", type=str, default="models", help="Model directory"
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="latest",
        help="Model version to evaluate",
    )
    parser.add_argument(
        "--report",
        type=str,
        default="outputs/eval_report.json",
        help="Output report path",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default="outputs/cv_metrics.png",
        help="Output plot path",
    )

    args = parser.parse_args()

    # Run evaluation
    pipeline = EvaluationPipeline(
        model_dir=args.model_dir, model_version=args.model_version
    )

    results = pipeline.evaluate(report_path=args.report, plot_path=args.plot)

    # Print summary
    if "metrics_summary" in results:
        print("\n📊 Evaluation Summary:")
        for key, value in results["metrics_summary"].items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
