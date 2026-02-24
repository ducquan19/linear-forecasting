"""
Unit tests for the FPT Forecasting pipeline
Run with: pytest tests/
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import load_fpt_data
from src.features.technical import add_stl_ohlcv_features
from src.models.pricing import sample_pricing_params
from src.models.structures import PricingParams


class TestDataLoading:
    """Tests for data loading functionality"""

    def test_load_stock_data(self):
        """Test loading stock data from CSV"""
        # Assuming test data exists
        data_path = Path("data/raw/FPT_train.csv")
        if not data_path.exists():
            pytest.skip("Training data not found")

        df = load_fpt_data(str(data_path))

        # Basic assertions
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "time" in df.columns
        assert "close" in df.columns

    def test_data_integrity(self):
        """Test data has no missing values in critical columns"""
        data_path = Path("data/raw/FPT_train.csv")
        if not data_path.exists():
            pytest.skip("Training data not found")

        df = load_fpt_data(str(data_path))

        # Check no missing values in OHLC
        critical_cols = ["open", "high", "low", "close"]
        for col in critical_cols:
            if col in df.columns:
                assert df[col].isna().sum() == 0, f"{col} has missing values"


class TestFeatureEngineering:
    """Tests for feature engineering"""

    def test_extract_features_shape(self):
        """Test that feature extraction returns correct shape"""
        # Create sample data with lowercase column names (matching actual data format)
        dates = pd.date_range("2020-01-01", periods=100)
        df = pd.DataFrame(
            {
                "time": dates,
                "open": np.random.randn(100).cumsum() + 100,
                "high": np.random.randn(100).cumsum() + 102,
                "low": np.random.randn(100).cumsum() + 98,
                "close": np.random.randn(100).cumsum() + 100,
                "volume": np.random.randint(1000000, 10000000, 100),
            }
        )

        features_df = add_stl_ohlcv_features(df, stl_period=20)

        assert isinstance(features_df, pd.DataFrame)
        assert len(features_df) > 0
        # Feature engineering should add columns
        assert features_df.shape[1] > df.shape[1]

    def test_features_no_nan(self):
        """Test that features don't have excessive NaN"""
        dates = pd.date_range("2020-01-01", periods=100)
        df = pd.DataFrame(
            {
                "time": dates,
                "open": np.random.randn(100).cumsum() + 100,
                "high": np.random.randn(100).cumsum() + 102,
                "low": np.random.randn(100).cumsum() + 98,
                "close": np.random.randn(100).cumsum() + 100,
                "volume": np.random.randint(1000000, 10000000, 100),
            }
        )

        features_df = add_stl_ohlcv_features(df, stl_period=20)

        # Some NaN is expected due to rolling windows, but not all values
        assert features_df.dropna().shape[0] > 0


class TestPricingModel:
    """Tests for pricing model"""

    def test_sample_pricing_params_output(self):
        """Test that pricing parameter sampling returns expected structure"""
        params = sample_pricing_params()

        # Check it's a PricingParams instance
        assert isinstance(params, PricingParams)

        # Check expected attributes exist
        assert hasattr(params, "ret_clip_quantile")
        assert hasattr(params, "half_life_days")
        assert hasattr(params, "mean_revert_alpha")
        assert hasattr(params, "mean_revert_start")
        assert hasattr(params, "fair_up_mult")
        assert hasattr(params, "fair_down_mult")
        assert hasattr(params, "trend_lookback")
        assert hasattr(params, "trend_ret_thresh")

    def test_pricing_params_ranges(self):
        """Test that sampled params are in valid ranges"""
        # Sample multiple times to check consistency
        for _ in range(10):
            params = sample_pricing_params()

            # Check ranges (based on the sampling function)
            assert 0.95 <= params.ret_clip_quantile <= 0.995
            assert 40 <= params.half_life_days <= 120
            assert 0.02 <= params.mean_revert_alpha <= 0.10
            assert 25 <= params.mean_revert_start <= 65
            assert 1.25 <= params.fair_up_mult <= 1.60
            assert 0.65 <= params.fair_down_mult <= 0.90
            assert 25 <= params.trend_lookback <= 60
            assert 0.08 <= params.trend_ret_thresh <= 0.25


class TestPipeline:
    """Integration tests for complete pipeline"""

    def test_train_predict_integration(self):
        """Test that train and predict can work together"""
        pytest.skip("Integration test - implement after fixing imports")
        # TODO: Implement actual integration test
        # This would test: train.py → save model → predict.py → load model


class TestModelArtifacts:
    """Tests for model saving/loading"""

    def test_model_directory_structure(self):
        """Test that model directories have correct structure"""
        models_dir = Path("models")
        if not models_dir.exists():
            pytest.skip("No models directory found")

        # Check if any model version exists
        version_dirs = [
            d for d in models_dir.iterdir() if d.is_dir() and d.name != "latest"
        ]
        if len(version_dirs) == 0:
            pytest.skip("No model versions found")

        # Check first model version
        model_dir = version_dirs[0]
        expected_files = [
            "xgb_model.pkl",
            "scaler.pkl",
            "pricing_params.pkl",
            "metadata.json",
        ]

        for filename in expected_files:
            file_path = model_dir / filename
            assert file_path.exists(), f"Missing file: {filename} in {model_dir}"


# Fixtures for reusable test data
@pytest.fixture
def sample_stock_data():
    """Create sample stock data for testing"""
    dates = pd.date_range("2020-01-01", periods=200)
    return pd.DataFrame(
        {
            "time": dates,
            "open": np.random.randn(200).cumsum() + 100,
            "high": np.random.randn(200).cumsum() + 102,
            "low": np.random.randn(200).cumsum() + 98,
            "close": np.random.randn(200).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, 200),
        }
    )


@pytest.fixture
def sample_features():
    """Create sample feature matrix"""
    n_samples = 100
    n_features = 50
    return pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)],
    )


if __name__ == "__main__":
    # Run tests with: python tests/test_pipeline.py
    pytest.main([__file__, "-v"])
