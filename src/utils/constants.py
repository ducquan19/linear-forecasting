# -*- coding: utf-8 -*-
"""Constants and configuration loading for FPT forecasting project."""

import random
import numpy as np
from pathlib import Path
from src.utils.config import load_config

# Load configuration from YAML
try:
    config = load_config()
except FileNotFoundError:
    # Fallback to default values if config not found
    print("Warning: config.yaml not found, using default values")
    config = None
except Exception as e:
    print(f"Warning: Error loading config: {e}, using default values")
    config = None


def get_config_value(path: str, default):
    """Safely get config value with dot notation."""
    if config is None:
        return default
    try:
        return config.get(path, default)
    except (AttributeError, KeyError, TypeError):
        return default


# Extract commonly used constants
SEED = get_config_value("seed", 98)
FPT_TRAIN_PATH = get_config_value("data.train_path", "data/raw/FPT_train.csv")
FORCE_TRAIN_END_DATE = get_config_value("data.force_train_end_date", None)

# Forecasting parameters
TOTAL_PREDICT_DAYS = get_config_value("forecasting.total_predict_days", 100)
HORIZON = get_config_value("model.horizon", 1)
STL_PERIOD = get_config_value("features.stl_period", 20)
UNCERT_Z = get_config_value("forecasting.uncertainty_z", 1.28155)

# CV configuration
CV_START_YEAR = get_config_value("cv.start_year", 2020)
CV_END_YEAR = get_config_value("cv.end_year", 2024)
CV_HORIZON = get_config_value("cv.horizon", 100)
N_RANDOM_TRIALS = get_config_value("cv.n_random_trials", 120)
CUTOFF_MONTHS = get_config_value("cv.cutoff_months", [3, 6, 9, 12])

# Model configuration
XGB_CONFIG = {
    "n_estimators": get_config_value("model.xgb.n_estimators", 450),
    "max_depth": get_config_value("model.xgb.max_depth", 4),
    "learning_rate": get_config_value("model.xgb.learning_rate", 0.03),
    "subsample": get_config_value("model.xgb.subsample", 0.9),
    "colsample_bytree": get_config_value("model.xgb.colsample_bytree", 0.9),
    "reg_lambda": get_config_value("model.xgb.reg_lambda", 2.0),
    "min_child_weight": get_config_value("model.xgb.min_child_weight", 3),
    "objective": get_config_value("model.xgb.objective", "reg:squarederror"),
}

# Train/Val/Test splits
TRAIN_RATIO = get_config_value("model.train_ratio", 0.8)
VAL_RATIO = get_config_value("model.val_ratio", 0.1)

# Preprocessing
CLIP_LOGRET = get_config_value("data.clip_logret", 0.20)
DO_CLIP = get_config_value("data.do_clip", True)

# Ensemble weights
ENSEMBLE_WEIGHTS = {
    "base": get_config_value("forecasting.ensemble_weights.base", 0.7),
    "trend": get_config_value("forecasting.ensemble_weights.trend", 0.25),
    "uncert": get_config_value("forecasting.ensemble_weights.uncert", 0.05),
}


def set_random_seed(seed: int = SEED):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


# Initialize random seed on module import
set_random_seed(SEED)
