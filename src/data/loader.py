"""Data loading utilities for FPT stock data."""

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.utils.helpers import get_logger

logger = get_logger(__name__)


def load_fpt_data(
    filepath: Union[str, Path],
    parse_dates: bool = True,
    sort_by_time: bool = True,
) -> pd.DataFrame:
    """Load FPT stock data from CSV file.

    Args:
        filepath: Path to CSV file
        parse_dates: Whether to parse time column as datetime
        sort_by_time: Whether to sort data by time

    Returns:
        DataFrame with FPT stock data

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If required columns are missing

    Examples:
        >>> df = load_fpt_data('data/raw/FPT_train.csv')
        >>> print(df.columns)
        >>> print(df.shape)
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    logger.info(f"Loading data from {filepath}")

    # Load CSV
    df = pd.read_csv(filepath)

    # Validate required columns
    required_cols = ["time", "close"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Parse dates
    if parse_dates and "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")

        # Report any parsing issues
        n_bad_dates = df["time"].isna().sum()
        if n_bad_dates > 0:
            logger.warning(f"Found {n_bad_dates} rows with unparseable dates")
            df = df.dropna(subset=["time"])

    # Sort by time
    if sort_by_time and "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)

    logger.info(
        f"Loaded {len(df)} rows | "
        f"Date range: {df['time'].min()} to {df['time'].max()}"
    )

    return df


def save_forecast(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    include_index: bool = False,
):
    """Save forecast results to CSV.

    Args:
        df: DataFrame with forecast results
        output_path: Path to save CSV
        include_index: Whether to include index in CSV
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=include_index)
    logger.info(f"Saved forecast to {output_path}")


def create_submission(
    forecast_df: pd.DataFrame,
    output_path: Union[str, Path],
    price_column: str = "central_det",
    n_days: Optional[int] = None,
):
    """Create submission file from forecast.

    Args:
        forecast_df: DataFrame with forecast results
        output_path: Path to save submission CSV
        price_column: Column name containing price predictions
        n_days: Number of days to include (None for all)

    Returns:
        Submission DataFrame
    """
    if price_column not in forecast_df.columns:
        raise ValueError(f"Column '{price_column}' not found in forecast DataFrame")

    # Create submission format
    if n_days is not None:
        forecast_df = forecast_df.head(n_days)

    submission = pd.DataFrame({
        "id": range(1, len(forecast_df) + 1),
        "close": forecast_df[price_column].values
    })

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    logger.info(f"Created submission file: {output_path} ({len(submission)} rows)")

    return submission
