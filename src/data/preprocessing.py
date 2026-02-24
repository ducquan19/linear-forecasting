"""Data preprocessing and validation for FPT stock data."""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.utils.helpers import get_logger

logger = get_logger(__name__)


@dataclass
class PreprocessingReport:
    """Report of preprocessing operations."""

    n_rows_raw: int
    n_rows_after_time_parse: int
    n_bad_time: int
    n_dup_days_removed: int
    n_bad_close_before: int
    has_ohlc: bool
    n_bad_high_before: int
    n_bad_low_before: int
    has_volume: bool
    n_bad_volume_before: int
    do_clip: bool
    clip_logret: float
    n_returns_clipped: int
    final_shape: Tuple[int, int]
    final_range: Tuple[pd.Timestamp, pd.Timestamp]

    def print_summary(self):
        """Print preprocessing summary."""
        logger.info("========== PREPROCESSING REPORT ==========")
        logger.info(f"Raw rows: {self.n_rows_raw}")
        logger.info(
            f"Bad time: {self.n_bad_time} | "
            f"Duplicates removed: {self.n_dup_days_removed}"
        )
        logger.info(
            f"Bad close (NaN/<=0) before fill: {self.n_bad_close_before}"
        )

        if self.has_ohlc:
            logger.info(
                f"OHLC issues before projection: "
                f"bad_high={self.n_bad_high_before}, "
                f"bad_low={self.n_bad_low_before}"
            )

        if self.has_volume:
            logger.info(
                f"Bad volume (NaN/<0) before fill: {self.n_bad_volume_before}"
            )

        if self.do_clip:
            logger.info(
                f"Clipped extreme 1d log-returns: {self.n_returns_clipped} "
                f"(threshold=±{self.clip_logret})"
            )

        logger.info(
            f"Final: shape={self.final_shape} | "
            f"range={self.final_range[0].date()} -> {self.final_range[1].date()}"
        )
        logger.info("==========================================")


class FPTDataPreprocessor:
    """Preprocessor for FPT stock data with validation and cleaning.

    This class handles:
    - Time series validation and cleaning
    - OHLCV sanity checks and corrections
    - Missing value handling
    - Outlier detection and clipping

    Attributes:
        clip_logret: Maximum absolute log return (anti-spike)
        do_clip: Whether to clip extreme returns
    """

    def __init__(
        self,
        clip_logret: float = 0.20,
        do_clip: bool = True,
    ):
        """Initialize preprocessor.

        Args:
            clip_logret: Maximum absolute daily log return for clipping
            do_clip: Whether to apply return clipping
        """
        self.clip_logret = clip_logret
        self.do_clip = do_clip

    def fit_transform(
        self,
        df_raw: pd.DataFrame,
        verbose: bool = True
    ) -> Tuple[pd.DataFrame, PreprocessingReport]:
        """Preprocess FPT training data.

        Args:
            df_raw: Raw DataFrame with OHLCV data
            verbose: Whether to print detailed report

        Returns:
            Tuple of (cleaned DataFrame, preprocessing report)
        """
        df = df_raw.copy()

        # (1) Parse time and remove duplicates
        df, n_bad_time, n_dup = self._clean_time_axis(df)
        n_rows_after_time = len(df)

        # (2) Ensure numeric OHLCV
        df = self._ensure_numeric(df)

        # (3) Sanity checks (count issues before fixing)
        has_ohlc = self._has_ohlc(df)
        has_volume = self._has_volume(df)

        n_bad_close = self._count_bad_close(df)
        n_bad_high = self._count_bad_high(df) if has_ohlc else 0
        n_bad_low = self._count_bad_low(df) if has_ohlc else 0
        n_bad_vol = self._count_bad_volume(df) if has_volume else 0

        # (4) Fix OHLC constraints
        if has_ohlc:
            df = self._fix_ohlc(df)

        if has_volume:
            df = self._fix_volume(df)

        # (5) Handle missing values
        df = self._handle_missing(df)

        # (6) Optional return clipping
        n_clipped = 0
        if self.do_clip and len(df) >= 3:
            df, n_clipped = self._clip_returns(df)

            # Re-project OHLC after clipping
            if has_ohlc:
                df = self._reproject_ohlc_after_clip(df)

        # Create report
        report = PreprocessingReport(
            n_rows_raw=len(df_raw),
            n_rows_after_time_parse=n_rows_after_time,
            n_bad_time=n_bad_time,
            n_dup_days_removed=n_dup,
            n_bad_close_before=n_bad_close,
            has_ohlc=has_ohlc,
            n_bad_high_before=n_bad_high,
            n_bad_low_before=n_bad_low,
            has_volume=has_volume,
            n_bad_volume_before=n_bad_vol,
            do_clip=self.do_clip,
            clip_logret=self.clip_logret,
            n_returns_clipped=n_clipped,
            final_shape=df.shape,
            final_range=(df["time"].min(), df["time"].max()),
        )

        if verbose:
            report.print_summary()

        return df, report

    def _clean_time_axis(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, int, int]:
        """Clean time axis: parse, sort, remove duplicates."""
        if "time" not in df.columns:
            raise ValueError("Missing column: time")

        # Parse time
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        n_bad_time = int(df["time"].isna().sum())
        df = df.dropna(subset=["time"])

        # Sort
        df = df.sort_values("time").reset_index(drop=True)

        # Remove duplicates
        n_dup = int(df.duplicated(subset=["time"]).sum())
        df = df.drop_duplicates(subset=["time"], keep="last")
        df = df.reset_index(drop=True)

        return df, n_bad_time, n_dup

    def _ensure_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure OHLCV columns are numeric."""
        numeric_cols = ["open", "high", "low", "close", "volume"]

        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def _has_ohlc(self, df: pd.DataFrame) -> bool:
        """Check if DataFrame has OHLC columns."""
        return all(c in df.columns for c in ["open", "high", "low", "close"])

    def _has_volume(self, df: pd.DataFrame) -> bool:
        """Check if DataFrame has volume column."""
        return "volume" in df.columns

    def _count_bad_close(self, df: pd.DataFrame) -> int:
        """Count invalid close prices."""
        bad = df["close"].isna() | (df["close"] <= 0)
        return int(bad.sum())

    def _count_bad_high(self, df: pd.DataFrame) -> int:
        """Count invalid high prices."""
        max_oc = df[["open", "close"]].max(axis=1)
        bad = df["high"].isna() | (df["high"] < max_oc)
        return int(bad.sum())

    def _count_bad_low(self, df: pd.DataFrame) -> int:
        """Count invalid low prices."""
        min_oc = df[["open", "close"]].min(axis=1)
        bad = df["low"].isna() | (df["low"] > min_oc)
        return int(bad.sum())

    def _count_bad_volume(self, df: pd.DataFrame) -> int:
        """Count invalid volume values."""
        bad = df["volume"].isna() | (df["volume"] < 0)
        return int(bad.sum())

    def _fix_ohlc(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix OHLC constraint violations."""
        # high >= max(open, close)
        df["high"] = np.maximum(
            df["high"],
            df[["open", "close"]].max(axis=1)
        )

        # low <= min(open, close)
        df["low"] = np.minimum(
            df["low"],
            df[["open", "close"]].min(axis=1)
        )

        return df

    def _fix_volume(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix negative volume values."""
        df.loc[df["volume"] < 0, "volume"] = np.nan
        return df

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values with forward/backward fill."""
        numeric_cols = [
            c for c in ["open", "high", "low", "close", "volume"]
            if c in df.columns
        ]

        if numeric_cols:
            df[numeric_cols] = df[numeric_cols].ffill().bfill()

        # Drop if still invalid close
        df = df.dropna(subset=["close"])
        df = df[df["close"] > 0]
        df = df.reset_index(drop=True)

        return df

    def _clip_returns(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, int]:
        """Clip extreme 1-day log returns."""
        close = df["close"].values.astype(float)
        logp = np.log(close + 1e-8)
        ret1 = np.diff(logp, prepend=logp[0])

        # Clip returns
        ret1_clip = np.clip(ret1, -self.clip_logret, self.clip_logret)
        n_clipped = int(np.sum(ret1 != ret1_clip))

        if n_clipped > 0:
            # Reconstruct prices from clipped returns
            logp2 = np.empty_like(logp)
            logp2[0] = logp[0]
            for i in range(1, len(logp2)):
                logp2[i] = logp2[i - 1] + ret1_clip[i]

            df["close"] = np.exp(logp2)

        return df, n_clipped

    def _reproject_ohlc_after_clip(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reproject OHLC to be consistent after return clipping."""
        # Simple approach: set open to previous close
        df["open"] = df["close"].shift(1).fillna(df["close"])

        # Ensure high/low constraints
        df["high"] = np.maximum(
            df["high"],
            df[["open", "close"]].max(axis=1)
        )
        df["low"] = np.minimum(
            df["low"],
            df[["open", "close"]].min(axis=1)
        )

        return df


def preprocess_fpt_train(
    df_raw: pd.DataFrame,
    clip_logret: float = 0.20,
    do_clip: bool = True,
    verbose: bool = True
) -> Tuple[pd.DataFrame, PreprocessingReport]:
    """Convenience function to preprocess FPT training data.

    Args:
        df_raw: Raw DataFrame with OHLCV data
        clip_logret: Maximum absolute daily log return
        do_clip: Whether to clip extreme returns
        verbose: Whether to print report

    Returns:
        Tuple of (cleaned DataFrame, preprocessing report)
    """
    preprocessor = FPTDataPreprocessor(
        clip_logret=clip_logret,
        do_clip=do_clip
    )

    return preprocessor.fit_transform(df_raw, verbose=verbose)
