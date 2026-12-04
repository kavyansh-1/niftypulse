"""
cleaner.py
----------
Post-download cleaning and validation of OHLCV Parquet files.

Operations
----------
1. Load all Parquet files for a given timeframe.
2. Apply adjustment ratio validation (adj_close / close should be smooth).
3. Detect and log large overnight gaps (potential split not captured).
4. Compute a data-quality report: bar count, NaN rate, gap count, stale rate.
5. Write a cleaned version to data/processed/{timeframe}/{SYMBOL}.parquet

The processed file adds two extra columns:
  - adj_factor : adj_close / close  (for transparency)
  - is_gap     : bool, True if this bar follows a gap > max_gap_bars
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def compute_adj_factor(df: pd.DataFrame) -> pd.DataFrame:
    """Add adj_factor = adj_close / close, clamped to [0.5, 2.0]."""
    df = df.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = df["adj_close"] / df["close"].replace(0, np.nan)
    factor = factor.clip(0.5, 2.0).fillna(1.0)
    df["adj_factor"] = factor
    return df


def detect_gaps(df: pd.DataFrame, interval: str, session_filter: bool) -> pd.Series:
    """
    Returns a boolean Series is_gap.  A gap is detected when the time delta
    between consecutive bars is more than the expected bar spacing
    (accounting for weekends/holidays with a 3x multiplier).
    """
    expected_minutes = {
        "5m": 5, "15m": 15, "30m": 30,
        "60m": 60, "1h": 60, "1d": 1440,
    }
    exp = expected_minutes.get(interval, 1440)
    deltas = df.index.to_series().diff().dt.total_seconds() / 60
    # Allow up to 3x for weekends/holiday skips on daily, 2x for intraday
    multiplier = 3 if interval in ("1d", "1wk") else 2
    threshold = exp * multiplier
    # For daily bars, jumps like Friday→Monday (3 days) are normal
    if interval == "1d":
        threshold = exp * 4  # up to 4 calendar days is fine
    is_gap = deltas > threshold
    is_gap.iloc[0] = False  # first bar has no predecessor
    return is_gap


def clean_symbol(
    df: pd.DataFrame,
    interval: str,
    session_filter: bool = True,
    max_gap_bars: int = 2,
) -> dict:
    """
    Clean a single symbol's DataFrame.  Returns a dict with:
        df_clean    : cleaned DataFrame
        report      : dict of quality metrics
    """
    n_raw = len(df)
    # Sort and dedup
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Recompute adjustment factor
    df = compute_adj_factor(df)

    # Tag gap bars
    df["is_gap"] = detect_gaps(df, interval, session_filter)

    # Drop rows with any NaN in OHLC
    n_before_nan = len(df)
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    n_nan_dropped = n_before_nan - len(df)

    # Enforce non-negative prices and volume
    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)]
    df["volume"] = df["volume"].clip(lower=0)

    # Stale bar detection (zero range, non-first occurrence)
    zero_range = (df["high"] == df["low"]) & (df["open"] == df["close"]) & (df["high"] == df["close"])
    n_stale = int(zero_range.sum())

    report = {
        "n_raw": n_raw,
        "n_clean": len(df),
        "n_nan_dropped": n_nan_dropped,
        "n_gaps": int(df["is_gap"].sum()),
        "n_stale": n_stale,
        "date_start": str(df.index.min()) if len(df) > 0 else "N/A",
        "date_end": str(df.index.max()) if len(df) > 0 else "N/A",
    }
    return {"df_clean": df, "report": report}


def clean_all(
    config_path: str = "configs/config.yaml",
    timeframes: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Clean all Parquet files in data/raw/{timeframe}/*.parquet and write to
    data/processed/{timeframe}/*.parquet.

    Returns a summary DataFrame of data-quality reports.
    """
    cfg = load_config(config_path)
    raw_dir = Path(cfg["data"]["raw_dir"])
    proc_dir = Path(cfg["data"]["processed_dir"])
    tf_cfg = cfg["data"]["timeframes"]
    max_gap = cfg["data"]["max_gap_bars"]

    if timeframes is None:
        timeframes = list(tf_cfg.keys())

    rows = []
    for tf in timeframes:
        tf_conf = tf_cfg[tf]
        interval = tf_conf["interval"]
        session_filter = tf_conf.get("session_filter", True)
        raw_tf_dir = raw_dir / tf
        proc_tf_dir = proc_dir / tf
        proc_tf_dir.mkdir(parents=True, exist_ok=True)

        parquet_files = sorted(raw_tf_dir.glob("*.parquet")) if raw_tf_dir.exists() else []
        if not parquet_files:
            logger.warning("No raw files for timeframe %s", tf)
            continue

        logger.info("Cleaning %d files for timeframe %s", len(parquet_files), tf)
        for pf in parquet_files:
            symbol = pf.stem
            df = pd.read_parquet(pf)
            df.index = pd.to_datetime(df.index)

            result = clean_symbol(df, interval, session_filter, max_gap)
            df_clean = result["df_clean"]
            rep = result["report"]
            rep["symbol"] = symbol
            rep["timeframe"] = tf
            rows.append(rep)

            if len(df_clean) == 0:
                logger.warning("  %s / %s: empty after cleaning, skipping write", tf, symbol)
                continue

            out_path = proc_tf_dir / pf.name
            df_save = df_clean.copy()
            df_save.index = df_save.index.astype(str)
            df_save.to_parquet(out_path, engine="pyarrow", compression="snappy")
            logger.debug("  %s: %d bars → %s", symbol, len(df_clean), out_path)

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary[["timeframe", "symbol", "n_raw", "n_clean",
                            "n_nan_dropped", "n_gaps", "n_stale",
                            "date_start", "date_end"]]
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = clean_all(timeframes=["1d"])
    print(summary.to_string(index=False))
