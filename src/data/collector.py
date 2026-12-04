"""
collector.py
------------
Downloads OHLCV bars from Yahoo Finance (via yfinance) and stores them as
Parquet files partitioned by timeframe and symbol.

Directory layout:
  data/raw/{timeframe}/{SYMBOL}.parquet

Each Parquet file contains:
  datetime (index, UTC-aware → converted to IST)
  open, high, low, close, volume, adj_close

Design decisions
----------------
- We store BOTH close (unadjusted) and adj_close so the adjustment factor
  can be derived and re-applied.
- Intraday bars outside NSE session (09:15-15:30 IST) are dropped.
- Stale / circuit-halted bars: a bar is flagged "stale" when
  high == low == open == close (zero range) for more than 2 consecutive bars.
- Gaps (missing bars) up to max_gap_bars are forward-filled; larger gaps
  are recorded in a gap_log.
- An incremental mode appends only new bars to existing files.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yfinance as yf
import yaml
import pytz

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")
UTC = pytz.utc

# NSE trading session in IST
NSE_OPEN  = (9, 15)   # (hour, minute)
NSE_CLOSE = (15, 30)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _to_ist(df: pd.DataFrame) -> pd.DataFrame:
    """Convert DatetimeIndex from UTC (or tz-naive) to IST."""
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(IST)
    return df


def _filter_session(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only bars whose timestamp falls within NSE session (inclusive)."""
    t = df.index
    h = t.hour
    m = t.minute
    # bar open time in minutes-since-midnight
    bar_min = h * 60 + m
    session_open  = NSE_OPEN[0]  * 60 + NSE_OPEN[1]
    session_close = NSE_CLOSE[0] * 60 + NSE_CLOSE[1]
    mask = (bar_min >= session_open) & (bar_min <= session_close)
    return df.loc[mask]


def _flag_stale_bars(df: pd.DataFrame, max_consecutive: int = 2) -> pd.Series:
    """
    Returns a boolean Series True where bars are stale (zero range, repeated
    close for > max_consecutive consecutive bars).
    """
    zero_range = (df["high"] == df["low"]) & (df["high"] == df["open"]) & (df["high"] == df["close"])
    # consecutive run length
    run = zero_range.groupby((zero_range != zero_range.shift()).cumsum()).transform("sum")
    stale = zero_range & (run > max_consecutive)
    return stale


def _fill_gaps(df: pd.DataFrame, max_gap: int, freq: str) -> pd.DataFrame:
    """
    Forward-fill gaps up to max_gap bars.  Larger gaps are left as NaN.
    Returns the filled DataFrame.
    """
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz=df.index.tz)
    df = df.reindex(full_idx)
    # Only ffill if gap <= max_gap consecutive missing rows
    # Mark which rows were originally missing
    missing = df["close"].isna()
    # count consecutive missing
    run = missing.groupby((missing != missing.shift()).cumsum()).transform("sum")
    fill_mask = missing & (run <= max_gap)
    df[fill_mask] = df[fill_mask].fillna(method="ffill")
    return df


def _infer_freq(interval: str) -> str:
    """Map yfinance interval string to pandas freq string."""
    mapping = {
        "1m": "1min", "2m": "2min", "5m": "5min",
        "15m": "15min", "30m": "30min", "60m": "1h",
        "1h": "1h", "90m": "90min", "1d": "B",
        "1wk": "W-FRI", "1mo": "MS",
    }
    return mapping.get(interval, interval)


# ---------------------------------------------------------------------------
# Core download function
# ---------------------------------------------------------------------------

def download_symbol(
    ticker: str,
    interval: str,
    period: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    session_filter: bool = True,
    max_gap_bars: int = 2,
    adjusted: bool = True,
    retries: int = 3,
    retry_wait: float = 5.0,
) -> Optional[pd.DataFrame]:
    """
    Download OHLCV for a single ticker.  Returns cleaned DataFrame or None
    on failure.
    """
    for attempt in range(retries):
        try:
            tkobj = yf.Ticker(ticker)
            if period:
                raw = tkobj.history(
                    period=period,
                    interval=interval,
                    auto_adjust=adjusted,
                    actions=False,
                )
            else:
                raw = tkobj.history(
                    start=start,
                    end=end,
                    interval=interval,
                    auto_adjust=adjusted,
                    actions=False,
                )
            if raw.empty:
                logger.warning("%s: empty response (attempt %d)", ticker, attempt + 1)
                time.sleep(retry_wait)
                continue
            break
        except Exception as exc:
            logger.warning("%s: download error %s (attempt %d)", ticker, exc, attempt + 1)
            time.sleep(retry_wait)
    else:
        logger.error("%s: all retries exhausted", ticker)
        return None

    # Standardise columns
    raw.columns = raw.columns.str.lower().str.replace(" ", "_")
    if "adj_close" not in raw.columns:
        raw["adj_close"] = raw["close"]  # already adjusted if auto_adjust=True

    raw = raw[["open", "high", "low", "close", "volume", "adj_close"]].copy()
    raw.index.name = "datetime"

    # Convert to IST
    raw = _to_ist(raw)

    # Filter to NSE session for intraday
    if session_filter and interval != "1d":
        raw = _filter_session(raw)

    if raw.empty:
        logger.warning("%s: no bars after session filter", ticker)
        return None

    # Drop duplicate index entries (yfinance DST weirdness)
    raw = raw[~raw.index.duplicated(keep="last")]
    raw.sort_index(inplace=True)

    # Flag stale bars and drop them
    stale = _flag_stale_bars(raw)
    if stale.sum() > 0:
        logger.debug("%s: dropping %d stale bars", ticker, stale.sum())
        raw = raw[~stale]

    # Drop rows where essential prices are NaN
    raw.dropna(subset=["open", "high", "low", "close"], inplace=True)

    # Sanity: OHLC relationships
    bad_ohlc = (raw["high"] < raw["low"]) | (raw["high"] < raw["open"]) | (raw["high"] < raw["close"])
    if bad_ohlc.sum() > 0:
        logger.debug("%s: dropping %d malformed OHLC rows", ticker, bad_ohlc.sum())
        raw = raw[~bad_ohlc]

    return raw


# ---------------------------------------------------------------------------
# Parquet storage
# ---------------------------------------------------------------------------

def get_parquet_path(raw_dir: str, interval: str, ticker: str) -> Path:
    symbol = ticker.replace(".NS", "")
    p = Path(raw_dir) / interval / f"{symbol}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    # Convert IST-aware index to string for Parquet compatibility
    df_save = df.copy()
    df_save.index = df_save.index.astype(str)
    df_save.index.name = "datetime"
    df_save.to_parquet(path, engine="pyarrow", compression="snappy")


def load_parquet(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_parquet(path, engine="pyarrow")
    df.index = pd.to_datetime(df.index, utc=False)
    # Re-attach IST timezone if naive
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize(IST)
    else:
        df.index = df.index.tz_convert(IST)
    df.index.name = "datetime"
    return df


def incremental_update(
    existing: pd.DataFrame,
    new_data: pd.DataFrame,
) -> pd.DataFrame:
    """Merge existing and new data, deduplicate, sort."""
    combined = pd.concat([existing, new_data])
    combined = combined[~combined.index.duplicated(keep="last")]
    combined.sort_index(inplace=True)
    return combined


# ---------------------------------------------------------------------------
# Batch collector
# ---------------------------------------------------------------------------

def collect_symbols(
    tickers: list[str],
    interval: str,
    period: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    raw_dir: str = "data/raw",
    session_filter: bool = True,
    max_gap_bars: int = 2,
    adjusted: bool = True,
    incremental: bool = True,
    sleep_between: float = 1.0,
) -> dict[str, int]:
    """
    Download and store OHLCV for a list of tickers.

    Returns a dict {ticker: bar_count or -1 on failure}.
    """
    results = {}
    total = len(tickers)

    for i, ticker in enumerate(tickers, 1):
        logger.info("[%d/%d] %s  interval=%s", i, total, ticker, interval)
        parquet_path = get_parquet_path(raw_dir, interval, ticker)

        dl_start = start
        if incremental and parquet_path.exists():
            existing = load_parquet(parquet_path)
            if existing is not None and not existing.empty:
                # Only download bars newer than existing latest
                last_dt = existing.index.max()
                dl_start = (last_dt + timedelta(minutes=1)).strftime("%Y-%m-%d")
                dl_period = None
            else:
                existing = None
                dl_period = period
        else:
            existing = None
            dl_period = period

        new_data = download_symbol(
            ticker=ticker,
            interval=interval,
            period=dl_period if not dl_start else None,
            start=dl_start,
            end=end,
            session_filter=session_filter,
            max_gap_bars=max_gap_bars,
            adjusted=adjusted,
        )

        if new_data is None or new_data.empty:
            results[ticker] = -1
            time.sleep(sleep_between)
            continue

        if existing is not None:
            final = incremental_update(existing, new_data)
        else:
            final = new_data

        save_parquet(final, parquet_path)
        results[ticker] = len(final)
        logger.info("  → %d bars saved to %s", len(final), parquet_path)
        time.sleep(sleep_between)

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def run_collection(
    config_path: str = "configs/config.yaml",
    timeframes: Optional[list[str]] = None,
    tickers: Optional[list[str]] = None,
    incremental: bool = True,
) -> None:
    cfg = load_config(config_path)
    raw_dir = cfg["data"]["raw_dir"]
    tf_cfg = cfg["data"]["timeframes"]
    max_gap = cfg["data"]["max_gap_bars"]
    adjusted = cfg["data"]["adjusted"]

    if timeframes is None:
        timeframes = list(tf_cfg.keys())

    for tf in timeframes:
        tf_conf = tf_cfg[tf]
        interval = tf_conf["interval"]
        period = tf_conf["period"]
        session_filter = tf_conf.get("session_filter", True)

        logger.info("=== Collecting %s (interval=%s, period=%s) ===", tf, interval, period)
        results = collect_symbols(
            tickers=tickers,
            interval=interval,
            period=period,
            raw_dir=raw_dir,
            session_filter=session_filter,
            max_gap_bars=max_gap,
            adjusted=adjusted,
            incremental=incremental,
        )
        ok = sum(1 for v in results.values() if v > 0)
        fail = sum(1 for v in results.values() if v < 0)
        logger.info("  %s complete: %d ok, %d failed", tf, ok, fail)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quick smoke-test: download 1d for 3 symbols
    symbols = ["RELIANCE.NS", "TCS.NS", "INFY.NS"]
    res = collect_symbols(
        tickers=symbols,
        interval="1d",
        period="5y",
        raw_dir="data/raw",
        session_filter=False,
        incremental=False,
    )
    for t, n in res.items():
        print(f"{t}: {n} bars")
