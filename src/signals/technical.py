"""
technical.py
------------
Technical signal generation for NiftyPulse.

Point 1 of professor's spec: "When to Buy"
  - Short-term trend : 5 SMA & 20 SMA crossover
  - Long-term trend  : 50 SMA & 200 SMA crossover
  - Volume confirmation: volume > 1.5x 20-bar average on signal bar

Covers all 4 timeframes: 5m, 15m, 1h, 1d
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import yfinance as yf
import logging

log = logging.getLogger(__name__)

TF_MAP = {
    "5m" : {"interval": "5m",  "period": "5d"},
    "15m": {"interval": "15m", "period": "5d"},
    "1h" : {"interval": "1h",  "period": "30d"},
    "1d" : {"interval": "1d",  "period": "2y"},
}

SIGNAL_LABELS = {
    "golden_cross_short" : "🟢 Golden Cross (5/20 SMA)",
    "death_cross_short"  : "🔴 Death Cross (5/20 SMA)",
    "golden_cross_long"  : "🟢 Golden Cross (50/200 SMA)",
    "death_cross_long"   : "🔴 Death Cross (50/200 SMA)",
    "vol_breakout"       : "📈 Volume Breakout",
    "none"               : "—",
}


def compute_sma_signals(df: pd.DataFrame) -> dict:
    """
    Given an OHLCV DataFrame, compute SMA crossover signals.

    Returns dict with:
        sma5, sma20, sma50, sma200       : latest SMA values
        short_trend  : "bullish" | "bearish" | "neutral"
        long_trend   : "bullish" | "bearish" | "neutral"
        signal       : signal label string
        vol_confirm  : bool — volume > 1.5x 20-bar avg on last bar
        crossover_bars_ago : how many bars since the last crossover
    """
    close  = df["close"] if "close" in df.columns else df["Close"]
    volume = df["volume"] if "volume" in df.columns else df["Volume"]

    close  = close.astype(float).dropna()
    volume = volume.astype(float).replace(0, np.nan)

    n = len(close)
    result = {
        "sma5": np.nan, "sma20": np.nan, "sma50": np.nan, "sma200": np.nan,
        "short_trend": "neutral", "long_trend": "neutral",
        "signal": "none", "vol_confirm": False, "crossover_bars_ago": None,
        "close": float(close.iloc[-1]) if n > 0 else np.nan,
        "n_bars": n,
    }

    if n < 5:
        return result

    sma5   = close.rolling(5,   min_periods=5).mean()
    sma20  = close.rolling(20,  min_periods=20).mean()
    sma50  = close.rolling(50,  min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()

    result["sma5"]   = float(sma5.iloc[-1])  if not np.isnan(sma5.iloc[-1])   else np.nan
    result["sma20"]  = float(sma20.iloc[-1]) if not np.isnan(sma20.iloc[-1])  else np.nan
    result["sma50"]  = float(sma50.iloc[-1]) if not np.isnan(sma50.iloc[-1])  else np.nan
    result["sma200"] = float(sma200.iloc[-1])if not np.isnan(sma200.iloc[-1]) else np.nan

    # Short-term trend: 5 SMA vs 20 SMA
    if not np.isnan(result["sma5"]) and not np.isnan(result["sma20"]):
        if result["sma5"] > result["sma20"]:
            result["short_trend"] = "bullish"
        elif result["sma5"] < result["sma20"]:
            result["short_trend"] = "bearish"

    # Long-term trend: 50 SMA vs 200 SMA
    if not np.isnan(result["sma50"]) and not np.isnan(result["sma200"]):
        if result["sma50"] > result["sma200"]:
            result["long_trend"] = "bullish"
        elif result["sma50"] < result["sma200"]:
            result["long_trend"] = "bearish"

    # Detect crossover in last 5 bars (fresh signal)
    signal = "none"
    crossover_bars_ago = None
    lookback = min(5, n - 1)

    if n >= 20:
        for k in range(lookback, 0, -1):
            prev_5  = sma5.iloc[-(k+1)]
            curr_5  = sma5.iloc[-k]
            prev_20 = sma20.iloc[-(k+1)]
            curr_20 = sma20.iloc[-k]
            if any(np.isnan([prev_5, curr_5, prev_20, curr_20])):
                continue
            if prev_5 <= prev_20 and curr_5 > curr_20:
                signal = "golden_cross_short"
                crossover_bars_ago = k
                break
            if prev_5 >= prev_20 and curr_5 < curr_20:
                signal = "death_cross_short"
                crossover_bars_ago = k
                break

    if signal == "none" and n >= 200:
        for k in range(lookback, 0, -1):
            prev_50  = sma50.iloc[-(k+1)]
            curr_50  = sma50.iloc[-k]
            prev_200 = sma200.iloc[-(k+1)]
            curr_200 = sma200.iloc[-k]
            if any(np.isnan([prev_50, curr_50, prev_200, curr_200])):
                continue
            if prev_50 <= prev_200 and curr_50 > curr_200:
                signal = "golden_cross_long"
                crossover_bars_ago = k
                break
            if prev_50 >= prev_200 and curr_50 < curr_200:
                signal = "death_cross_long"
                crossover_bars_ago = k
                break

    result["signal"] = signal
    result["crossover_bars_ago"] = crossover_bars_ago

    # Volume confirmation: last bar volume > 1.5× 20-bar average
    vol_avg = volume.rolling(20, min_periods=5).mean()
    if not np.isnan(vol_avg.iloc[-1]) and not np.isnan(volume.iloc[-1]):
        result["vol_confirm"] = bool(volume.iloc[-1] > 1.5 * vol_avg.iloc[-1])
        result["vol_ratio"]   = float(volume.iloc[-1] / vol_avg.iloc[-1])
    else:
        result["vol_ratio"] = np.nan

    return result


def fetch_and_signal(ticker: str, tf: str = "1d") -> dict:
    """
    Fetch latest OHLCV for `ticker` at `tf` and compute SMA signals.
    Returns the signal dict with ticker and tf added.
    """
    cfg = TF_MAP.get(tf, TF_MAP["1d"])
    try:
        raw = yf.download(
            ticker, interval=cfg["interval"], period=cfg["period"],
            auto_adjust=True, progress=False, timeout=10,
        )
        if raw.empty or len(raw) < 5:
            return {"ticker": ticker, "tf": tf, "error": "no data", "signal": "none"}

        raw.columns = [c.lower() if isinstance(c, str) else c[0].lower()
                       for c in raw.columns]
        sig = compute_sma_signals(raw)
        sig["ticker"] = ticker
        sig["tf"]     = tf
        return sig
    except Exception as e:
        return {"ticker": ticker, "tf": tf, "error": str(e), "signal": "none"}


def scan_universe(
    tickers: list[str],
    tf: str = "1d",
    filter_signal: str | None = None,
    require_vol_confirm: bool = False,
    max_workers: int = 10,
) -> pd.DataFrame:
    """
    Scan a list of tickers and return a DataFrame of signals.

    filter_signal : only return rows with this signal type
                    ("golden_cross_short", "golden_cross_long", etc.)
                    None = return all
    require_vol_confirm : if True, only return volume-confirmed signals
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fetch_and_signal, t, tf): t for t in tickers}
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception:
                pass

    df = pd.DataFrame(results)
    if df.empty:
        return df

    if filter_signal:
        df = df[df["signal"] == filter_signal]
    if require_vol_confirm:
        df = df[df["vol_confirm"] == True]

    # Sort: golden crosses first, then by vol_ratio descending
    signal_order = {
        "golden_cross_short": 0, "golden_cross_long": 1,
        "vol_breakout": 2, "none": 3,
        "death_cross_short": 4, "death_cross_long": 5,
    }
    df["signal_rank"] = df["signal"].map(signal_order).fillna(99)
    df = df.sort_values(["signal_rank", "vol_ratio"],
                        ascending=[True, False]).drop(columns="signal_rank")
    return df.reset_index(drop=True)
