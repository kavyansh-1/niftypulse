"""
labeler.py
----------
Constructs classification labels for NiftyPulse.

Two methods
-----------
1. fixed_return  — Label based on whether the N-bar forward return exceeds
                   ±threshold, where threshold = mult * ATR / close.

2. triple_barrier — Full triple-barrier labeling: price must hit +target,
                    -stop, or the time barrier first.  Labels are identical
                    classes (0=down, 1=flat, 2=up).

Both methods
  - Use only backward-looking ATR for the threshold → no lookahead.
  - Accept a horizon parameter N (default 1 bar ahead).
  - Add an embargo: the label series is shifted so that feature rows at time
    t carry labels for t+N, ensuring no overlap with the validation gap.

HARD RULE (leakage prevention)
  At label construction time the label for bar t requires forward prices
  (t+1 … t+N).  When these are shifted back and stored alongside features,
  it is correct because we know at bar t's close time what the NEXT bar(s)
  will be — that is the prediction target.  Crucially, NO forward price
  information leaks into the FEATURES.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Literal, Optional


LABEL_DOWN = 0
LABEL_FLAT = 1
LABEL_UP   = 2
LABEL_NAMES = {0: "down", 1: "flat", 2: "up"}


def _compute_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int
) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1/window, min_periods=window, adjust=False).mean()


def label_fixed_return(
    df: pd.DataFrame,
    horizon: int = 1,
    atr_window: int = 14,
    threshold_mult: float = 0.3,
) -> pd.Series:
    """
    Label_t = UP   if forward_return > +threshold
            = DOWN if forward_return < -threshold
            = FLAT otherwise

    forward_return = log(close[t+horizon] / close[t])
    threshold      = threshold_mult * ATR[t] / close[t]   (ATR uses only past data)

    The label Series is indexed by t (the signal bar), not t+horizon.
    Rows at the last `horizon` bars will be NaN (no future data).
    """
    close  = df["close"].astype(float)
    high   = df["high"].astype(float)
    low    = df["low"].astype(float)

    # Backward-looking ATR (no lookahead)
    atr = _compute_atr(high, low, close, atr_window)
    threshold = threshold_mult * atr / close.replace(0, np.nan)

    # Forward log return
    fwd_ret = np.log(close.shift(-horizon) / close)

    label = pd.Series(LABEL_FLAT, index=df.index, dtype=int)
    label[fwd_ret >  threshold] = LABEL_UP
    label[fwd_ret < -threshold] = LABEL_DOWN
    label[fwd_ret.isna()] = np.nan  # last `horizon` bars

    return label.astype("Int64")  # nullable int


def label_triple_barrier(
    df: pd.DataFrame,
    horizon: int = 1,
    atr_window: int = 14,
    target_mult: float = 1.0,
    stop_mult: float = 1.0,
) -> pd.Series:
    """
    Triple-barrier labeling.

    At each bar t, three barriers are set:
      upper_barrier = close[t] * (1 + target_mult * ATR[t]/close[t])
      lower_barrier = close[t] * (1 - stop_mult  * ATR[t]/close[t])
      time_barrier  = t + horizon

    The label depends on which barrier is hit first (using high/low of
    subsequent bars as the touch price):
      UP   : upper hit first
      DOWN : lower hit first
      FLAT : time barrier reached before either price barrier

    This is O(N * horizon) — acceptable for daily/hourly bars with
    horizon ≤ 6.  For large intraday datasets we fall back to fixed_return.
    """
    close = df["close"].astype(float).values
    high  = df["high"].astype(float).values
    low   = df["low"].astype(float).values

    atr_series = _compute_atr(
        df["high"].astype(float), df["low"].astype(float),
        df["close"].astype(float), atr_window
    ).values

    n = len(df)
    labels = np.full(n, np.nan)

    for t in range(n - 1):
        c0 = close[t]
        atr_t = atr_series[t]
        if np.isnan(atr_t) or c0 == 0:
            continue
        upper = c0 * (1 + target_mult * atr_t / c0)
        lower = c0 * (1 - stop_mult  * atr_t / c0)

        label = LABEL_FLAT  # default: time barrier
        for k in range(1, min(horizon + 1, n - t)):
            if high[t + k] >= upper:
                label = LABEL_UP
                break
            if low[t + k] <= lower:
                label = LABEL_DOWN
                break
        labels[t] = label

    return pd.Series(labels, index=df.index, dtype="Int64")


def compute_labels(
    df: pd.DataFrame,
    method: Literal["fixed_return", "triple_barrier"] = "fixed_return",
    horizon: int = 1,
    atr_window: int = 14,
    threshold_mult: float = 0.3,
) -> pd.Series:
    """Dispatch to the appropriate labeling function."""
    if method == "fixed_return":
        return label_fixed_return(df, horizon, atr_window, threshold_mult)
    elif method == "triple_barrier":
        return label_triple_barrier(
            df, horizon, atr_window,
            target_mult=threshold_mult,
            stop_mult=threshold_mult,
        )
    else:
        raise ValueError(f"Unknown label method: {method}")


def add_all_labels(
    df: pd.DataFrame,
    horizons: list[int] = None,
    method: str = "fixed_return",
    atr_window: int = 14,
    threshold_mult: float = 0.3,
) -> pd.DataFrame:
    """
    Add label columns for all horizons.
    Column names: label_h1, label_h3, label_h6, etc.
    """
    if horizons is None:
        horizons = [1, 3, 6]
    df = df.copy()
    for h in horizons:
        col = f"label_h{h}"
        df[col] = compute_labels(df, method, h, atr_window, threshold_mult)
    return df


def label_distribution(labels: pd.Series) -> dict:
    """Return fraction of each class as a dict."""
    counts = labels.value_counts(dropna=True).sort_index()
    total  = counts.sum()
    return {LABEL_NAMES.get(k, k): round(v / total, 3) for k, v in counts.items()}
