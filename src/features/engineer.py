"""
engineer.py
-----------
Feature engineering for NiftyPulse.

All features are computed strictly from data available at bar close — no
lookahead.  Rolling/expanding statistics use only past observations.

Feature groups
--------------
1. Multi-horizon log returns   : ret_1, ret_3, ret_5, ret_10, ret_20
2. Rolling volatility          : vol_20, parkinson_vol, gk_vol
3. Volume features             : vol_z20, vol_ratio5, volume_pct_change
4. VWAP distance               : vwap_dist (close vs rolling VWAP)
5. Range / ATR ratios          : hl_range, atr14, range_atr_ratio
6. Gap from previous close     : overnight_gap
7. Time features               : minute_of_day, hour_of_day, day_of_week
8. RSI (momentum proxy)        : rsi14
9. Trend features              : ma_ratio20, ma_ratio50
10. Cross-sectional ranks      : cs_rank_ret1, cs_rank_vol_z  (added externally)
11. Beta vs market             : computed after joining with index data
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log_return(close: pd.Series, periods: int) -> pd.Series:
    """Backward-looking log return over `periods` bars."""
    return np.log(close / close.shift(periods))


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _true_range(high: pd.Series, low: pd.Series, prev_close: pd.Series) -> pd.Series:
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    tr = _true_range(high, low, close.shift(1))
    return tr.ewm(alpha=1/window, min_periods=window, adjust=False).mean()


def _parkinson_vol(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    """Parkinson (1980) range-based volatility estimator."""
    log_hl = np.log(high / low.replace(0, np.nan))
    pk = (log_hl ** 2 / (4 * np.log(2))).rolling(window, min_periods=window // 2).mean()
    return np.sqrt(pk)


def _garman_klass_vol(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, window: int
) -> pd.Series:
    """Garman-Klass (1980) OHLC volatility estimator."""
    log_hl = np.log(high / low.replace(0, np.nan))
    log_co = np.log(close / open_.replace(0, np.nan))
    gk = (0.5 * log_hl**2 - (2*np.log(2)-1) * log_co**2).rolling(window, min_periods=window // 2).mean()
    return np.sqrt(gk.clip(lower=0))


def _rolling_vwap(close: pd.Series, volume: pd.Series, window: int) -> pd.Series:
    """Rolling VWAP over last `window` bars."""
    tpv = close * volume  # close used as typical price proxy for daily
    return tpv.rolling(window, min_periods=1).sum() / volume.rolling(window, min_periods=1).sum()


def _volume_zscore(volume: pd.Series, window: int) -> pd.Series:
    mu = volume.rolling(window, min_periods=window // 2).mean()
    sigma = volume.rolling(window, min_periods=window // 2).std()
    return (volume - mu) / sigma.replace(0, np.nan)


# ---------------------------------------------------------------------------
# Main feature function
# ---------------------------------------------------------------------------

def compute_features(
    df: pd.DataFrame,
    return_horizons: list[int] = None,
    vol_window: int = 20,
    volume_z_window: int = 20,
    vwap_window: int = 20,
    atr_window: int = 14,
    is_intraday: bool = False,
) -> pd.DataFrame:
    """
    Compute all single-stock features.  Input df must have columns:
        open, high, low, close, volume  (adj_close optional)
    with a DatetimeIndex (IST-aware).

    Returns the same-length DataFrame with feature columns appended.
    Features that require more history than available are NaN for early bars.
    No lookahead: every feature at bar t uses only close[t] and earlier.
    """
    if return_horizons is None:
        return_horizons = [1, 3, 5, 10, 20]

    feat = pd.DataFrame(index=df.index)

    close  = df["close"].astype(float)
    open_  = df["open"].astype(float)
    high   = df["high"].astype(float)
    low    = df["low"].astype(float)
    volume = df["volume"].astype(float).replace(0, np.nan)

    # 1. Multi-horizon log returns (backward)
    for h in return_horizons:
        feat[f"ret_{h}"] = _log_return(close, h)

    # 1b. Forward 1-bar return for IC computation (leakage-safe: used only for validation metrics)
    feat["fwd_ret_1"] = np.log(close.shift(-1) / close)

    # 2. Rolling volatility
    feat["vol_20"]       = close.pct_change().rolling(vol_window, min_periods=vol_window // 2).std()
    feat["parkinson_vol"]= _parkinson_vol(high, low, vol_window)
    feat["gk_vol"]       = _garman_klass_vol(open_, high, low, close, vol_window)

    # 3. Volume
    feat["vol_z20"]          = _volume_zscore(volume, volume_z_window)
    feat["vol_ratio5"]       = volume / volume.rolling(5, min_periods=1).mean()
    feat["volume_pct_change"]= volume.pct_change(fill_method=None)

    # 4. VWAP distance
    vwap = _rolling_vwap(close, volume, vwap_window)
    feat["vwap_dist"] = (close - vwap) / vwap.replace(0, np.nan)

    # 5. Range / ATR
    atr = _atr(high, low, close, atr_window)
    feat["atr14"]           = atr
    feat["hl_range"]        = (high - low) / close.replace(0, np.nan)
    feat["range_atr_ratio"] = (high - low) / atr.replace(0, np.nan)

    # 6. Overnight gap (open vs previous close)
    feat["overnight_gap"] = np.log(open_ / close.shift(1))

    # 7. Time features
    idx = df.index
    if is_intraday:
        feat["minute_of_day"] = idx.hour * 60 + idx.minute
        feat["hour_of_day"]   = idx.hour
    feat["day_of_week"] = idx.dayofweek  # 0=Monday

    # 8. RSI
    feat["rsi14"] = _rsi(close, 14)

    # 9. MA ratio
    feat["ma_ratio20"] = close / close.rolling(20, min_periods=1).mean()
    feat["ma_ratio50"] = close / close.rolling(50, min_periods=1).mean()

    # 10. Close rank within own history (expanding percentile, no look-ahead)
    feat["close_pct_rank"] = close.expanding(min_periods=10).rank(pct=True)

    # 11. Volume trend: 5-bar MA vs 20-bar MA
    feat["vol_ma_ratio"] = (
        volume.rolling(5, min_periods=1).mean() /
        volume.rolling(20, min_periods=1).mean()
    )

    # Merge back with original price columns kept
    result = pd.concat([df, feat], axis=1)
    return result


# ---------------------------------------------------------------------------
# Cross-sectional rank features (computed across all stocks at each bar)
# ---------------------------------------------------------------------------

def add_cross_sectional_features(
    frames: dict[str, pd.DataFrame],
    feature_cols: list[str] = None,
) -> dict[str, pd.DataFrame]:
    """
    Given a dict {symbol: feature_df}, add cross-sectional rank features
    for each bar.  Returns a new dict with cs_rank_* columns added.

    feature_cols: which columns to rank cross-sectionally.
    Default: ['ret_1', 'vol_z20']

    Implementation: for each timestamp, rank the given feature across all
    symbols, store as a percentile [0, 1].
    No lookahead: we only need contemporaneous values across stocks.
    """
    if feature_cols is None:
        feature_cols = ["ret_1", "vol_z20"]

    # Build panel: index=datetime, columns=symbol
    panels: dict[str, pd.DataFrame] = {}
    for col in feature_cols:
        panels[col] = pd.DataFrame(
            {sym: df[col] for sym, df in frames.items() if col in df.columns}
        )

    # Cross-sectional rank per row
    ranked: dict[str, pd.DataFrame] = {}
    for col, panel in panels.items():
        # Rank along columns (axis=1), pct=True → [0,1]
        ranked[col] = panel.rank(axis=1, pct=True, na_option="keep")

    # Assign back
    result = {}
    for sym, df in frames.items():
        df_new = df.copy()
        for col in feature_cols:
            cs_col = f"cs_rank_{col}"
            if col in ranked and sym in ranked[col].columns:
                df_new[cs_col] = ranked[col][sym]
            else:
                df_new[cs_col] = np.nan
        result[sym] = df_new
    return result


# ---------------------------------------------------------------------------
# Market-context features
# ---------------------------------------------------------------------------

def add_market_features(
    df_stock: pd.DataFrame,
    df_index: pd.DataFrame,
    index_name: str = "nifty50",
    beta_window: int = 60,
) -> pd.DataFrame:
    """
    Add index return, relative strength, and rolling beta.

    df_index must have a 'close' column aligned to the same DatetimeIndex.
    """
    df = df_stock.copy()
    idx_ret = np.log(df_index["close"] / df_index["close"].shift(1)).reindex(df.index)
    df[f"{index_name}_ret"] = idx_ret

    # Relative strength: stock ret vs index ret (rolling mean difference)
    stock_ret = df["ret_1"] if "ret_1" in df.columns else np.log(df["close"] / df["close"].shift(1))
    df["rs_vs_index"] = stock_ret - idx_ret

    # Rolling beta (cov/var)
    cov = stock_ret.rolling(beta_window, min_periods=beta_window // 2).cov(idx_ret)
    var = idx_ret.rolling(beta_window, min_periods=beta_window // 2).var()
    df["beta"] = cov / var.replace(0, np.nan)

    return df
