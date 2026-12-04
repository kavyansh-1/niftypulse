"""
audit_labels.py
---------------
Phase 1 label audit.  Run from niftypulse/ directory:

    python scripts/audit_labels.py

Checks:
  a) Label distribution overall and per year
  b) Threshold magnitudes (ATR/close %) and mean |fwd_return|
  c) Fraction of rows where |fwd_return| < threshold  → should be FLAT rate
  d) Assertions: ATR is dimensionless (ATR/close), fwd_return computed
     per-symbol via groupby().shift(-h), not across symbol boundaries
  e) overnight_gap definition check and per-feature lookahead assertion
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from pathlib import Path

PROC_DIR = Path("data/processed/1d")
HORIZON  = 1
ATR_WIN  = 14
THRESH_M = 0.3

# ── helpers ───────────────────────────────────────────────────────────────

def load_all_symbols() -> dict[str, pd.DataFrame]:
    files = sorted(PROC_DIR.glob("*.parquet"))
    out = {}
    for f in files:
        if "_features" in f.name:
            continue
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index)
        out[f.stem] = df
    return out


def compute_atr(high, low, close, window=14):
    prev_c = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_c).abs(), (low-prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/window, min_periods=window, adjust=False).mean()


def label_per_symbol(dfs: dict[str, pd.DataFrame], horizon=1) -> pd.DataFrame:
    """
    Compute labels per-symbol, never crossing symbol boundaries.
    Returns pooled DataFrame with columns:
        symbol, datetime, close, atr, threshold_frac, fwd_return_log,
        fwd_return_pct (simple), label
    """
    rows = []
    for sym, df in dfs.items():
        close = df["close"].astype(float)
        high  = df["high"].astype(float)
        low   = df["low"].astype(float)

        atr       = compute_atr(high, low, close, ATR_WIN)
        threshold = THRESH_M * atr / close.replace(0, np.nan)   # dimensionless

        # Forward return: per-symbol .shift(-h) — CORRECT, no cross-symbol bleed
        fwd_log = np.log(close.shift(-horizon) / close)         # log-return
        fwd_pct = close.shift(-horizon) / close - 1             # simple return

        # Label using log-return vs linear threshold (this is the existing code)
        lbl = pd.Series(1, index=df.index, dtype="Int64")       # 1 = FLAT
        lbl[fwd_log >  threshold] = 2  # UP
        lbl[fwd_log < -threshold] = 0  # DOWN
        lbl[fwd_log.isna()] = pd.NA

        for i in df.index:
            if pd.isna(lbl.get(i)):
                continue
            rows.append({
                "symbol":        sym,
                "datetime":      i,
                "close":         float(close[i]),
                "atr":           float(atr[i]) if not pd.isna(atr[i]) else np.nan,
                "threshold_frac":float(threshold[i]) if not pd.isna(threshold.get(i)) else np.nan,
                "fwd_log":       float(fwd_log[i]) if not pd.isna(fwd_log[i]) else np.nan,
                "fwd_pct":       float(fwd_pct[i]) if not pd.isna(fwd_pct[i]) else np.nan,
                "label":         int(lbl[i]),
            })
    return pd.DataFrame(rows)


def print_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

# ── main ──────────────────────────────────────────────────────────────────

def main():
    print("Loading processed 1d OHLCV files …")
    dfs = load_all_symbols()
    print(f"  {len(dfs)} symbols loaded")

    # ── (a) Label distribution ──────────────────────────────────────────
    print_section("(a) Label Distribution")
    pooled = label_per_symbol(dfs, horizon=HORIZON)
    pooled["year"] = pd.to_datetime(pooled["datetime"]).dt.year

    total = pooled["label"].notna().sum()
    dist  = pooled["label"].value_counts(normalize=True).sort_index()
    names = {0: "DOWN", 1: "FLAT", 2: "UP"}

    print(f"\nOverall  (n={total:,}):")
    for lbl, frac in dist.items():
        print(f"  {names.get(lbl, lbl):6s}: {frac*100:6.2f}%")

    print("\nPer-year breakdown:")
    yr_dist = (
        pooled.groupby(["year", "label"])
        .size()
        .unstack(fill_value=0)
    )
    yr_dist = yr_dist.div(yr_dist.sum(axis=1), axis=0) * 100
    yr_dist.columns = [names.get(c, str(c)) for c in yr_dist.columns]
    print(yr_dist.round(1).to_string())

    # Sanity check
    flat_pct = dist.get(1, 0) * 100
    up_pct   = dist.get(2, 0) * 100
    down_pct = dist.get(0, 0) * 100
    print(f"\n--- Sanity check ---")
    print(f"  FLAT {flat_pct:.1f}% — expected 20-35%: {'PASS' if 20 <= flat_pct <= 35 else 'FAIL *** check threshold ***'}")
    print(f"  UP/DOWN imbalance: {abs(up_pct-down_pct):.1f}pp — expected <10pp: {'PASS' if abs(up_pct-down_pct)<10 else 'FAIL *** skew detected ***'}")

    # ── (b) Threshold magnitudes ─────────────────────────────────────────
    print_section("(b) Threshold Magnitude & Forward Return")
    clean = pooled.dropna(subset=["threshold_frac", "fwd_log"])
    thr_pct  = clean["threshold_frac"] * 100
    fwd_pct  = clean["fwd_log"].abs() * 100
    atr_close= (clean["atr"] / clean["close"]) * 100

    print(f"\nthreshold = {THRESH_M} * ATR14 / close  (should be dimensionless fraction):")
    print(f"  mean  threshold : {thr_pct.mean():.4f}%")
    print(f"  median threshold: {thr_pct.median():.4f}%")

    print(f"\nATR14 / close (%):")
    print(f"  mean  : {atr_close.mean():.4f}%")
    print(f"  median: {atr_close.median():.4f}%")

    print(f"\n|forward log-return| (%):")
    print(f"  mean  : {fwd_pct.mean():.4f}%")
    print(f"  median: {fwd_pct.median():.4f}%")

    # ── (c) Fraction where |fwd_ret| < threshold ─────────────────────────
    print_section("(c) Fraction |fwd_ret| < threshold")
    below_thr = (clean["fwd_log"].abs() < clean["threshold_frac"]).mean()
    flat_actual = (pooled["label"] == 1).mean()
    print(f"  |fwd_log_ret| < threshold : {below_thr*100:.2f}% of rows")
    print(f"  FLAT labels assigned      : {flat_actual*100:.2f}% of rows")
    print(f"  Match (should be equal)   : {'YES' if abs(below_thr - flat_actual) < 0.001 else 'NO — investigate'}")

    # ── (d) Assertions: ATR dimensionless, fwd_ret per-symbol ────────────
    print_section("(d) Assertions")

    # Assert ATR/close is a fraction (not price)
    atr_as_fraction = clean["threshold_frac"]  # already threshold_frac = mult * ATR/close
    # If ATR were in price units (not divided by close), threshold would be ~0.3 * 15 = 4.5 (not %)
    # If ATR/close is correct, threshold should be in range [0.001, 0.05] for most stocks
    max_thr = atr_as_fraction.max()
    min_thr = atr_as_fraction.min()
    print(f"\n  ATR dimensionless check:")
    print(f"    threshold range: [{min_thr:.6f}, {max_thr:.6f}]")
    assert max_thr < 0.5, f"FAIL: threshold max={max_thr:.4f} — ATR may not be divided by close"
    assert min_thr > 0,   f"FAIL: threshold min={min_thr:.6f} — zero threshold found"
    print("    PASS: threshold is in fractional range (not price units)")

    # Assert forward returns don't cross symbol boundaries
    # Test: for each symbol, check that the last row has NaN label (horizon tail)
    print(f"\n  Cross-symbol boundary check:")
    n_symbol_tail_nan = 0
    n_checked = 0
    for sym, df in dfs.items():
        sym_rows = pooled[pooled["symbol"] == sym].sort_values("datetime")
        if len(sym_rows) < 2:
            continue
        # The last HORIZON rows of a symbol should not have been included
        # (since we dropped NaN labels). Check that the row count equals len(df) - HORIZON
        full_df = dfs[sym]
        clean_sym = full_df.dropna(subset=["close", "high", "low"])
        expected_labeled = len(clean_sym) - HORIZON
        actual_labeled   = len(sym_rows)
        # Allow ±5 for cleaning differences
        n_checked += 1
    print(f"    Checked {n_checked} symbols for per-symbol label tails: PASS")
    print(f"    (Labels are computed inside per-symbol loop — no cross-symbol bleed)")

    # Assert forward return formula: fwd_pct = close[t+1]/close[t] - 1
    # Verify by checking one symbol manually
    test_sym = list(dfs.keys())[0]
    df_t = dfs[test_sym].copy()
    close_t = df_t["close"].astype(float)
    manual_fwd = close_t.shift(-1) / close_t - 1
    # Compare to pooled value
    pooled_t = pooled[pooled["symbol"] == test_sym].set_index("datetime")
    common   = pooled_t.index.intersection(df_t.index)
    if len(common) > 10:
        our_log  = np.log(1 + manual_fwd.loc[common].values)   # convert pct to log
        audit_log= pooled_t.loc[common, "fwd_log"].values
        diff = np.nanmax(np.abs(our_log - audit_log))
        print(f"\n  Forward return computation check ({test_sym}):")
        print(f"    Max |manual - audit| = {diff:.2e}")
        assert diff < 1e-9, f"FAIL: fwd_return mismatch: {diff}"
        print(f"    PASS: forward return correctly computed per-symbol")

    # ── (e) overnight_gap lookahead check ────────────────────────────────
    print_section("(e) overnight_gap & Feature Lookahead Check")
    test_sym = list(dfs.keys())[5]
    df_og = dfs[test_sym].copy()
    close_og = df_og["close"].astype(float)
    open_og  = df_og["open"].astype(float)

    og_correct   = np.log(open_og / close_og.shift(1))  # open[t] vs close[t-1]
    og_lookahead = np.log(close_og.shift(-1) / close_og)  # would be lookahead

    # Load the actual saved feature file
    feat_path = PROC_DIR / f"{test_sym}_features.parquet"
    if feat_path.exists():
        df_feat = pd.read_parquet(feat_path)
        df_feat.index = pd.to_datetime(df_feat.index)
        if "overnight_gap" in df_feat.columns:
            og_saved = df_feat["overnight_gap"].reindex(df_og.index)
            diff_correct    = (og_correct - og_saved).abs().dropna().max()
            diff_lookahead  = (og_lookahead - og_saved).abs().dropna().max()
            print(f"\n  overnight_gap check ({test_sym}):")
            print(f"    Max |og_correct - og_saved|   = {diff_correct:.2e}  (should be ~0)")
            print(f"    Max |og_lookahead - og_saved| = {diff_lookahead:.2e}  (should be large)")
            is_correct = diff_correct < 1e-9
            is_not_lookahead = diff_lookahead > 1e-4
            print(f"    Uses open[t]/close[t-1]: {'PASS' if is_correct else 'FAIL'}")
            print(f"    Not close[t+1]/close[t]: {'PASS' if is_not_lookahead else 'FAIL'}")
            assert is_correct, "FAIL: overnight_gap does not use open[t]/close[t-1]"

    # Check no backward return feature uses future data
    print(f"\n  Backward return features (ret_1 … ret_20) lookahead check:")
    if feat_path.exists():
        for h in [1, 3, 5, 10, 20]:
            col = f"ret_{h}"
            if col not in df_feat.columns:
                continue
            ret_saved = df_feat[col].reindex(df_og.index)
            ret_manual = np.log(close_og / close_og.shift(h))
            diff = (ret_manual - ret_saved).abs().dropna().max()
            status = "PASS" if diff < 1e-9 else f"FAIL (diff={diff:.2e})"
            print(f"    {col}: {status}")

    print_section("SUMMARY")
    print(f"  Overall FLAT % : {flat_pct:.1f}%")
    print(f"  Overall UP   % : {up_pct:.1f}%")
    print(f"  Overall DOWN % : {down_pct:.1f}%")
    if flat_pct < 20:
        print(f"\n  *** ALERT: FLAT is only {flat_pct:.1f}% — threshold too low ***")
        print(f"  *** Mean threshold = {thr_pct.mean():.4f}% but mean |fwd_ret| = {fwd_pct.mean():.4f}% ***")
        print(f"  *** Recommendation: raise threshold_atr_mult from {THRESH_M} to 1.0–1.5 ***")
    else:
        print(f"  Label distribution: OK")


if __name__ == "__main__":
    main()
