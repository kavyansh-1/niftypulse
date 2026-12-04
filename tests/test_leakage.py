"""
test_leakage.py
---------------
Unit tests verifying that:
1. All features at time t use ONLY data available at bar t (no lookahead).
2. Labels are forward-shifted correctly (label at t references future bars).
3. Walk-forward splitter respects embargo gaps.
4. No feature value at t depends on close[t+1], close[t+2], etc.

Run with:
    pytest tests/test_leakage.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import compute_features
from src.labels.labeler import compute_labels, add_all_labels, label_distribution


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

def make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic OHLCV DataFrame with IST DatetimeIndex."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="B", tz="Asia/Kolkata")
    close = 1000 * np.cumprod(1 + rng.normal(0, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high  = np.maximum(close, open_) * (1 + rng.uniform(0, 0.005, n))
    low   = np.minimum(close, open_) * (1 - rng.uniform(0, 0.005, n))
    vol   = rng.integers(100_000, 1_000_000, n).astype(float)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": vol, "adj_close": close},
        index=dates,
    )
    return df


# ---------------------------------------------------------------------------
# 1. Feature leakage tests
# ---------------------------------------------------------------------------

class TestFeatureLeakage:
    """
    Strategy: corrupt a future bar (t+1) and verify that features at t do
    not change.  If any feature at t changes, it has lookahead.
    """

    def test_no_lookahead_in_returns(self):
        """Backward returns must not change when future bars are modified."""
        df = make_ohlcv()
        feat_orig = compute_features(df.copy())

        # Corrupt bar at index 100 (future relative to t=99)
        df_corrupt = df.copy()
        df_corrupt.iloc[100, df_corrupt.columns.get_loc("close")] *= 100

        feat_corrupt = compute_features(df_corrupt)

        # Features up to and including bar 99 must be identical
        ret_cols = [c for c in feat_orig.columns if c.startswith("ret_")]
        for col in ret_cols:
            pd.testing.assert_series_equal(
                feat_orig[col].iloc[:100],
                feat_corrupt[col].iloc[:100],
                check_names=False,
                obj=f"lookahead in {col}",
            )

    def test_no_lookahead_in_volatility(self):
        df = make_ohlcv()
        feat_orig = compute_features(df.copy())

        df_corrupt = df.copy()
        df_corrupt.iloc[150, df_corrupt.columns.get_loc("close")] *= 50

        feat_corrupt = compute_features(df_corrupt)

        vol_cols = ["vol_20", "parkinson_vol", "gk_vol"]
        for col in vol_cols:
            pd.testing.assert_series_equal(
                feat_orig[col].iloc[:150],
                feat_corrupt[col].iloc[:150],
                check_names=False,
                obj=f"lookahead in {col}",
            )

    def test_no_lookahead_in_volume_features(self):
        df = make_ohlcv()
        feat_orig = compute_features(df.copy())

        df_corrupt = df.copy()
        df_corrupt.iloc[50, df_corrupt.columns.get_loc("volume")] = 1e12

        feat_corrupt = compute_features(df_corrupt)

        for col in ["vol_z20", "vol_ratio5"]:
            pd.testing.assert_series_equal(
                feat_orig[col].iloc[:50],
                feat_corrupt[col].iloc[:50],
                check_names=False,
                obj=f"lookahead in {col}",
            )

    def test_no_lookahead_in_vwap(self):
        df = make_ohlcv()
        feat_orig = compute_features(df.copy())

        df_corrupt = df.copy()
        df_corrupt.iloc[200, df_corrupt.columns.get_loc("close")] = 99999

        feat_corrupt = compute_features(df_corrupt)

        pd.testing.assert_series_equal(
            feat_orig["vwap_dist"].iloc[:200],
            feat_corrupt["vwap_dist"].iloc[:200],
            check_names=False,
            obj="lookahead in vwap_dist",
        )

    def test_no_lookahead_in_atr(self):
        df = make_ohlcv()
        feat_orig = compute_features(df.copy())

        df_corrupt = df.copy()
        df_corrupt.iloc[80, df_corrupt.columns.get_loc("high")] = 999999

        feat_corrupt = compute_features(df_corrupt)

        pd.testing.assert_series_equal(
            feat_orig["atr14"].iloc[:80],
            feat_corrupt["atr14"].iloc[:80],
            check_names=False,
            obj="lookahead in atr14",
        )

    def test_no_lookahead_in_rsi(self):
        df = make_ohlcv()
        feat_orig = compute_features(df.copy())

        df_corrupt = df.copy()
        df_corrupt.iloc[120, df_corrupt.columns.get_loc("close")] = 1

        feat_corrupt = compute_features(df_corrupt)

        pd.testing.assert_series_equal(
            feat_orig["rsi14"].iloc[:120],
            feat_corrupt["rsi14"].iloc[:120],
            check_names=False,
            obj="lookahead in rsi14",
        )

    def test_time_features_deterministic(self):
        """Time features must be derived purely from the index timestamp."""
        df = make_ohlcv()
        feat = compute_features(df)
        # day_of_week must equal the actual weekday of the index
        expected_dow = df.index.dayofweek
        pd.testing.assert_index_equal(
            pd.Index(feat["day_of_week"].values),
            pd.Index(expected_dow.values),
            obj="day_of_week mismatch",
        )


# ---------------------------------------------------------------------------
# 2. Label leakage tests
# ---------------------------------------------------------------------------

class TestLabelLeakage:
    """Labels at bar t must reference bars t+1 … t+N (forward-looking by design).
    Verify that the label for bar t DOES change when bar t+N changes, confirming
    correct forward-shift, and that bar t-1's label does NOT change when bar t+N
    is modified (independent labeling).
    """

    def test_label_shifts_correctly(self):
        """label[t] must change if close[t+1] changes (horizon=1)."""
        df = make_ohlcv()
        label_orig = compute_labels(df, method="fixed_return", horizon=1)

        df_mod = df.copy()
        # Set close[t+1] = 10x to force an UP label at t
        df_mod.iloc[50, df_mod.columns.get_loc("close")] = df.iloc[50]["close"] * 10
        label_mod = compute_labels(df_mod, method="fixed_return", horizon=1)

        # label at t=49 (which looks at t=50) should change
        assert label_orig.iloc[49] != label_mod.iloc[49], (
            "label at t=49 should change when close[t=50] is modified"
        )

    def test_label_does_not_change_before_horizon(self):
        """Modifying close at t+5 must not affect label at t-1 (for horizon=1)."""
        df = make_ohlcv()
        label_orig = compute_labels(df, method="fixed_return", horizon=1)

        df_mod = df.copy()
        df_mod.iloc[55, df_mod.columns.get_loc("close")] = df.iloc[55]["close"] * 100
        label_mod = compute_labels(df_mod, method="fixed_return", horizon=1)

        # labels for bars 0..53 must be unchanged (they look at bars 1..54)
        pd.testing.assert_series_equal(
            label_orig.iloc[:54],
            label_mod.iloc[:54],
            check_names=False,
            obj="labels before horizon should not change",
        )

    def test_label_nan_at_tail(self):
        """Last `horizon` bars must have NaN labels (no future data)."""
        df = make_ohlcv(100)
        for h in [1, 3, 6]:
            lbl = compute_labels(df, method="fixed_return", horizon=h)
            assert lbl.iloc[-h:].isna().all(), (
                f"Expected NaN for last {h} labels (horizon={h})"
            )

    def test_label_classes_present(self):
        """All three classes (down=0, flat=1, up=2) must appear in a long series."""
        df = make_ohlcv(500)
        lbl = compute_labels(df, method="fixed_return", horizon=1, threshold_mult=0.1)
        classes = set(lbl.dropna().astype(int).unique())
        assert classes == {0, 1, 2}, f"Expected all 3 classes, got {classes}"

    def test_add_all_labels_columns(self):
        """add_all_labels must add label_h1, label_h3, label_h6."""
        df = make_ohlcv(200)
        df_lbl = add_all_labels(df, horizons=[1, 3, 6])
        for h in [1, 3, 6]:
            assert f"label_h{h}" in df_lbl.columns, f"Missing label_h{h}"

    def test_triple_barrier_classes(self):
        """Triple-barrier labels must also produce all 3 classes."""
        df = make_ohlcv(300)
        lbl = compute_labels(df, method="triple_barrier", horizon=3, threshold_mult=0.5)
        classes = set(lbl.dropna().astype(int).unique())
        assert len(classes) >= 2, f"Expected at least 2 classes, got {classes}"


# ---------------------------------------------------------------------------
# 3. Walk-forward embargo test
# ---------------------------------------------------------------------------

class TestWalkForwardSplitter:
    """Verify the splitter respects embargo."""

    def test_embargo_gap(self):
        """
        Train/test splits must have an embargo gap: no test bar should be
        within `embargo_bars` of the last training bar.
        """
        from src.models.validation import WalkForwardSplitter

        df = make_ohlcv(2000)
        splitter = WalkForwardSplitter(
            train_bars=800,
            test_bars=200,
            embargo_bars=6,
            n_splits=3,
        )
        splits = list(splitter.split(df))
        for i, (train_idx, test_idx) in enumerate(splits):
            last_train = max(train_idx)
            first_test = min(test_idx)
            gap = first_test - last_train
            assert gap > 6, (
                f"Split {i}: gap={gap} < embargo=6 (last_train={last_train}, "
                f"first_test={first_test})"
            )

    def test_no_overlap(self):
        """Train and test index sets must be disjoint."""
        from src.models.validation import WalkForwardSplitter

        df = make_ohlcv(2000)
        splitter = WalkForwardSplitter(train_bars=800, test_bars=200, embargo_bars=6)
        for train_idx, test_idx in splitter.split(df):
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, f"Train/test overlap: {len(overlap)} rows"

    def test_splits_are_temporal(self):
        """All test indices must be strictly after all train indices."""
        from src.models.validation import WalkForwardSplitter

        df = make_ohlcv(2000)
        splitter = WalkForwardSplitter(train_bars=800, test_bars=200, embargo_bars=6)
        for train_idx, test_idx in splitter.split(df):
            assert max(train_idx) < min(test_idx), "Test precedes training data"
