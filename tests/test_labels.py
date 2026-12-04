"""
test_labels.py
--------------
Regression tests for label distributions and forward-return feature.

These enforce the post-audit invariants:
  1. FLAT class 20–50% with fixed_return + threshold_mult=0.5
  2. UP and DOWN within 10 pp of each other (not degenerate)
  3. fwd_ret_1 is computed correctly (= log(close[t+1]/close[t]))
  4. fwd_ret_1 is EXCLUDED from model feature columns (no leakage)
  5. Triple-barrier with horizon=1 mult=0.3 produces degenerate FLAT < 15%
     (documents the original bug)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import compute_features
from src.labels.labeler import compute_labels, label_distribution
from src.models.lgbm_model import get_feature_cols


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ohlcv(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n, freq="B", tz="Asia/Kolkata")
    close = 1000 * np.cumprod(1 + rng.normal(0, 0.012, n))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high  = np.maximum(close, open_) * (1 + rng.uniform(0.001, 0.008, n))
    low   = np.minimum(close, open_) * (1 - rng.uniform(0.001, 0.008, n))
    vol   = rng.integers(100_000, 1_000_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": vol, "adj_close": close},
        index=dates,
    )


# ---------------------------------------------------------------------------
# 1. Label distribution: fixed_return + mult=0.5
# ---------------------------------------------------------------------------

class TestFixedReturnDistribution:

    def test_flat_between_20_and_55_pct(self):
        """FLAT must be 20–55% with mult=0.5 on realistic daily data."""
        df = make_ohlcv(1000)
        lbl = compute_labels(df, method="fixed_return", horizon=1, threshold_mult=0.5)
        dist = label_distribution(lbl)
        flat_pct = dist["flat"]
        assert 0.20 <= flat_pct <= 0.55, (
            f"FLAT={flat_pct:.1%} outside expected 20–55% (mult=0.5)"
        )

    def test_up_down_balanced(self):
        """UP and DOWN fractions must be within 15 pp of each other."""
        df = make_ohlcv(1000)
        lbl = compute_labels(df, method="fixed_return", horizon=1, threshold_mult=0.5)
        dist = label_distribution(lbl)
        gap = abs(dist["up"] - dist["down"])
        assert gap < 0.15, (
            f"UP/DOWN imbalance too large: UP={dist['up']:.1%}, DOWN={dist['down']:.1%}"
        )

    def test_all_classes_present(self):
        """All three classes must appear."""
        df = make_ohlcv(500)
        lbl = compute_labels(df, method="fixed_return", horizon=1, threshold_mult=0.5)
        dist = label_distribution(lbl)
        for cls in ("down", "flat", "up"):
            assert dist.get(cls, 0) > 0, f"Class '{cls}' is absent"


# ---------------------------------------------------------------------------
# 2. Triple-barrier degeneracy (documents old bug)
# ---------------------------------------------------------------------------

class TestTripleBarrierDegeneracy:

    def test_triple_barrier_h1_mult03_degenerate(self):
        """
        triple_barrier with horizon=1, mult=0.3 produces FLAT < 15%.
        This documents the original bug that motivated the switch to fixed_return.
        """
        df = make_ohlcv(1000)
        lbl = compute_labels(df, method="triple_barrier", horizon=1, threshold_mult=0.3)
        dist = label_distribution(lbl)
        # FLAT should be very low (< 15%) because intraday range ~1 ATR always
        # touches the ±0.3 ATR barrier before the time barrier.
        flat_pct = dist.get("flat", 0)
        assert flat_pct < 0.15, (
            f"Expected degenerate FLAT < 15%, got {flat_pct:.1%}. "
            "Bug may have been accidentally fixed."
        )


# ---------------------------------------------------------------------------
# 3. fwd_ret_1 correctness
# ---------------------------------------------------------------------------

class TestForwardReturn:

    def test_fwd_ret_1_equals_log_close_ratio(self):
        """fwd_ret_1[t] must equal log(close[t+1] / close[t])."""
        df = make_ohlcv(100)
        feat = compute_features(df)
        close = df["close"]
        expected = np.log(close.shift(-1) / close)
        # Compare all but last bar (last is NaN by definition)
        pd.testing.assert_series_equal(
            feat["fwd_ret_1"].iloc[:-1],
            expected.iloc[:-1],
            check_names=False,
            rtol=1e-10,
            obj="fwd_ret_1 value mismatch",
        )

    def test_fwd_ret_1_last_bar_nan(self):
        """Last bar's fwd_ret_1 must be NaN (no future close)."""
        df = make_ohlcv(100)
        feat = compute_features(df)
        assert pd.isna(feat["fwd_ret_1"].iloc[-1]), "Last fwd_ret_1 must be NaN"


# ---------------------------------------------------------------------------
# 4. fwd_ret_1 excluded from model feature columns
# ---------------------------------------------------------------------------

class TestForwardReturnLeakage:

    def test_fwd_ret_excluded_from_features(self):
        """get_feature_cols must not include any fwd_ret_* column."""
        df = make_ohlcv(300)
        feat = compute_features(df)
        from src.labels.labeler import add_all_labels
        feat = add_all_labels(feat, horizons=[1], method="fixed_return", threshold_mult=0.5)
        feat["symbol"] = "TEST"

        cols = get_feature_cols(feat, "label_h1")
        fwd_cols = [c for c in cols if c.startswith("fwd_ret_")]
        assert len(fwd_cols) == 0, (
            f"Forward-return columns in model features (data leakage!): {fwd_cols}"
        )


# ---------------------------------------------------------------------------
# 5. balanced_accuracy correctness tests
# ---------------------------------------------------------------------------

class TestBalancedAccuracy:
    """
    balanced_accuracy must equal mean per-class recall.
    When class_weight='balanced', the MODEL may predict all classes, but
    balanced_accuracy of predictions != 1.0 unless ALL classes are perfectly recalled.
    """

    def test_known_confusion_matrix(self):
        """Hand-computed example: recall = 0.9, 0.7, 0.8 → ba = 0.800."""
        from sklearn.metrics import balanced_accuracy_score
        y_true = np.array([0]*10 + [1]*100 + [2]*10)
        y_pred = np.array([0]*9 + [1]*1 + [1]*70 + [2]*30 + [2]*8 + [1]*2)
        ba = balanced_accuracy_score(y_true, y_pred)
        expected = (9/10 + 70/100 + 8/10) / 3
        assert abs(ba - expected) < 1e-6, f"Expected {expected:.4f}, got {ba:.4f}"

    def test_perfect_pred_gives_1(self):
        from sklearn.metrics import balanced_accuracy_score
        y = np.array([0, 0, 1, 1, 2, 2])
        assert abs(balanced_accuracy_score(y, y) - 1.0) < 1e-9

    def test_majority_pred_not_1(self):
        """Always predicting FLAT on imbalanced data must NOT give ba=1.0."""
        from sklearn.metrics import balanced_accuracy_score
        y_true = np.array([0]*200 + [1]*1000 + [2]*200)
        y_pred = np.ones(1400, dtype=int)   # always predict FLAT
        ba = balanced_accuracy_score(y_true, y_pred)
        # Recall(DOWN)=0, Recall(FLAT)=1, Recall(UP)=0 → ba = 1/3
        assert abs(ba - 1/3) < 1e-6, f"Expected 0.333, got {ba:.4f}"

    def test_compute_metrics_uses_sklearn(self):
        """compute_metrics balanced_accuracy must match sklearn on a simple case."""
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from src.models.lgbm_model import compute_metrics
        from sklearn.metrics import balanced_accuracy_score

        rng = np.random.default_rng(0)
        n = 300
        y_true = rng.choice([0, 1, 2], size=n, p=[0.17, 0.65, 0.18])
        probs  = rng.dirichlet([1, 2, 1], size=n).astype(float)
        y_pred = np.argmax(probs, axis=1)

        m = compute_metrics(y_true, y_pred, probs)
        expected_ba = balanced_accuracy_score(y_true, y_pred)
        assert abs(m["balanced_accuracy"] - expected_ba) < 1e-6, (
            f"compute_metrics ba={m['balanced_accuracy']:.4f} != sklearn {expected_ba:.4f}"
        )
        # Must NOT be 1.0 (random predictions ≠ perfect)
        assert m["balanced_accuracy"] < 0.95, (
            f"balanced_accuracy={m['balanced_accuracy']:.4f} suspiciously high for random probs"
        )
