"""
ensemble.py
-----------
Ensemble and probability calibration for NiftyPulse.

Combines predictions from multiple models using soft voting (average of
probabilities).  Applies isotonic regression calibration per class.

Calibration evaluation: Expected Calibration Error (ECE) and reliability
curve data are computed here.

Usage:
    ensemble = EnsembleModel([lgbm_model, xgb_model])
    ensemble.fit_calibration(X_cal, y_cal)
    probs = ensemble.predict_proba(X)
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Temperature scaling (simple global calibration)
# ---------------------------------------------------------------------------

class TemperatureScaling:
    """
    Temperature scaling: divides logits by a scalar T before softmax.
    Finds optimal T on a held-out calibration set by minimising NLL.
    """

    def __init__(self):
        self.T: float = 1.0

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def _nll(self, T: float, logits: np.ndarray, y: np.ndarray) -> float:
        probs = self._softmax(logits / T)
        # Clip to avoid log(0)
        probs = np.clip(probs, 1e-9, 1.0)
        return -np.mean(np.log(probs[np.arange(len(y)), y]))

    def fit(self, probs: np.ndarray, y: np.ndarray) -> None:
        """Find optimal T. probs are model output probabilities (pre-calibration)."""
        from scipy.optimize import minimize_scalar
        # Convert probs to logits
        logits = np.log(np.clip(probs, 1e-9, 1.0))
        result = minimize_scalar(
            lambda T: self._nll(T, logits, y),
            bounds=(0.1, 10.0),
            method="bounded",
        )
        self.T = float(result.x)
        logger.info("Temperature scaling: T=%.3f", self.T)

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(probs, 1e-9, 1.0))
        return self._softmax(logits / self.T)


# ---------------------------------------------------------------------------
# Per-class isotonic calibration
# ---------------------------------------------------------------------------

class IsotonicCalibrator:
    """
    Fits one IsotonicRegression per class and renormalises.
    Equivalent to sklearn's CalibratedClassifierCV(method='isotonic') but
    works on raw probability arrays directly.
    """

    def __init__(self):
        self.calibrators: list[IsotonicRegression] = []
        self.n_classes: int = 0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> None:
        self.n_classes = probs.shape[1]
        self.calibrators = []
        for c in range(self.n_classes):
            y_bin = (y == c).astype(float)
            cal = IsotonicRegression(out_of_bounds="clip")
            cal.fit(probs[:, c], y_bin)
            self.calibrators.append(cal)

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        cal_probs = np.column_stack(
            [cal.predict(probs[:, c]) for c, cal in enumerate(self.calibrators)]
        )
        # Renormalise
        row_sum = cal_probs.sum(axis=1, keepdims=True)
        return cal_probs / np.where(row_sum > 0, row_sum, 1.0)


# ---------------------------------------------------------------------------
# Ensemble model
# ---------------------------------------------------------------------------

class EnsembleModel:
    """
    Soft-voting ensemble over multiple base models.

    Models must implement .predict_proba(X) → np.ndarray [n, 3].

    After fitting calibration, .predict_proba() returns calibrated
    probability estimates.
    """

    def __init__(
        self,
        models: list,
        weights: Optional[list[float]] = None,
        calibration: str = "isotonic",
    ):
        self.models      = models
        self.weights     = weights or [1.0] * len(models)
        self.calibration = calibration
        self.calibrator  = None
        self._w          = np.array(self.weights) / sum(self.weights)

    def _raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Weighted average of base model probabilities."""
        proba_list = [m.predict_proba(X) for m in self.models]
        return sum(w * p for w, p in zip(self._w, proba_list))

    def fit_calibration(
        self, X_cal: pd.DataFrame, y_cal: np.ndarray
    ) -> None:
        """Fit calibrator on a held-out calibration set."""
        raw = self._raw_proba(X_cal)
        if self.calibration == "isotonic":
            self.calibrator = IsotonicCalibrator()
        elif self.calibration == "temperature":
            self.calibrator = TemperatureScaling()
        else:
            raise ValueError(f"Unknown calibration: {self.calibration}")
        self.calibrator.fit(raw, y_cal)
        logger.info("Calibrator fitted (%s) on %d samples", self.calibration, len(y_cal))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self._raw_proba(X)
        if self.calibrator is not None:
            return self.calibrator.predict_proba(raw)
        return raw

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "EnsembleModel":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Reliability curve computation (for dashboard / reporting)
# ---------------------------------------------------------------------------

def reliability_curve(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_idx: int = 2,
    n_bins: int = 10,
) -> pd.DataFrame:
    """
    Compute reliability curve for a single class (default: UP=2).

    Returns DataFrame with columns:
        bin_center, mean_predicted, fraction_positive, count
    """
    p = probs[:, class_idx]
    y = (y_true == class_idx).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi)
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_center"       : (lo + hi) / 2,
            "mean_predicted"   : p[mask].mean(),
            "fraction_positive": y[mask].mean(),
            "count"            : int(mask.sum()),
        })
    return pd.DataFrame(rows)


def ece_score(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    Multi-class Expected Calibration Error (macro-averaged).
    """
    n_classes = probs.shape[1]
    ece = 0.0
    for c in range(n_classes):
        p = probs[:, c]
        y = (y_true == c).astype(float)
        bins = np.linspace(0, 1, n_bins + 1)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p >= lo) & (p < hi)
            if mask.sum() == 0:
                continue
            acc  = y[mask].mean()
            conf = p[mask].mean()
            ece += (mask.mean() / n_classes) * abs(acc - conf)
    return float(ece)
