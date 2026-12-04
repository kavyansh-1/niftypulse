"""
lgbm_model.py
-------------
LightGBM multiclass classifier for NiftyPulse.

Trains a pooled model across all symbols for a given timeframe.
Each row is one (symbol, bar) observation with features and a label.

Walk-forward cross-validation (purged, with embargo) is used to evaluate
out-of-sample performance honestly.  The final production model is trained
on all available data after walk-forward evaluation.

Output metrics per split:
  - accuracy, macro-F1, log-loss, AUC (OvR), ECE
  - P(up), P(down), P(flat) calibration
  - Information Coefficient (Spearman rank corr of P(up) vs realized return)
"""

from __future__ import annotations

import logging
import pickle
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score
)
from sklearn.preprocessing import label_binarize
from scipy.stats import spearmanr
try:
    import lightgbm as lgb
except ModuleNotFoundError:
    # Add user site-packages (needed when running under Streamlit)
    import site, importlib, sys as _sys
    _usp = getattr(site, "getusersitepackages", lambda: None)()
    if _usp and _usp not in _sys.path:
        _sys.path.insert(0, _usp)
    import lightgbm as lgb
import yaml

from src.models.validation import WalkForwardSplitter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABEL_COL = "label_h1"      # default; override via horizon param
PRICE_COLS = ["open", "high", "low", "close", "volume", "adj_close",
              "adj_factor", "is_gap"]


def get_feature_cols(df: pd.DataFrame, label_col: str) -> list[str]:
    """Return all columns that are neither price/meta nor label columns."""
    # fwd_ret_* are forward-looking — exclude from model inputs to prevent leakage
    exclude = (
        set(PRICE_COLS)
        | {label_col}
        | {c for c in df.columns if c.startswith("label_")}
        | {c for c in df.columns if c.startswith("fwd_ret_")}
        | {"symbol"}
    )
    return [c for c in df.columns if c not in exclude and not c.startswith("label_")]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_feature_dataset(
    proc_dir: str,
    tf: str,
    horizon: int = 1,
    min_bars: int = 100,
) -> pd.DataFrame:
    """
    Load all *_features.parquet files for a timeframe and concatenate into a
    pooled DataFrame with an added 'symbol' column.
    """
    feat_dir = Path(proc_dir) / tf
    files = sorted(feat_dir.glob("*_features.parquet"))
    if not files:
        raise FileNotFoundError(f"No feature files in {feat_dir}")

    frames = []
    for f in files:
        sym = f.stem.replace("_features", "")
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index)
        label_col = f"label_h{horizon}"
        if label_col not in df.columns:
            continue
        # Drop rows without label (tail of each series)
        df = df.dropna(subset=[label_col])
        if len(df) < min_bars:
            continue
        df["symbol"] = sym
        frames.append(df)

    if not frames:
        raise ValueError("No valid feature frames loaded")

    pooled = pd.concat(frames).sort_index()
    logger.info("Pooled dataset: %d rows, %d symbols", len(pooled), pooled["symbol"].nunique())
    return pooled


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_cs_ic(
    df_te: pd.DataFrame,
    probs: np.ndarray,
    label_col: str,
    fwd_col: str = "fwd_ret_1",
    nw_lags: int = 5,
) -> dict:
    """
    Compute cross-sectional IC per date, then report mean, std, and
    Newey-West t-stat (HAC with `nw_lags` lags).

    At each date t we compute Spearman(net_long_score_i, fwd_ret_i) across
    symbols i.  This is the standard cross-sectional IC used in factor research.

    Parameters
    ----------
    df_te      : filtered test slice (index = DatetimeIndex, 'symbol' column present)
    probs      : [n_rows, 3] probability array aligned to df_te rows
    label_col  : label column name (unused in IC but kept for API consistency)
    fwd_col    : forward-return column in df_te
    nw_lags    : Newey-West lag order for HAC standard error

    Returns dict with: mean_ic, std_ic, ic_tstat_nw, n_dates, ic_series
    """
    if fwd_col not in df_te.columns or "symbol" not in df_te.columns:
        return {"mean_ic": np.nan, "std_ic": np.nan, "ic_tstat_nw": np.nan, "n_dates": 0}

    net_score = probs[:, 2] - probs[:, 0]  # P(up) - P(down)

    tmp = df_te[[fwd_col, "symbol"]].copy()
    tmp["net_score"] = net_score
    tmp["date"] = tmp.index.normalize()

    ic_by_date = {}
    for date, grp in tmp.groupby("date"):
        valid = grp[fwd_col].notna() & grp["net_score"].notna()
        grp_v = grp[valid]
        if len(grp_v) < 5:          # need at least 5 symbols
            continue
        rho, _ = spearmanr(grp_v["net_score"].values, grp_v[fwd_col].values)
        ic_by_date[date] = float(rho)

    if len(ic_by_date) < 3:
        return {"mean_ic": np.nan, "std_ic": np.nan, "ic_tstat_nw": np.nan,
                "n_dates": len(ic_by_date)}

    ic_series = np.array(list(ic_by_date.values()))
    mean_ic = float(np.nanmean(ic_series))
    std_ic  = float(np.nanstd(ic_series, ddof=1))
    n       = len(ic_series)

    # Newey-West HAC variance: Var_NW = Var_0 + 2 * sum_{l=1}^{L} (1-l/(L+1)) * Cov_l
    ic_dm = ic_series - mean_ic
    var0  = np.mean(ic_dm ** 2)
    nw_var = var0
    for lag in range(1, nw_lags + 1):
        cov_l = np.mean(ic_dm[lag:] * ic_dm[:-lag])
        nw_var += 2 * (1 - lag / (nw_lags + 1)) * cov_l
    nw_var = max(nw_var, 1e-15)
    ic_tstat_nw = float((mean_ic / np.sqrt(nw_var / n)))

    return {
        "mean_ic"      : mean_ic,
        "std_ic"       : std_ic,
        "ic_tstat_nw"  : ic_tstat_nw,
        "n_dates"      : n,
        "ic_series"    : ic_by_date,   # dict date→IC for diagnostics
    }


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """Binary ECE (macro-averaged over classes for multiclass)."""
    # Flatten: treat each class probability as a binary confidence
    n_classes = probs.shape[1]
    ece_list = []
    for c in range(n_classes):
        p = probs[:, c]
        y = (labels == c).astype(float)
        bins = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bins[:-1]
        bin_uppers = bins[1:]
        ece = 0.0
        for lo, hi in zip(bin_lowers, bin_uppers):
            mask = (p >= lo) & (p < hi)
            if mask.sum() == 0:
                continue
            acc  = y[mask].mean()
            conf = p[mask].mean()
            ece += mask.mean() * abs(acc - conf)
        ece_list.append(ece)
    return float(np.mean(ece_list))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    realized_returns: Optional[np.ndarray] = None,
) -> dict:
    """Compute all classification and ranking metrics.

    realized_returns must be the FORWARD return (log(close[t+1]/close[t])),
    not the backward return ret_1.  Pass fwd_ret_1 from the feature DataFrame.
    """
    from scipy.stats import t as t_dist

    n_classes = probs.shape[1]
    classes   = list(range(n_classes))

    # Class distribution
    n       = len(y_true)
    class_counts = np.bincount(y_true.astype(int), minlength=n_classes)
    class_prior  = class_counts / n  # fraction per class

    # --- Classification metrics ---
    metrics = {
        "accuracy"          : float(accuracy_score(y_true, y_pred)),
        # balanced_accuracy = mean recall per class (sklearn implementation).
        # NOTE: LightGBM class_weight="balanced" does NOT guarantee bal-acc=1.0.
        # If you see 1.000 here it means y_pred covers all classes perfectly — check.
        "balanced_accuracy" : float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro"  : float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "log_loss"  : float(log_loss(y_true, probs, labels=classes)),
        "ece"       : float(expected_calibration_error(probs, y_true)),
    }

    # Log-loss vs class-prior baseline (how much better than a calibrated prior?)
    prior_ll = -np.mean(np.log(class_prior[y_true.astype(int)] + 1e-15))
    metrics["log_loss_vs_prior"] = metrics["log_loss"] - prior_ll  # negative = better

    # --- Baselines ---
    # Class-prior: predict class probabilities equal to training frequency
    prior_probs = np.tile(class_prior, (n, 1))
    metrics["baseline_prior_logloss"] = float(log_loss(y_true, prior_probs, labels=classes))

    # Majority-class: always predict the most common class
    majority_cls = int(np.argmax(class_prior))
    majority_preds = np.full(n, majority_cls)
    metrics["baseline_majority_acc"] = float(accuracy_score(y_true, majority_preds))

    # AUC OvR
    try:
        y_bin = label_binarize(y_true, classes=classes)
        if y_bin.shape[1] == 1:
            y_bin = np.hstack([1 - y_bin, y_bin])
        metrics["auc_ovr"] = roc_auc_score(y_bin, probs, multi_class="ovr", average="macro")
    except Exception:
        metrics["auc_ovr"] = np.nan

    # --- Information Coefficient (cross-sectional, per-date) ---
    # IC is computed per date across symbols, NOT as a pooled row-level correlation.
    # Pooled Spearman on 94k rows inflates t-stat by assuming independence.
    # We store raw values here; the per-date IC is computed in run_walk_forward
    # using compute_cs_ic() which has access to the symbol/date structure.
    # For aggregate OOF call, realized_returns is passed for a rough pooled check only.
    if realized_returns is not None and len(realized_returns) > 10:
        net_long_score = probs[:, 2] - probs[:, 0]
        valid = ~np.isnan(realized_returns)
        n_valid = valid.sum()
        if n_valid > 10:
            ic_pooled, ic_pval = spearmanr(net_long_score[valid], realized_returns[valid])
            metrics["ic_pooled"]      = float(ic_pooled)
            metrics["ic_pooled_pval"] = float(ic_pval)
        else:
            metrics["ic_pooled"] = metrics["ic_pooled_pval"] = np.nan
    else:
        metrics["ic_pooled"] = metrics["ic_pooled_pval"] = np.nan

    return metrics


# ---------------------------------------------------------------------------
# LightGBM model class
# ---------------------------------------------------------------------------

class LGBMClassifier:
    """Thin wrapper around LightGBM for multiclass direction prediction."""

    def __init__(self, params: Optional[dict] = None, seed: int = 42):
        defaults = {
            "objective"      : "multiclass",
            "num_class"      : 3,
            "metric"         : "multi_logloss",
            "n_estimators"   : 500,
            "num_leaves"     : 63,
            "learning_rate"  : 0.05,
            "subsample"      : 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 50,
            "class_weight"   : "balanced",
            "random_state"   : seed,
            "verbose"        : -1,
            "n_jobs"         : -1,
        }
        if params:
            defaults.update(params)
        self.params  = defaults
        self.model   = lgb.LGBMClassifier(**defaults)
        self.feature_cols: list[str] = []
        self.is_fitted: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> None:
        self.feature_cols = list(X.columns)
        callbacks = [lgb.log_evaluation(-1)]
        fit_kwargs: dict = {}
        if X_val is not None:
            # Use new eval_X/eval_y API (LightGBM ≥ 4.3)
            try:
                self.model.fit(
                    X, y,
                    eval_X=X_val, eval_y=y_val,
                    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
                )
            except TypeError:
                # Fallback for older versions
                self.model.fit(
                    X, y,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
                )
        else:
            self.model.fit(X, y, callbacks=[lgb.log_evaluation(-1)])
        self.is_fitted = True

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.feature_cols])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_cols])

    def feature_importance(self) -> pd.Series:
        imp = self.model.feature_importances_
        return pd.Series(imp, index=self.feature_cols).sort_values(ascending=False)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "LGBMClassifier":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Baseline: logistic regression
# ---------------------------------------------------------------------------

class LogisticBaseline:
    """Simple logistic regression baseline."""

    def __init__(self, seed: int = 42):
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced", random_state=seed, n_jobs=-1
        )
        self.feature_cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> None:
        self.feature_cols = list(X.columns)
        # Fill NaN with column medians for LR
        self.medians_ = X.median()
        X_filled = X.fillna(self.medians_)
        self.model.fit(X_filled, y)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_filled = X[self.feature_cols].fillna(self.medians_)
        return self.model.predict_proba(X_filled)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_filled = X[self.feature_cols].fillna(self.medians_)
        return self.model.predict(X_filled)


# ---------------------------------------------------------------------------
# Walk-forward training + evaluation
# ---------------------------------------------------------------------------

def run_walk_forward(
    df: pd.DataFrame,
    label_col: str = "label_h1",
    cfg: Optional[dict] = None,
    model_type: str = "lgbm",
    seed: int = 42,
) -> dict:
    """
    Run purged walk-forward cross-validation.

    Returns:
        all_metrics : list of per-split metric dicts
        oof_probs   : out-of-fold probability array [n_test_rows, 3]
        oof_labels  : out-of-fold true labels
        final_model : model trained on all data after WF evaluation
    """
    if cfg is None:
        cfg = {}

    val_cfg   = cfg.get("validation", {})
    lgbm_cfg  = cfg.get("models", {}).get("lightgbm", {})

    splitter = WalkForwardSplitter(
        min_train_bars = val_cfg.get("min_train_bars", val_cfg.get("train_bars", 500)),
        test_bars      = val_cfg.get("test_bars", 200),
        embargo_bars   = val_cfg.get("embargo_bars", 6),
        n_splits       = val_cfg.get("n_splits", 8),
    )

    feat_cols = get_feature_cols(df, label_col)
    logger.info("Feature columns (%d): %s", len(feat_cols), feat_cols[:8])

    # Sort chronologically
    df = df.sort_index()
    X_all = df[feat_cols]
    y_all = df[label_col].astype(int)

    all_metrics   = []
    oof_probs_list = []
    oof_labels_list = []

    splits = list(splitter.split(df))
    if not splits:
        raise ValueError("No splits generated — dataset too small for walk-forward config")

    logger.info("Running %d walk-forward splits...", len(splits))

    for i, (tr_idx, te_idx) in enumerate(splits):
        X_tr, y_tr = X_all.iloc[tr_idx], y_all.iloc[tr_idx]
        X_te, y_te = X_all.iloc[te_idx], y_all.iloc[te_idx]

        # Drop rows with NaN in features
        tr_valid = X_tr.notna().all(axis=1) & y_tr.notna()
        te_valid = X_te.notna().all(axis=1) & y_te.notna()
        X_tr, y_tr = X_tr[tr_valid], y_tr[tr_valid]
        X_te, y_te = X_te[te_valid], y_te[te_valid]
        # Keep the filtered test slice of df for forward returns (align by iloc position)
        df_te_filtered = df.iloc[te_idx][te_valid]

        if len(y_tr) < 50 or len(y_te) < 10:
            logger.warning("Split %d: too few rows (train=%d, test=%d), skipping",
                           i+1, len(y_tr), len(y_te))
            continue

        if model_type == "lgbm":
            mdl = LGBMClassifier(params=lgbm_cfg, seed=seed)
            # Use 20% of training as early-stopping validation
            val_cut = int(len(X_tr) * 0.8)
            mdl.fit(X_tr.iloc[:val_cut], y_tr.iloc[:val_cut],
                    X_val=X_tr.iloc[val_cut:], y_val=y_tr.iloc[val_cut:])
        elif model_type == "logistic":
            mdl = LogisticBaseline(seed=seed)
            mdl.fit(X_tr, y_tr)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        probs  = mdl.predict_proba(X_te)
        preds  = np.argmax(probs, axis=1)

        # Realized forward returns for IC computation.
        # fwd_ret_1 = log(close[t+1]/close[t]) — excluded from model features.
        # Use df_te_filtered (positionally aligned to X_te after NaN filtering).
        if "fwd_ret_1" in df.columns:
            realized = df_te_filtered["fwd_ret_1"].values
        else:
            realized = None

        metrics = compute_metrics(y_te.values, preds, probs, realized)

        # Cross-sectional IC per date (correct IC — not pooled row-level)
        cs_ic = compute_cs_ic(df_te_filtered, probs, label_col)
        metrics["ic"]          = cs_ic["mean_ic"]
        metrics["ic_std"]      = cs_ic["std_ic"]
        metrics["ic_tstat_nw"] = cs_ic["ic_tstat_nw"]
        metrics["ic_n_dates"]  = cs_ic["n_dates"]
        # keep ic_series for diagnostics (not serialised to JSON by default)
        metrics["_ic_series"]  = cs_ic.get("ic_series", {})

        metrics["split"]    = i + 1
        metrics["n_train"]  = len(y_tr)
        metrics["n_test"]   = len(y_te)
        metrics["n_up"]     = int((y_te == 2).sum())
        metrics["n_flat"]   = int((y_te == 1).sum())
        metrics["n_down"]   = int((y_te == 0).sum())
        all_metrics.append(metrics)

        oof_probs_list.append(probs)
        oof_labels_list.append(y_te.values)

        logger.info(
            "  Split %d: acc=%.3f  ba=%.3f  f1=%.3f  logloss=%.3f  "
            "auc=%.3f  IC=%.4f (NW-t=%.2f, n=%d dates)",
            i+1, metrics["accuracy"], metrics["balanced_accuracy"],
            metrics["f1_macro"], metrics["log_loss"], metrics["auc_ovr"],
            metrics["ic"] if not np.isnan(metrics["ic"]) else 0.0,
            metrics["ic_tstat_nw"] if not np.isnan(metrics["ic_tstat_nw"]) else 0.0,
            metrics["ic_n_dates"],
        )

    if not all_metrics:
        raise ValueError("All splits skipped — check data size and config")

    oof_probs  = np.vstack(oof_probs_list)
    oof_labels = np.concatenate(oof_labels_list)

    # Train final model on all clean data
    all_valid = X_all.notna().all(axis=1) & y_all.notna()
    logger.info("Training final model on all %d rows...", all_valid.sum())
    if model_type == "lgbm":
        final_model = LGBMClassifier(params=lgbm_cfg, seed=seed)
        final_model.fit(X_all[all_valid], y_all[all_valid])
    else:
        final_model = LogisticBaseline(seed=seed)
        final_model.fit(X_all[all_valid], y_all[all_valid])

    return {
        "all_metrics"  : all_metrics,
        "oof_probs"    : oof_probs,
        "oof_labels"   : oof_labels,
        "final_model"  : final_model,
        "feature_cols" : feat_cols,
    }
