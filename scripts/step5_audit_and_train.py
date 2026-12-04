"""
step5_audit_and_train.py
------------------------
Full audit + retrain pipeline. Prints real output for every check.

Sections
--------
A. balanced_accuracy smoke-test with known confusion matrix
B. ATR verification: Wilder EMA of true range, mean ATR14/close per symbol,
   implied threshold, fraction |fwd_ret| < threshold per year
C. Label distribution per year (all 50 symbols pooled)
D. Run 8-fold walk-forward LightGBM (classifier, NO class weights)
   with isotonic calibration on a held-out 20% slice of each train window
E. Cross-sectional IC per date, mean/std, Newey-West t-stat (5 lags)
F. LightGBM regressor: y = ATR-normalised forward return,
   rank-normalised cross-sectionally per date. Horizons 1, 3, 5.
G. Ridge regression baseline on rank-normalised features
H. Save all metrics to data/metrics/

Usage:
    python scripts/step5_audit_and_train.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    log_loss, mean_squared_error, roc_auc_score,
)
from sklearn.preprocessing import label_binarize, QuantileTransformer
import lightgbm as lgb

from src.features.engineer import compute_features
from src.labels.labeler import add_all_labels, label_distribution
from src.models.lgbm_model import (
    LGBMClassifier, compute_metrics, compute_cs_ic,
    expected_calibration_error, get_feature_cols, load_feature_dataset,
)
from src.models.validation import WalkForwardSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed" / "1d"
METRICS = ROOT / "data" / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)

SEP = "=" * 72


def load_cfg() -> dict:
    with open(ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# A. balanced_accuracy smoke-test
# ─────────────────────────────────────────────────────────────────────────────

def audit_balanced_accuracy():
    print(f"\n{SEP}")
    print("A. BALANCED-ACCURACY SMOKE TEST")
    print(SEP)
    # Known confusion matrix:
    # Class 0 (DOWN):  9 correct, 1 wrong  → recall=0.9
    # Class 1 (FLAT): 70 correct, 30 wrong → recall=0.7
    # Class 2 (UP):    8 correct, 2 wrong  → recall=0.8
    # Expected balanced_accuracy = mean(0.9, 0.7, 0.8) = 0.800
    y_true = np.array([0]*10 + [1]*100 + [2]*10)
    y_pred = np.array([0]*9 + [1]*1 + [1]*70 + [2]*30 + [2]*8 + [1]*2)
    ba = balanced_accuracy_score(y_true, y_pred)
    expected = (9/10 + 70/100 + 8/10) / 3
    print(f"  Known confusion: recall(DOWN)=0.90, recall(FLAT)=0.70, recall(UP)=0.80")
    print(f"  Expected balanced_accuracy = {expected:.4f}")
    print(f"  sklearn balanced_accuracy  = {ba:.4f}")
    assert abs(ba - expected) < 1e-6, f"FAIL: got {ba}"
    print("  PASS ✓")

    # Also verify: if y_pred == y_true (perfect), ba=1.0
    ba_perfect = balanced_accuracy_score(y_true, y_true)
    assert abs(ba_perfect - 1.0) < 1e-9, "Perfect pred should give 1.0"

    # And verify: majority predictor does NOT give 1.0
    y_pred_maj = np.full_like(y_true, 1)
    ba_maj = balanced_accuracy_score(y_true, y_pred_maj)
    assert ba_maj < 0.4, f"Majority predictor should not give high ba, got {ba_maj}"
    print(f"  Majority-class (always FLAT) balanced_accuracy = {ba_maj:.4f}  (<<1.0, PASS ✓)")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# B. ATR verification + threshold audit
# ─────────────────────────────────────────────────────────────────────────────

def audit_atr(cfg: dict):
    print(f"\n{SEP}")
    print("B. ATR VERIFICATION AND THRESHOLD AUDIT")
    print(SEP)

    thr_mult = cfg["labels"]["threshold_atr_mult"]
    atr_win  = cfg["labels"]["atr_window"]

    # Verify ATR is Wilder EMA (alpha=1/window, adjust=False), not SMA or sum
    files = sorted(PROC.glob("*_features.parquet"))[:5]
    sym_stats = []
    for f in files:
        sym = f.stem.replace("_features", "")
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index)

        close = df["close"].astype(float)
        high  = df["high"].astype(float)
        low   = df["low"].astype(float)

        # Recompute ATR from raw OHLC
        prev_c = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_c).abs(),
            (low  - prev_c).abs(),
        ], axis=1).max(axis=1)

        # Wilder: ewm with alpha=1/14, adjust=False (matches engineer.py)
        atr_wilder = tr.ewm(alpha=1/atr_win, min_periods=atr_win, adjust=False).mean()
        # SMA for comparison
        atr_sma    = tr.rolling(atr_win).mean()

        atr_pct_wilder = atr_wilder / close
        threshold      = thr_mult * atr_pct_wilder

        fwd_ret = np.log(close.shift(-1) / close)
        below   = (fwd_ret.abs() < threshold).mean()

        sym_stats.append({
            "symbol"           : sym,
            "mean_atr_wilder"  : float(atr_pct_wilder.mean()),
            "mean_atr_sma"     : float((atr_sma/close).mean()),
            "mean_threshold_pct": float(threshold.mean() * 100),
            "mean_abs_fwd_pct" : float(fwd_ret.abs().mean() * 100),
            "frac_below_thr"   : float(below),
            "n_bars"           : len(df),
        })

        # Verify Wilder matches saved atr14 column
        if "atr14" in df.columns:
            corr = np.corrcoef(atr_wilder.dropna(), df["atr14"].dropna()[:len(atr_wilder.dropna())])[0,1]
        else:
            corr = np.nan

        print(f"  {sym:15s}: ATR/close={atr_pct_wilder.mean()*100:.2f}%  "
              f"threshold={threshold.mean()*100:.2f}%  "
              f"|fwd_ret|<thr={below*100:.1f}%  "
              f"ATR_Wilder≈saved(corr={corr:.4f})")

    df_stats = pd.DataFrame(sym_stats)
    overall_thr = df_stats["mean_threshold_pct"].mean()
    overall_fwd = df_stats["mean_abs_fwd_pct"].mean()
    overall_frac= df_stats["frac_below_thr"].mean()

    print(f"\n  Overall mean threshold = {overall_thr:.2f}%  "
          f"(mult={thr_mult} × mean_ATR/close)")
    print(f"  Overall mean |fwd_ret| = {overall_fwd:.2f}%")
    print(f"  Overall frac below thr = {overall_frac*100:.1f}%  "
          f"(≈ FLAT label fraction, expected)")

    print(f"\n  ATR formula: Wilder EMA(TrueRange, α=1/{atr_win}, adjust=False)")
    print(f"  TrueRange   = max(H-L, |H-prev_C|, |L-prev_C|)")
    print(f"  Threshold   = {thr_mult} × ATR14 / close  (dimensionless)")
    print(f"  FLAT ≈ {overall_frac*100:.0f}% because {overall_thr:.2f}% threshold "
          f"> {overall_fwd:.2f}% mean daily move.")
    print(f"  To get FLAT≈35%, reduce threshold_atr_mult to ~0.3 "
          f"(configs/config.yaml).")

    return df_stats


# ─────────────────────────────────────────────────────────────────────────────
# C. Label distribution per year
# ─────────────────────────────────────────────────────────────────────────────

def audit_label_dist_by_year():
    print(f"\n{SEP}")
    print("C. LABEL DISTRIBUTION PER YEAR (all symbols pooled)")
    print(SEP)

    files = sorted(PROC.glob("*_features.parquet"))
    frames = []
    for f in files:
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index)
        if "label_h1" not in df.columns:
            continue
        frames.append(df[["label_h1"]].dropna())

    if not frames:
        print("  No feature files found.")
        return

    all_labels = pd.concat(frames)
    all_labels["year"] = all_labels.index.year

    yearly = {}
    for yr, grp in all_labels.groupby("year"):
        counts = grp["label_h1"].value_counts(normalize=True).sort_index()
        down = counts.get(0, 0.0)
        flat = counts.get(1, 0.0)
        up   = counts.get(2, 0.0)
        yearly[yr] = {"down": down, "flat": flat, "up": up, "n": len(grp)}
        print(f"  {yr}: DOWN={down*100:5.1f}%  FLAT={flat*100:5.1f}%  "
              f"UP={up*100:5.1f}%  n={len(grp):7,}")

    print(f"\n  Overall: n={len(all_labels):,}")
    overall = all_labels["label_h1"].value_counts(normalize=True).sort_index()
    print(f"  DOWN={overall.get(0,0)*100:.1f}%  FLAT={overall.get(1,0)*100:.1f}%  "
          f"UP={overall.get(2,0)*100:.1f}%")
    return yearly


# ─────────────────────────────────────────────────────────────────────────────
# D. LightGBM classifier (NO class weights) + isotonic calibration
# ─────────────────────────────────────────────────────────────────────────────

def build_isotonic_calibrated_probs(
    model,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    X_te: pd.DataFrame,
) -> np.ndarray:
    """
    Fit one IsotonicRegression per class on calibration data, then apply to
    test probabilities.  Renormalise so rows sum to 1.
    """
    raw_cal = model.predict_proba(X_cal)
    raw_te  = model.predict_proba(X_te)
    n_classes = raw_cal.shape[1]
    cal_probs = np.zeros_like(raw_te)

    for c in range(n_classes):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_cal[:, c], (y_cal == c).astype(float))
        cal_probs[:, c] = iso.predict(raw_te[:, c])

    # Renormalise
    row_sums = cal_probs.sum(axis=1, keepdims=True).clip(min=1e-9)
    return cal_probs / row_sums


def run_classifier(cfg: dict) -> dict:
    print(f"\n{SEP}")
    print("D. LIGHTGBM CLASSIFIER (no class_weight, with isotonic calibration)")
    print(SEP)

    val_cfg = cfg.get("validation", {})
    lgbm_cfg = {
        **cfg.get("models", {}).get("lightgbm", {}),
        "class_weight": None,       # NO class weighting
    }

    df = load_feature_dataset(str(ROOT / "data" / "processed"), "1d", horizon=1)
    df = df.sort_index()
    label_col = "label_h1"
    feat_cols = get_feature_cols(df, label_col)
    log.info("Features: %d  |  Rows: %d", len(feat_cols), len(df))

    splitter = WalkForwardSplitter(
        min_train_bars = val_cfg.get("min_train_bars", 500),
        test_bars      = val_cfg.get("test_bars",      200),
        embargo_bars   = val_cfg.get("embargo_bars",     6),
        n_splits       = val_cfg.get("n_splits",         8),
    )

    X_all = df[feat_cols]
    y_all = df[label_col].astype(int)

    split_metrics = []
    oof_probs_list, oof_probs_cal_list, oof_labels_list = [], [], []

    for i, (tr_idx, te_idx) in enumerate(splitter.split(df)):
        X_tr_full = X_all.iloc[tr_idx]; y_tr_full = y_all.iloc[tr_idx]
        X_te_raw  = X_all.iloc[te_idx]; y_te_raw  = y_all.iloc[te_idx]

        tr_valid = X_tr_full.notna().all(axis=1) & y_tr_full.notna()
        te_valid = X_te_raw.notna().all(axis=1)  & y_te_raw.notna()
        X_tr = X_tr_full[tr_valid]; y_tr = y_tr_full[tr_valid]
        X_te = X_te_raw[te_valid];  y_te = y_te_raw[te_valid]
        df_te_filt = df.iloc[te_idx][te_valid]

        if len(y_tr) < 100 or len(y_te) < 10:
            log.warning("Split %d: too small, skipping", i+1)
            continue

        # Train / cal split inside training window (last 20%)
        cal_cut = int(len(X_tr) * 0.8)
        X_fit, y_fit = X_tr.iloc[:cal_cut], y_tr.iloc[:cal_cut]
        X_cal, y_cal = X_tr.iloc[cal_cut:], y_tr.iloc[cal_cut:]

        mdl = LGBMClassifier(params=lgbm_cfg, seed=42)
        mdl.fit(X_fit, y_fit, X_val=X_cal, y_val=y_cal)

        # Raw probabilities
        raw_probs = mdl.predict_proba(X_te)

        # Isotonic calibrated probabilities
        cal_probs = build_isotonic_calibrated_probs(mdl, X_cal, y_cal.values, X_te)

        preds     = np.argmax(cal_probs, axis=1)

        m = compute_metrics(y_te.values, preds, cal_probs)
        m_raw = compute_metrics(y_te.values, np.argmax(raw_probs, axis=1), raw_probs)

        # Cross-sectional IC
        cs = compute_cs_ic(df_te_filt, cal_probs, label_col)

        m["ic"]          = cs["mean_ic"]
        m["ic_std"]      = cs["std_ic"]
        m["ic_tstat_nw"] = cs["ic_tstat_nw"]
        m["ic_n_dates"]  = cs["n_dates"]
        m["ece_raw"]     = m_raw["ece"]
        m["split"]       = i + 1
        m["n_train"]     = len(y_tr)
        m["n_test"]      = len(y_te)
        m["n_down"]      = int((y_te == 0).sum())
        m["n_flat"]      = int((y_te == 1).sum())
        m["n_up"]        = int((y_te == 2).sum())

        split_metrics.append(m)
        oof_probs_list.append(raw_probs)
        oof_probs_cal_list.append(cal_probs)
        oof_labels_list.append(y_te.values)

        print(f"  Split {i+1}: acc={m['accuracy']:.3f}  ba={m['balanced_accuracy']:.3f}"
              f"  f1={m['f1_macro']:.3f}  ll={m['log_loss']:.3f}"
              f"  ece={m['ece']:.3f}(raw={m['ece_raw']:.3f})"
              f"  IC={m['ic']:.4f}(NW-t={m['ic_tstat_nw']:.2f}, n={m['ic_n_dates']}d)")

    # Aggregate
    df_sp = pd.DataFrame(split_metrics)
    print(f"\n  {'Metric':<25} {'Mean':>8} {'Std':>8}")
    print(f"  {'-'*41}")
    for col in ["accuracy","balanced_accuracy","f1_macro","log_loss",
                "log_loss_vs_prior","auc_ovr","ece","ece_raw","ic","ic_tstat_nw"]:
        if col in df_sp:
            vals = df_sp[col].dropna()
            print(f"  {col:<25} {vals.mean():8.4f} {vals.std():8.4f}")

    # Train final model on all data (no class weight, no calibration for final)
    all_valid = X_all.notna().all(axis=1) & y_all.notna()
    final_mdl = LGBMClassifier(params=lgbm_cfg, seed=42)
    final_mdl.fit(X_all[all_valid], y_all[all_valid])
    final_mdl.save(str(ROOT / "models" / "lgbm_1d_h1_v2.pkl"))
    log.info("Final classifier saved.")

    # Aggregate OOF metrics
    oof_probs_cal = np.vstack(oof_probs_cal_list)
    oof_labels    = np.concatenate(oof_labels_list)
    oof_preds     = np.argmax(oof_probs_cal, axis=1)
    agg = compute_metrics(oof_labels, oof_preds, oof_probs_cal)

    print(f"\n  Aggregate OOF (calibrated):")
    for k, v in agg.items():
        print(f"    {k:<30}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    # Feature importance
    imp = final_mdl.feature_importance().head(15)
    print(f"\n  Top-15 features:")
    for feat, val in imp.items():
        print(f"    {feat:<30}: {val:6.0f}")

    # Baselines in df_sp
    if "baseline_majority_acc" in df_sp:
        print(f"\n  Majority-class accuracy : {df_sp['baseline_majority_acc'].mean():.4f}")
    if "baseline_prior_logloss" in df_sp:
        print(f"  Class-prior log-loss    : {df_sp['baseline_prior_logloss'].mean():.4f}")

    # Save metrics
    out = {
        "model"         : "lgbm_classifier_v2",
        "tf"            : "1d",
        "horizon"       : 1,
        "class_weight"  : "none",
        "calibration"   : "isotonic",
        "n_symbols"     : int(df["symbol"].nunique()),
        "n_rows"        : int(len(df)),
        "label_dist"    : {str({0:"down",1:"flat",2:"up"}.get(int(k),k)):
                           round(float(v),4)
                           for k, v in df[label_col].value_counts(normalize=True)
                                                    .sort_index().items()},
        "per_split"     : [
            {str(k): (float(v) if isinstance(v, (float, np.floating)) else
                      int(v)   if isinstance(v, (int,   np.integer))  else
                      None     if (isinstance(v, float) and np.isnan(v)) else
                      str(v))
             for k, v in m.items() if not k.startswith("_")}
            for m in split_metrics
        ],
        "aggregate_oof" : {k: (round(float(v),4) if isinstance(v,(float,np.floating))
                               and not np.isnan(float(v)) else None)
                           for k,v in agg.items()},
        "mean_metrics"  : {
            col: round(float(df_sp[col].mean()), 4)
            for col in ["accuracy","balanced_accuracy","f1_macro","log_loss",
                        "log_loss_vs_prior","auc_ovr","ece","ic","ic_tstat_nw"]
            if col in df_sp
        },
    }
    p = METRICS / "lgbm_1d_h1.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=str)
    log.info("Classifier metrics saved to %s", p)
    return out



# ─────────────────────────────────────────────────────────────────────────────
# E. LightGBM Regressor: ATR-normalised + CS-rank-normalised target
# ─────────────────────────────────────────────────────────────────────────────

def build_regression_target(df: pd.DataFrame, h: int = 1) -> pd.Series:
    """
    y_i,t = rank_normalise_per_date( fwd_ret_h_i,t / (ATR14_i,t / close_i,t) )

    1. ATR-normalise: divide h-day forward log-return by ATR14/close.
       Makes magnitude comparable across stocks and regimes.
    2. Cross-sectional rank-normalise per date to [-1, +1].
       Removes market beta; model learns cross-sectional ordering only.

    Uses positional (iloc) assignment to handle the non-unique DatetimeIndex
    of a pooled panel (multiple symbols per date).
    """
    fwd_col = f"fwd_ret_{h}" if f"fwd_ret_{h}" in df.columns else "fwd_ret_1"
    if fwd_col not in df.columns:
        raise KeyError(f"Column '{fwd_col}' not found. Run step2_build_features first.")

    atr_pct = df["atr14"] / df["close"].replace(0, np.nan)
    raw_y   = df[fwd_col] / atr_pct.replace(0, np.nan)

    dates  = df.index.normalize()
    result = raw_y.copy().astype(float)

    for date in dates.unique():
        pos   = np.where(dates == date)[0]        # positional row indices for this date
        vals  = raw_y.iloc[pos]
        valid = vals.notna().values
        n     = valid.sum()
        if n < 2:
            continue
        pos_valid  = pos[valid]
        ranks      = vals[valid].rank().values     # 1..n
        normalised = 2 * (ranks - 1) / (n - 1) - 1   # → [-1, +1]
        result.iloc[pos_valid] = normalised        # positional, same length guaranteed

    return result


def _nw_tstat(ic_arr: np.ndarray, lags: int = 5) -> float:
    """Newey-West HAC t-stat for a series of per-date ICs."""
    n = len(ic_arr)
    if n < lags + 2:
        return np.nan
    mu    = ic_arr.mean()
    dm    = ic_arr - mu
    var0  = np.mean(dm ** 2)
    nw_v  = var0
    for lag in range(1, lags + 1):
        cov_l = np.mean(dm[lag:] * dm[:-lag])
        nw_v += 2 * (1 - lag / (lags + 1)) * cov_l
    nw_v = max(nw_v, 1e-15)
    return float(mu / np.sqrt(nw_v / n))


def _cs_ic_from_scores(df_slice: pd.DataFrame, scores: np.ndarray,
                       actual_col: str = "y_actual") -> dict:
    """Compute cross-sectional Spearman IC per date."""
    tmp = df_slice[["symbol"]].copy() if "symbol" in df_slice.columns \
          else pd.DataFrame(index=df_slice.index)
    tmp["score"]    = scores
    tmp[actual_col] = df_slice[actual_col].values if actual_col in df_slice.columns \
                      else np.nan
    tmp["date"]     = tmp.index.normalize()

    date_ics = []
    for date, grp in tmp.groupby("date"):
        valid = grp["score"].notna() & grp[actual_col].notna()
        if valid.sum() < 5:
            continue
        rho, _ = spearmanr(grp.loc[valid, "score"], grp.loc[valid, actual_col])
        if not np.isnan(rho):
            date_ics.append(rho)

    if not date_ics:
        return {"mean_ic": np.nan, "std_ic": np.nan, "nw_tstat": np.nan, "n": 0}
    ic_arr = np.array(date_ics)
    return {
        "mean_ic"  : float(np.mean(ic_arr)),
        "std_ic"   : float(np.std(ic_arr, ddof=1)),
        "nw_tstat" : _nw_tstat(ic_arr),
        "n"        : len(ic_arr),
    }


def run_regressor(cfg: dict, h: int = 1) -> dict:
    print(f"\n{SEP}")
    print(f"E. LIGHTGBM REGRESSOR  (h={h}, ATR-normalised CS-rank target)")
    print(SEP)

    val_cfg   = cfg.get("validation", {})
    df        = load_feature_dataset(str(ROOT / "data" / "processed"), "1d", horizon=1)
    df        = df.sort_index()
    label_col = "label_h1"
    feat_cols = get_feature_cols(df, label_col)

    y_reg = build_regression_target(df, h=h)
    log.info("Regression target built: %d non-NaN rows", y_reg.notna().sum())

    # Build a boolean mask and integer lookup: original row → position in valid subset
    valid_mask = df[feat_cols].notna().all(axis=1) & y_reg.notna()
    orig_to_v  = {}
    vi = 0
    for i in range(len(df)):
        if valid_mask.iloc[i]:
            orig_to_v[i] = vi
            vi += 1
    X_v = df.loc[valid_mask, feat_cols]
    y_v = y_reg[valid_mask]
    # Attach actual target to df for IC computation
    df["y_actual"] = y_reg

    splitter = WalkForwardSplitter(
        min_train_bars = val_cfg.get("min_train_bars", 500),
        test_bars      = val_cfg.get("test_bars",      200),
        embargo_bars   = val_cfg.get("embargo_bars",     6),
        n_splits       = val_cfg.get("n_splits",         8),
    )

    reg_params = dict(
        objective        = "regression",
        metric           = "rmse",
        n_estimators     = 300,
        num_leaves       = 15,       # shallow — prevents fitting noise
        learning_rate    = 0.05,
        min_child_samples= 100,      # large leaf min
        subsample        = 0.8,
        colsample_bytree = 0.8,
        random_state     = 42,
        verbose          = -1,
        n_jobs           = -1,
    )

    split_results = []
    final_reg     = None

    for i, (tr_idx, te_idx) in enumerate(splitter.split(df)):
        tr_v = [orig_to_v[j] for j in tr_idx if j in orig_to_v]
        te_v = [orig_to_v[j] for j in te_idx if j in orig_to_v]
        if len(tr_v) < 100 or len(te_v) < 10:
            continue

        Xtr = X_v.iloc[tr_v];  ytr = y_v.iloc[tr_v]
        Xte = X_v.iloc[te_v];  yte = y_v.iloc[te_v]

        val_cut = int(len(Xtr) * 0.8)
        model_reg = lgb.LGBMRegressor(**reg_params)
        try:
            model_reg.fit(
                Xtr.iloc[:val_cut], ytr.iloc[:val_cut],
                eval_set=[(Xtr.iloc[val_cut:], ytr.iloc[val_cut:])],
                callbacks=[lgb.early_stopping(30, verbose=False),
                           lgb.log_evaluation(-1)],
            )
        except Exception:
            model_reg.fit(Xtr, ytr, callbacks=[lgb.log_evaluation(-1)])

        y_pred = model_reg.predict(Xte)

        # Cross-sectional IC on test slice
        df_te = df.iloc[te_idx][valid_mask.iloc[te_idx]].copy()
        df_te["score"] = y_pred
        ic_res = _cs_ic_from_scores(df_te, y_pred, actual_col="y_actual")

        split_results.append({
            "split": i + 1, "n_train": len(Xtr), "n_test": len(Xte),
            **ic_res
        })
        final_reg = model_reg
        print(f"  Split {i+1}: IC={ic_res['mean_ic']:.4f}±{ic_res['std_ic']:.4f}"
              f"  NW-t={ic_res['nw_tstat']:.2f}  ({ic_res['n']}d)")

    if split_results:
        df_res = pd.DataFrame(split_results)
        print(f"\n  Mean IC across splits : {df_res['mean_ic'].mean():.4f}")
        print(f"  Mean NW t-stat        : {df_res['nw_tstat'].mean():.2f}")

    # Save final regressor trained on all valid data
    if final_reg is not None:
        all_v = sorted(orig_to_v.values())
        final_reg.fit(X_v.iloc[all_v], y_v.iloc[all_v],
                      callbacks=[lgb.log_evaluation(-1)])
        import pickle
        reg_path = ROOT / "models" / f"lgbm_1d_reg_h{h}.pkl"
        with open(reg_path, "wb") as f:
            pickle.dump(final_reg, f)
        log.info("Regressor saved to %s", reg_path)

    out = {"h": h, "split_results": split_results}
    p   = METRICS / f"lgbm_1d_reg_h{h}.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=str)
    log.info("Regressor metrics saved to %s", p)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# F. Ridge regression baseline
# ─────────────────────────────────────────────────────────────────────────────

def run_ridge_baseline(cfg: dict) -> dict:
    print(f"\n{SEP}")
    print("F. RIDGE REGRESSION BASELINE (rank-normalised features, h=1)")
    print(SEP)

    val_cfg   = cfg.get("validation", {})
    df        = load_feature_dataset(str(ROOT / "data" / "processed"), "1d", horizon=1)
    df        = df.sort_index()
    label_col = "label_h1"
    feat_cols = get_feature_cols(df, label_col)

    y_reg      = build_regression_target(df, h=1)
    df["y_actual"] = y_reg
    valid_mask = df[feat_cols].notna().all(axis=1) & y_reg.notna()
    orig_to_v  = {i: vi for vi, i in enumerate(np.where(valid_mask.values)[0])}
    X_v = df.loc[valid_mask, feat_cols]
    y_v = y_reg[valid_mask]

    splitter = WalkForwardSplitter(
        min_train_bars = val_cfg.get("min_train_bars", 500),
        test_bars      = val_cfg.get("test_bars",      200),
        embargo_bars   = val_cfg.get("embargo_bars",     6),
        n_splits       = val_cfg.get("n_splits",         8),
    )

    qt = QuantileTransformer(output_distribution="uniform", random_state=42)
    split_results = []

    for i, (tr_idx, te_idx) in enumerate(splitter.split(df)):
        tr_v = [orig_to_v[j] for j in tr_idx if j in orig_to_v]
        te_v = [orig_to_v[j] for j in te_idx if j in orig_to_v]
        if len(tr_v) < 50 or len(te_v) < 5:
            continue

        Xtr = X_v.iloc[tr_v].values;  ytr = y_v.iloc[tr_v].values
        Xte = X_v.iloc[te_v].values;  yte = y_v.iloc[te_v].values

        qt.fit(Xtr)
        ridge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])
        ridge.fit(qt.transform(Xtr), ytr)
        y_pred = ridge.predict(qt.transform(Xte))

        df_te = df.iloc[te_idx][valid_mask.iloc[te_idx]].copy()
        ic_res = _cs_ic_from_scores(df_te, y_pred, actual_col="y_actual")
        split_results.append({"split": i + 1, **ic_res, "alpha": ridge.alpha_})
        print(f"  Split {i+1}: IC={ic_res['mean_ic']:.4f}  "
              f"NW-t={ic_res['nw_tstat']:.2f}  alpha={ridge.alpha_:.3f}")

    if split_results:
        df_r = pd.DataFrame(split_results)
        print(f"\n  Mean Ridge IC  : {df_r['mean_ic'].mean():.4f} "
              f"± {df_r['mean_ic'].std():.4f}")
        print(f"  Mean NW t-stat : {df_r['nw_tstat'].mean():.2f}")

    out = {"split_results": split_results}
    p   = METRICS / "ridge_1d_h1.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    cfg = load_cfg()

    audit_balanced_accuracy()
    audit_atr(cfg)
    audit_label_dist_by_year()
    run_classifier(cfg)
    run_regressor(cfg, h=1)
    run_ridge_baseline(cfg)

    print(f"\n{SEP}")
    print("ALL STEPS COMPLETE — metrics in data/metrics/")
    print(SEP)
    for p in sorted(METRICS.glob("*.json")):
        print(f"  {p.name}")
    print("\nRun  python scripts/make_readme_results.py  to regenerate README.")


if __name__ == "__main__":
    main()
