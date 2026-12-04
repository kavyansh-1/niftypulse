"""
step3_lgbm_only.py
------------------
Run only the LightGBM walk-forward (skip logistic baseline) and save metrics.
Writes metrics to data/metrics/lgbm_1d_h1.json for README auto-generation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml

from src.models.lgbm_model import (
    load_feature_dataset, run_walk_forward, compute_metrics,
    get_feature_cols
)
from src.models.validation import WalkForwardSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def print_metrics_table(all_metrics: list[dict], model_name: str) -> None:
    df = pd.DataFrame(all_metrics)
    print(f"\n{'='*80}")
    print(f"Walk-Forward Results: {model_name}")
    print(f"{'='*80}")
    cols = ["split", "n_train", "n_test", "accuracy", "balanced_accuracy",
            "f1_macro", "log_loss", "log_loss_vs_prior", "auc_ovr", "ece",
            "ic", "ic_tstat"]
    cols = [c for c in cols if c in df.columns]
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df[cols].to_string(index=False))
    print(f"\n--- Aggregate (mean ± std) ---")
    numeric_cols = ["accuracy", "balanced_accuracy", "f1_macro", "log_loss",
                    "log_loss_vs_prior", "auc_ovr", "ece", "ic", "ic_tstat"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    for col in numeric_cols:
        vals = df[col].dropna()
        print(f"  {col:<25}: {vals.mean():.4f} ± {vals.std():.4f}")
    # Baselines (from first split as representative)
    for bk in ["baseline_prior_logloss", "baseline_majority_acc"]:
        if bk in df.columns:
            print(f"  {bk:<25}: {df[bk].mean():.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",  default="configs/config.yaml")
    p.add_argument("--tf",      default="1d")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--seed",    type=int, default=42)
    args = p.parse_args()

    cfg = load_config(args.config)
    proc_dir  = cfg["data"]["processed_dir"]
    val_cfg   = cfg.get("validation", {})
    label_col = f"label_h{args.horizon}"

    logger.info("Loading feature dataset: tf=%s, horizon=%d", args.tf, args.horizon)
    df = load_feature_dataset(proc_dir, args.tf, horizon=args.horizon)
    df_sorted = df.sort_index()
    logger.info("Dataset shape: %s | Label: %s", df_sorted.shape, label_col)

    # Print label distribution
    lbl_counts = df_sorted[label_col].value_counts(normalize=True).sort_index()
    print("\nLabel distribution (all data):")
    for cls, frac in lbl_counts.items():
        name = {0: "down", 1: "flat", 2: "up"}.get(int(cls), str(cls))
        print(f"  {name:6s}: {frac*100:.1f}%")

    # ---- Naive persistence baseline ----
    feat_cols = get_feature_cols(df_sorted, label_col)
    all_valid = df_sorted[feat_cols].notna().all(axis=1) & df_sorted[label_col].notna()
    df_valid  = df_sorted[all_valid]
    naive_correct = []
    for sym, grp in df_valid.groupby("symbol"):
        prev = grp[label_col].shift(1).dropna()
        curr = grp[label_col].loc[prev.index]
        naive_correct.append(prev.values == curr.values)
    naive_acc = np.concatenate(naive_correct).mean() if naive_correct else float("nan")
    naive_ll  = np.log(3)

    # Class-prior baseline
    class_counts = df_valid[label_col].value_counts(normalize=True).sort_index()
    prior_logloss_val = -np.mean(np.log(
        class_counts.reindex(df_valid[label_col].astype(int)).values + 1e-15
    ))
    majority_acc = class_counts.max()

    print(f"\n--- Baselines ---")
    print(f"  Naive persistence accuracy     : {naive_acc:.4f}")
    print(f"  Majority-class accuracy        : {majority_acc:.4f}")
    print(f"  Class-prior log-loss           : {prior_logloss_val:.4f}")
    print(f"  Uniform prediction log-loss    : {naive_ll:.4f}")

    # ---- LightGBM ----
    logger.info("Training LightGBM model (8-fold WF)...")
    lgbm_result = run_walk_forward(
        df_sorted, label_col=label_col, cfg=cfg,
        model_type="lgbm", seed=args.seed,
    )
    print_metrics_table(lgbm_result["all_metrics"], "LightGBM")

    # Feature importance
    model = lgbm_result["final_model"]
    if hasattr(model, "feature_importance"):
        imp = model.feature_importance()
        print(f"\n--- Top 15 Features ---")
        print(imp.head(15).to_string())

    # ---- Aggregate OOF metrics ----
    oof_probs  = lgbm_result["oof_probs"]
    oof_labels = lgbm_result["oof_labels"]
    oof_preds  = np.argmax(oof_probs, axis=1)

    splitter = WalkForwardSplitter(
        min_train_bars = val_cfg.get("min_train_bars", val_cfg.get("train_bars", 500)),
        test_bars      = val_cfg.get("test_bars", 200),
        embargo_bars   = val_cfg.get("embargo_bars", 6),
        n_splits       = val_cfg.get("n_splits", 8),
    )
    oof_realized = []
    for _, te_idx in splitter.split(df_sorted):
        sub   = df_sorted.iloc[te_idx]
        valid = sub[feat_cols].notna().all(axis=1) & sub[label_col].notna()
        sub   = sub[valid]
        if "fwd_ret_1" in sub.columns:
            oof_realized.append(sub["fwd_ret_1"].values)
    realized_flat = np.concatenate(oof_realized) if oof_realized else None

    agg_metrics = compute_metrics(oof_labels, oof_preds, oof_probs, realized_flat)
    print(f"\n{'='*80}")
    print("Aggregate OOF Metrics (LightGBM, all folds combined)")
    print(f"{'='*80}")
    for k, v in agg_metrics.items():
        print(f"  {k:<30}: {v:.4f}")

    # ---- Save model ----
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    final_path = model_dir / f"lgbm_{args.tf}_h{args.horizon}.pkl"
    lgbm_result["final_model"].save(str(final_path))
    logger.info("Model saved to %s", final_path)

    # ---- Save metrics JSON ----
    metrics_dir = Path("data/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = {
        "tf"              : args.tf,
        "horizon"         : args.horizon,
        "n_symbols"       : int(df_sorted["symbol"].nunique()),
        "n_rows"          : int(len(df_sorted)),
        "label_dist"      : {str({0:"down",1:"flat",2:"up"}.get(int(k), k)): round(float(v), 4)
                              for k, v in lbl_counts.items()},
        "baselines"       : {
            "naive_persistence_acc" : round(float(naive_acc), 4),
            "majority_class_acc"    : round(float(majority_acc), 4),
            "class_prior_logloss"   : round(float(prior_logloss_val), 4),
            "uniform_logloss"       : round(float(naive_ll), 4),
        },
        "per_split"       : [
            {str(k): (float(v) if isinstance(v, (float, np.floating)) else
                      int(v)   if isinstance(v, (int, np.integer)) else v)
             for k, v in m.items()}
            for m in lgbm_result["all_metrics"]
        ],
        "aggregate_oof"   : {k: (round(float(v), 4) if v is not None and not np.isnan(float(v)) else None)
                             for k, v in agg_metrics.items()},
        "mean_metrics"    : {
            col: round(float(pd.DataFrame(lgbm_result["all_metrics"])[col].mean()), 4)
            for col in ["accuracy", "balanced_accuracy", "f1_macro", "log_loss",
                        "log_loss_vs_prior", "auc_ovr", "ece", "ic", "ic_tstat"]
            if col in pd.DataFrame(lgbm_result["all_metrics"]).columns
        },
    }
    json_path = metrics_dir / f"lgbm_{args.tf}_h{args.horizon}.json"
    with open(json_path, "w") as f:
        json.dump(metrics_out, f, indent=2, default=str)
    logger.info("Metrics JSON saved to %s", json_path)


if __name__ == "__main__":
    main()
