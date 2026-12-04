"""
step3_train_lgbm.py
-------------------
Step 3: Train LightGBM baseline with walk-forward validation and print metrics.

Trains two models:
  1. Logistic regression baseline
  2. LightGBM multiclass

Prints per-split and aggregate metrics for both.

Usage:
    python scripts/step3_train_lgbm.py
    python scripts/step3_train_lgbm.py --tf 1d --horizon 1
"""

from __future__ import annotations

import argparse
import logging
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml

from src.models.lgbm_model import (
    load_feature_dataset, run_walk_forward, compute_metrics,
    get_feature_cols
)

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
    print(f"\n{'='*70}")
    print(f"Walk-Forward Results: {model_name}")
    print(f"{'='*70}")
    cols = ["split", "n_train", "n_test", "accuracy", "f1_macro",
            "log_loss", "auc_ovr", "ece", "ic"]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_string(index=False, float_format="%.4f"))
    print(f"\n--- Aggregate (mean ± std) ---")
    numeric_cols = ["accuracy", "f1_macro", "log_loss", "auc_ovr", "ece", "ic"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    for col in numeric_cols:
        vals = df[col].dropna()
        print(f"  {col:<15}: {vals.mean():.4f} ± {vals.std():.4f}")


def print_feature_importance(result: dict, top_n: int = 15) -> None:
    model = result["final_model"]
    if not hasattr(model, "feature_importance"):
        return
    imp = model.feature_importance()
    print(f"\n--- Top {top_n} Features (by LightGBM split importance) ---")
    print(imp.head(top_n).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",  default="configs/config.yaml")
    p.add_argument("--tf",      default="1d")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--seed",    type=int, default=42)
    args = p.parse_args()

    cfg = load_config(args.config)
    proc_dir = cfg["data"]["processed_dir"]
    label_col = f"label_h{args.horizon}"

    logger.info("Loading feature dataset: tf=%s, horizon=%d", args.tf, args.horizon)
    df = load_feature_dataset(proc_dir, args.tf, horizon=args.horizon)
    logger.info("Dataset shape: %s | Label: %s", df.shape, label_col)

    # Print label distribution
    lbl_counts = df[label_col].value_counts(normalize=True).sort_index()
    print("\nLabel distribution (all data):")
    for cls, frac in lbl_counts.items():
        name = {0: "down", 1: "flat", 2: "up"}.get(int(cls), str(cls))
        print(f"  {name:6s}: {frac*100:.1f}%")

    # ---- Baseline: logistic regression ----
    logger.info("Training logistic regression baseline...")
    lr_result = run_walk_forward(
        df, label_col=label_col, cfg=cfg,
        model_type="logistic", seed=args.seed,
    )
    print_metrics_table(lr_result["all_metrics"], "Logistic Regression Baseline")

    # ---- LightGBM ----
    logger.info("Training LightGBM model...")
    lgbm_result = run_walk_forward(
        df, label_col=label_col, cfg=cfg,
        model_type="lgbm", seed=args.seed,
    )
    print_metrics_table(lgbm_result["all_metrics"], "LightGBM")
    print_feature_importance(lgbm_result)

    # ---- Naive persistence baseline ----
    logger.info("Computing naive persistence baseline...")
    df_sorted = df.sort_index()
    feat_cols  = get_feature_cols(df_sorted, label_col)
    all_valid  = df_sorted[feat_cols].notna().all(axis=1) & df_sorted[label_col].notna()
    df_valid   = df_sorted[all_valid]

    # Persistence per symbol: predict same as previous label
    naive_correct = []
    for sym, grp in df_valid.groupby("symbol"):
        prev = grp[label_col].shift(1).dropna()
        curr = grp[label_col].loc[prev.index]
        naive_correct.append((prev.values == curr.values))
    all_naive = np.concatenate(naive_correct)
    naive_acc = all_naive.mean()
    # Naive probs (uniform): log-loss baseline = log(3)
    naive_ll    = np.log(3)
    print(f"\n--- Naive Persistence Baseline ---")
    print(f"  Accuracy (predict same as prev bar): {naive_acc:.4f}")
    print(f"  Log-loss (uniform prediction):       {naive_ll:.4f}")

    # ---- Save model ----
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    final_path = model_dir / f"lgbm_{args.tf}_h{args.horizon}.pkl"
    lgbm_result["final_model"].save(str(final_path))

    # ---- Aggregate OOF metrics ----
    oof_probs  = lgbm_result["oof_probs"]
    oof_labels = lgbm_result["oof_labels"]
    oof_preds  = np.argmax(oof_probs, axis=1)

    # Realized returns for all OOF rows
    from src.models.validation import WalkForwardSplitter
    val_cfg = cfg.get("validation", {})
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
    print(f"\n{'='*70}")
    print("Aggregate OOF Metrics (LightGBM, all folds combined)")
    print(f"{'='*70}")
    for k, v in agg_metrics.items():
        print(f"  {k:<15}: {v:.4f}")

    logger.info("Step 3 complete. Model saved to %s", final_path)


if __name__ == "__main__":
    main()
