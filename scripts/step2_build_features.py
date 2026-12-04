"""
step2_build_features.py
-----------------------
Step 2: compute features and labels for all cleaned data files and save
to data/processed/{timeframe}/{SYMBOL}_features.parquet

Usage:
    python scripts/step2_build_features.py               # all available stocks
    python scripts/step2_build_features.py --tf 1d       # specific timeframe
    python scripts/step2_build_features.py --symbol RELIANCE   # single stock
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import yaml

from src.features.engineer import (
    compute_features, add_cross_sectional_features, add_market_features
)
from src.labels.labeler import add_all_labels, label_distribution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_processed(proc_dir: Path, tf: str, symbol: str) -> pd.DataFrame | None:
    p = proc_dir / tf / f"{symbol}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df.index = pd.to_datetime(df.index)
    if df.index.tzinfo is None:
        import pytz
        df.index = df.index.tz_localize("Asia/Kolkata")
    return df


def build_features_for_timeframe(
    cfg: dict,
    tf: str,
    symbols: list[str] | None = None,
) -> None:
    proc_dir = Path(cfg["data"]["processed_dir"])
    feat_dir = proc_dir / tf
    feat_dir.mkdir(parents=True, exist_ok=True)

    tf_conf   = cfg["data"]["timeframes"][tf]
    is_intra  = tf_conf.get("session_filter", False)
    horizons  = cfg["labels"]["horizons"]
    method    = cfg["labels"]["method"]
    atr_win   = cfg["labels"]["atr_window"]
    thr_mult  = cfg["labels"]["threshold_atr_mult"]

    feat_cfg  = cfg["features"]
    ret_h     = feat_cfg["return_horizons"]
    vol_win   = feat_cfg["vol_window"]
    volz_win  = feat_cfg["volume_z_window"]
    vwap_win  = feat_cfg["vwap_window"]
    atr_w     = feat_cfg["atr_window"]

    # Discover available symbols
    available = sorted([p.stem for p in feat_dir.glob("*.parquet")
                        if not p.stem.endswith("_features")])
    if symbols:
        available = [s for s in available if s in symbols]

    if not available:
        logger.warning("No processed files found for timeframe %s", tf)
        return

    logger.info("Building features for %d symbols, timeframe=%s", len(available), tf)

    # Pass 1: compute per-stock features
    frames: dict[str, pd.DataFrame] = {}
    for sym in available:
        df_raw = load_processed(proc_dir, tf, sym)
        if df_raw is None or len(df_raw) < 50:
            logger.debug("  Skipping %s: too few bars", sym)
            continue
        try:
            df_feat = compute_features(
                df_raw,
                return_horizons=ret_h,
                vol_window=vol_win,
                volume_z_window=volz_win,
                vwap_window=vwap_win,
                atr_window=atr_w,
                is_intraday=is_intra,
            )
            # Add labels
            df_feat = add_all_labels(df_feat, horizons=horizons,
                                     method=method, atr_window=atr_win,
                                     threshold_mult=thr_mult)
            frames[sym] = df_feat
        except Exception as exc:
            logger.warning("  %s: feature error %s", sym, exc)
            continue

    if not frames:
        logger.error("No feature frames built for %s", tf)
        return

    # Pass 2: cross-sectional rank features
    if cfg["features"].get("cross_section", True) and len(frames) > 1:
        logger.info("  Adding cross-sectional rank features across %d stocks...", len(frames))
        frames = add_cross_sectional_features(
            frames, feature_cols=["ret_1", "vol_z20"]
        )

    # Pass 3: save feature files
    total_rows = 0
    for sym, df_feat in frames.items():
        out_path = feat_dir / f"{sym}_features.parquet"
        df_save = df_feat.copy()
        df_save.index = df_save.index.astype(str)
        df_save.to_parquet(out_path, engine="pyarrow", compression="snappy")
        total_rows += len(df_feat)
        # Log label distribution for first horizon
        lbl = df_feat["label_h1"].dropna()
        dist = label_distribution(lbl)
        logger.debug("  %s: %d rows | label dist: %s", sym, len(df_feat), dist)

    logger.info(
        "  Saved %d feature files, %d total rows", len(frames), total_rows
    )
    return frames


def print_summary(frames: dict[str, pd.DataFrame], tf: str) -> None:
    print(f"\n{'='*60}")
    print(f"Feature Summary — timeframe: {tf}")
    print(f"{'='*60}")
    all_lbl = []
    sample_sym = next(iter(frames))
    df_sample = frames[sample_sym]

    feat_cols = [c for c in df_sample.columns
                 if c not in ["open","high","low","close","volume","adj_close",
                               "is_gap","adj_factor"]
                 and not c.startswith("label_")]
    print(f"Feature columns ({len(feat_cols)}): {feat_cols}")
    print(f"\nSample stock: {sample_sym}  ({len(df_sample)} rows)")
    print(df_sample[feat_cols[:8]].tail(3).to_string())

    print("\nLabel distributions (all stocks, label_h1):")
    from collections import Counter
    merged = Counter()
    for sym, df in frames.items():
        lbl = df["label_h1"].dropna()
        for k, v in label_distribution(lbl).items():
            merged[k] += v
    total = sum(merged.values())
    for cls, cnt in sorted(merged.items()):
        print(f"  {cls:6s}: {cnt/total*100:.1f}%")

    # NaN rate per feature column
    nan_rates = {c: df_sample[c].isna().mean() for c in feat_cols}
    high_nan = {c: v for c, v in nan_rates.items() if v > 0.1}
    if high_nan:
        print(f"\nColumns with >10% NaN (expected for warm-up): {high_nan}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--tf", default="1d")
    p.add_argument("--symbol", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    timeframes = [tf.strip() for tf in args.tf.split(",")]
    symbols = [args.symbol] if args.symbol else None

    for tf in timeframes:
        frames = build_features_for_timeframe(cfg, tf, symbols)
        if frames:
            print_summary(frames, tf)

    logger.info("Step 2 complete.")


if __name__ == "__main__":
    main()
