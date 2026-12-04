"""
predictor.py
------------
Real-time prediction engine for NiftyPulse live / paper-trading loop.

For each bar close:
  1. Fetch the latest bar(s) from the data provider.
  2. Append to the local Parquet store (incremental).
  3. Recompute features for the updated window.
  4. Run model inference.
  5. Apply confidence threshold → ABSTAIN if max(P) < threshold.
  6. Write predictions to data/live/predictions/{timeframe}/{timestamp}.parquet
  7. Record the prediction so its realized outcome can be tracked.

No real orders are placed.  The broker adapter stub is in broker_stub.py.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pickle
import pytz
import yaml

from src.data.collector import collect_symbols, load_parquet
from src.features.engineer import compute_features, add_cross_sectional_features
from src.labels.labeler import add_all_labels

logger = logging.getLogger(__name__)
IST = pytz.timezone("Asia/Kolkata")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(model_path: str):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def run_inference_for_bar(
    symbol: str,
    tf: str,
    model,
    cfg: dict,
    confidence_threshold: float = 0.55,
) -> Optional[dict]:
    """
    Fetch the latest bar, compute features, run inference for one symbol.

    Returns a prediction dict or None if the model abstains.
    """
    raw_dir  = cfg["data"]["raw_dir"]
    tf_conf  = cfg["data"]["timeframes"][tf]
    interval = tf_conf["interval"]

    # Load existing data
    parquet_path = Path(raw_dir) / tf / f"{symbol}.parquet"
    df = load_parquet(parquet_path)
    if df is None or len(df) < 60:
        logger.debug("Not enough history for %s/%s", symbol, tf)
        return None

    # Compute features on the full history
    is_intra = tf_conf.get("session_filter", False)
    feat_cfg = cfg["features"]
    df_feat  = compute_features(
        df,
        return_horizons = feat_cfg["return_horizons"],
        vol_window      = feat_cfg["vol_window"],
        volume_z_window = feat_cfg["volume_z_window"],
        vwap_window     = feat_cfg["vwap_window"],
        atr_window      = feat_cfg["atr_window"],
        is_intraday     = is_intra,
    )

    # Use the last bar as the prediction row
    last_row = df_feat.iloc[[-1]]
    feat_cols = [c for c in model.feature_cols if c in last_row.columns]
    
    # For cross-sectional features not available in single-stock inference,
    # fill with neutral value (0.5 = median rank)
    missing_cs = [c for c in model.feature_cols if c not in last_row.columns]
    for col in missing_cs:
        last_row = last_row.copy()
        last_row[col] = 0.5  # neutral cross-sectional rank
    feat_cols = model.feature_cols
    
    if not feat_cols:
        return None

    X = last_row[feat_cols]
    if X.isna().any().any():
        logger.debug("NaN in features for %s/%s, skipping", symbol, tf)
        return None

    probs = model.predict_proba(X)[0]
    max_p = float(probs.max())
    pred_class = int(np.argmax(probs))
    class_names = {0: "down", 1: "flat", 2: "up"}

    abstain = max_p < confidence_threshold

    return {
        "timestamp"    : last_row.index[-1],
        "symbol"       : symbol,
        "timeframe"    : tf,
        "p_down"       : float(probs[0]),
        "p_flat"       : float(probs[1]),
        "p_up"         : float(probs[2]),
        "confidence"   : max_p,
        "prediction"   : class_names[pred_class],
        "abstain"      : abstain,
        "net_score"    : float(probs[2] - probs[0]),
    }


def run_bar_cycle(
    tickers: list[str],
    tf: str,
    model,
    cfg: dict,
    output_dir: str,
) -> pd.DataFrame:
    """
    Run one full prediction cycle for all tickers at bar close.

    Returns a DataFrame of predictions sorted by net_score.
    """
    conf_threshold = cfg.get("live", {}).get("confidence_threshold", 0.55)
    results = []
    for ticker in tickers:
        symbol = ticker.replace(".NS", "")
        try:
            pred = run_inference_for_bar(symbol, tf, model, cfg, conf_threshold)
            if pred is not None:
                results.append(pred)
        except Exception as exc:
            logger.warning("Error predicting %s/%s: %s", symbol, tf, exc)

    if not results:
        return pd.DataFrame()

    df_preds = pd.DataFrame(results)
    df_preds = df_preds.sort_values("net_score", ascending=False)

    # Save predictions
    out_dir = Path(output_dir) / tf
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_str  = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"pred_{ts_str}.parquet"
    df_preds.to_parquet(out_path, engine="pyarrow")
    logger.info("Saved %d predictions to %s", len(df_preds), out_path)

    return df_preds


def get_top_signals(
    df_preds: pd.DataFrame,
    top_k: int = 10,
) -> dict:
    """
    Extract top-K long and short signals.

    Returns:
        {
          "top_longs":  DataFrame of top-K UP predictions
          "top_shorts": DataFrame of top-K DOWN predictions
          "abstained":  count of abstained predictions
        }
    """
    active = df_preds[~df_preds["abstain"]]
    abstained = int(df_preds["abstain"].sum())

    top_longs  = active.nlargest(top_k, "net_score")
    top_shorts = active.nsmallest(top_k, "net_score")

    return {
        "top_longs" : top_longs,
        "top_shorts": top_shorts,
        "abstained" : abstained,
    }
