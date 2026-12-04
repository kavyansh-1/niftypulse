"""
main.py — FastAPI backend for NiftyPulse.

Endpoints:
  GET /                             Health check
  GET /predictions?timeframe=15m    Latest predictions for all stocks
  GET /stock/{symbol}               Prediction history for one stock
  GET /performance                  Backtest performance metrics
  GET /rankings?timeframe=1d&top_k=10  Top long/short rankings
  GET /calibration?timeframe=1d     Calibration curve data

Run with:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_latest_predictions(pred_dir: str, tf: str) -> pd.DataFrame:
    """Load the most recent prediction parquet for a timeframe."""
    tf_dir = Path(pred_dir) / tf
    if not tf_dir.exists():
        return pd.DataFrame()
    files = sorted(tf_dir.glob("pred_*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.read_parquet(files[-1])
    return df


def load_all_predictions(pred_dir: str, tf: str) -> pd.DataFrame:
    """Concatenate all prediction files for a timeframe."""
    tf_dir = Path(pred_dir) / tf
    if not tf_dir.exists():
        return pd.DataFrame()
    files = sorted(tf_dir.glob("pred_*.parquet"))
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files[-50:]]  # last 50 cycles
    return pd.concat(frames, ignore_index=True)


if FASTAPI_AVAILABLE:
    app = FastAPI(
        title="NiftyPulse API",
        description="ML-powered short-term direction predictions for Nifty 500 stocks",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    def health():
        return {
            "status": "ok",
            "service": "NiftyPulse",
            "timestamp": datetime.utcnow().isoformat(),
        }

    @app.get("/predictions")
    def get_predictions(
        timeframe: str = Query("1d", description="1d, 1h, 15m, or 5m"),
        top_k: int = Query(20, description="Number of results to return"),
    ):
        """Get latest predictions for all stocks on a given timeframe."""
        cfg     = load_config()
        pred_dir= cfg.get("live", {}).get("predictions_dir", "data/live/predictions")
        df      = load_latest_predictions(pred_dir, timeframe)

        if df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No predictions available for timeframe={timeframe}. Run the live loop first."
            )

        df = df.sort_values("net_score", ascending=False)
        df = df.head(top_k) if top_k > 0 else df

        # Format timestamps for JSON serialisation
        if "timestamp" in df.columns:
            df["timestamp"] = df["timestamp"].astype(str)

        return {
            "timeframe"  : timeframe,
            "n_stocks"   : len(df),
            "predictions": df.to_dict(orient="records"),
        }

    @app.get("/stock/{symbol}")
    def get_stock(
        symbol: str,
        timeframe: str = Query("1d"),
        limit: int = Query(50),
    ):
        """Get prediction history for a specific stock."""
        cfg     = load_config()
        pred_dir= cfg.get("live", {}).get("predictions_dir", "data/live/predictions")
        df      = load_all_predictions(pred_dir, timeframe)

        if df.empty:
            raise HTTPException(status_code=404, detail="No prediction data available")

        sym_upper = symbol.upper()
        df_sym = df[df["symbol"].str.upper() == sym_upper]
        if df_sym.empty:
            raise HTTPException(status_code=404, detail=f"No data for symbol {symbol}")

        df_sym = df_sym.sort_values("timestamp", ascending=False).head(limit)
        if "timestamp" in df_sym.columns:
            df_sym["timestamp"] = df_sym["timestamp"].astype(str)

        return {
            "symbol"   : symbol.upper(),
            "timeframe": timeframe,
            "history"  : df_sym.to_dict(orient="records"),
        }

    @app.get("/rankings")
    def get_rankings(
        timeframe: str = Query("1d"),
        top_k: int = Query(10),
    ):
        """Get top-K long and short rankings for a timeframe."""
        cfg     = load_config()
        pred_dir= cfg.get("live", {}).get("predictions_dir", "data/live/predictions")
        df      = load_latest_predictions(pred_dir, timeframe)

        if df.empty:
            raise HTTPException(status_code=404, detail="No predictions available")

        active = df[~df.get("abstain", pd.Series(False, index=df.index))]

        top_longs  = active.nlargest(top_k, "net_score")
        top_shorts = active.nsmallest(top_k, "net_score")

        for d in [top_longs, top_shorts]:
            if "timestamp" in d.columns:
                d["timestamp"] = d["timestamp"].astype(str)

        return {
            "timeframe" : timeframe,
            "top_longs" : top_longs.to_dict(orient="records"),
            "top_shorts": top_shorts.to_dict(orient="records"),
        }

    @app.get("/performance")
    def get_performance(timeframe: str = Query("1d")):
        """Return backtest performance metrics from saved results."""
        results_path = Path("models") / f"backtest_metrics_{timeframe}.json"
        if results_path.exists():
            import json
            with open(results_path) as f:
                return json.load(f)
        # Fallback: return a placeholder
        return {
            "timeframe": timeframe,
            "note": "Run step4_backtest.py to generate performance data",
        }

    @app.get("/calibration")
    def get_calibration(timeframe: str = Query("1d")):
        """Return calibration curve data."""
        path = Path("models") / f"calibration_{timeframe}.json"
        if path.exists():
            import json
            with open(path) as f:
                return json.load(f)
        return {"timeframe": timeframe, "note": "Calibration data not yet generated"}

else:
    # Fallback if FastAPI not installed
    app = None
    logger.warning("FastAPI not installed. Install with: pip install fastapi uvicorn")
