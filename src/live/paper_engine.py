"""
paper_engine.py
---------------
Paper-trading engine: logs every signal and its realized outcome.

Records:
  - prediction (p_up, p_down, p_flat, confidence, direction)
  - entry timestamp and price
  - exit timestamp and price (populated at next bar close / horizon end)
  - realized return and whether prediction was correct

This creates a live accuracy tracker so backtest expectations can be
compared to live performance (drift monitoring).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytz
import yaml

logger = logging.getLogger(__name__)
IST = pytz.timezone("Asia/Kolkata")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class PaperTradingEngine:
    """
    Records paper trades and computes realized outcomes.

    Stores an open trades log and a closed trades log.
    At each bar cycle, checks if any open trades have reached their
    exit bar and marks them closed.
    """

    def __init__(self, log_dir: str = "data/live/paper_trades"):
        self.log_dir     = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._open_path  = self.log_dir / "open_trades.parquet"
        self._closed_path= self.log_dir / "closed_trades.parquet"
        self.open_trades : pd.DataFrame = self._load(self._open_path)
        self.closed_trades: pd.DataFrame = self._load(self._closed_path)

    def _load(self, path: Path) -> pd.DataFrame:
        if path.exists():
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            return df
        return pd.DataFrame()

    def _save(self) -> None:
        if not self.open_trades.empty:
            self.open_trades.to_parquet(self._open_path)
        if not self.closed_trades.empty:
            self.closed_trades.to_parquet(self._closed_path)

    def log_signal(
        self,
        prediction: dict,
        entry_price: float,
        horizon_bars: int = 1,
    ) -> None:
        """
        Log a new paper trade from a prediction dict.
        """
        row = {
            "entry_ts"    : prediction["timestamp"],
            "symbol"      : prediction["symbol"],
            "timeframe"   : prediction["timeframe"],
            "direction"   : 1 if prediction["prediction"] == "up" else -1,
            "p_down"      : prediction["p_down"],
            "p_flat"      : prediction["p_flat"],
            "p_up"        : prediction["p_up"],
            "confidence"  : prediction["confidence"],
            "entry_price" : entry_price,
            "horizon_bars": horizon_bars,
            "exit_ts"     : pd.NaT,
            "exit_price"  : np.nan,
            "realized_ret": np.nan,
            "correct"     : np.nan,
        }
        new_row = pd.DataFrame([row]).set_index("entry_ts")
        self.open_trades = pd.concat([self.open_trades, new_row])
        self._save()

    def settle_trades(
        self,
        current_prices: dict[str, float],
        current_ts: datetime,
    ) -> int:
        """
        Close any open trades whose exit timestamp has passed.
        Returns count of closed trades.

        current_prices : {symbol: current_close_price}
        current_ts     : current bar timestamp (IST-aware)
        """
        if self.open_trades.empty:
            return 0

        settled = 0
        rows_to_close = []
        rows_to_keep  = []

        for idx, trade in self.open_trades.iterrows():
            # Check if horizon has elapsed (approximate: check by time, not bar count)
            entry_ts = pd.Timestamp(idx)
            # Very simple: if current_ts > entry_ts, treat as settled
            if current_ts <= entry_ts:
                rows_to_keep.append(trade)
                continue

            sym = trade["symbol"]
            if sym not in current_prices:
                rows_to_keep.append(trade)
                continue

            exit_price  = current_prices[sym]
            entry_price = trade["entry_price"]
            direction   = trade["direction"]

            if direction == 1:
                realized = np.log(exit_price / entry_price) if entry_price > 0 else 0.0
            else:
                realized = np.log(entry_price / exit_price) if exit_price > 0 else 0.0

            correct = int(realized > 0)

            trade_dict = trade.to_dict()
            trade_dict["exit_ts"]    = current_ts
            trade_dict["exit_price"] = exit_price
            trade_dict["realized_ret"] = realized
            trade_dict["correct"]    = correct
            rows_to_close.append(pd.DataFrame([trade_dict], index=[idx]))
            settled += 1

        if rows_to_close:
            new_closed = pd.concat(rows_to_close)
            self.closed_trades = pd.concat([self.closed_trades, new_closed])

        self.open_trades = (
            pd.DataFrame(rows_to_keep).set_index("entry_ts")
            if rows_to_keep else pd.DataFrame()
        )
        self._save()
        return settled

    def get_live_accuracy(self) -> dict:
        """Compute live accuracy metrics from closed trades."""
        if self.closed_trades.empty:
            return {"n_closed": 0}

        df = self.closed_trades.dropna(subset=["correct"])
        if len(df) == 0:
            return {"n_closed": 0}

        return {
            "n_closed"      : len(df),
            "accuracy"      : float(df["correct"].mean()),
            "mean_ret"      : float(df["realized_ret"].mean()),
            "total_ret"     : float(df["realized_ret"].sum()),
            "win_rate"      : float((df["realized_ret"] > 0).mean()),
        }
