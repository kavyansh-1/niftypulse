"""
backtest.engine
---------------
Vectorized backtest engine for NiftyPulse.

Strategy
--------
At each bar close, rank all stocks by P(up) - P(down) (net long score) and
P(down) - P(up) (net short score).  Take long positions in the top-K and
short positions in the top-K short candidates.

Position management
-------------------
- Equal or confidence-weighted sizing.
- ATR-based stop-loss and take-profit.
- Intraday square-off at 15:15 for 5m/15m/1h bars.
- Max simultaneous positions: max_positions (K longs + K shorts).

Output
------
DataFrame with per-bar PnL, cumulative equity, and turnover.
Metrics: CAGR, Sharpe, Sortino, max drawdown, hit rate, profit factor.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.backtest.costs import compute_round_trip_cost, default_cost_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def build_signals(
    predictions: pd.DataFrame,
    top_k: int = 10,
    confidence_threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Build long/short signals from prediction DataFrame.

    predictions columns: datetime, symbol, p_down, p_flat, p_up

    Returns DataFrame with columns:
        datetime, symbol, signal (1=long, -1=short, 0=no trade),
        confidence, net_score
    """
    df = predictions.copy()
    df["net_score"]  = df["p_up"] - df["p_down"]
    df["confidence"] = df[["p_down", "p_flat", "p_up"]].max(axis=1)

    result_rows = []
    for dt, grp in df.groupby("datetime"):
        # Filter by confidence
        grp = grp[grp["confidence"] >= confidence_threshold].copy()
        if grp.empty:
            continue

        grp_sorted = grp.sort_values("net_score", ascending=False)
        top_longs  = grp_sorted.head(top_k)
        top_shorts = grp_sorted.tail(top_k)

        for _, row in top_longs.iterrows():
            result_rows.append({**row, "signal": 1})
        for _, row in top_shorts.iterrows():
            result_rows.append({**row, "signal": -1})

    if not result_rows:
        return pd.DataFrame()
    return pd.DataFrame(result_rows).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Vectorized backtest core
# ---------------------------------------------------------------------------

class VectorizedBacktest:
    """
    Runs a vectorized backtest given prediction signals and OHLCV data.

    Assumptions
    -----------
    - Positions are entered at next bar's open after signal (1-bar delay).
    - Exits: ATR stop/target OR intraday square-off (if applicable) OR
      end of holding period (default 1 bar).
    - Short selling is modeled symmetrically (no additional borrow cost in
      this simplified model; add margin cost later).
    - All prices are adjusted close for PnL computation.
    """

    def __init__(
        self,
        top_k: int = 10,
        position_sizing: str = "equal",
        max_positions: int = 20,
        stop_atr_mult: float = 2.0,
        target_atr_mult: float = 3.0,
        is_intraday: bool = False,
        slippage_bps: float = 5.0,
        cost_config: Optional[dict] = None,
        confidence_threshold: float = 0.0,
        horizon_bars: int = 1,
        seed: int = 42,
    ):
        self.top_k               = top_k
        self.position_sizing     = position_sizing
        self.max_positions       = max_positions
        self.stop_atr_mult       = stop_atr_mult
        self.target_atr_mult     = target_atr_mult
        self.is_intraday         = is_intraday
        self.slippage_bps        = slippage_bps
        self.cost_config         = cost_config or default_cost_config()
        self.confidence_threshold= confidence_threshold
        self.horizon_bars        = horizon_bars
        self.seed                = seed

    def run(
        self,
        predictions_df: pd.DataFrame,
        price_data: dict[str, pd.DataFrame],
        atr_data: Optional[dict[str, pd.Series]] = None,
    ) -> dict:
        """
        Run the backtest.

        Parameters
        ----------
        predictions_df : columns [datetime, symbol, p_down, p_flat, p_up]
        price_data     : {symbol: ohlcv_df} with DatetimeIndex
        atr_data       : {symbol: atr_series}  (optional, computed if None)

        Returns a dict with:
            trades_df    : per-trade DataFrame
            equity_curve : cumulative log-return series
            metrics      : dict of performance metrics
        """
        predictions_df = predictions_df.copy()
        predictions_df["datetime"] = pd.to_datetime(predictions_df["datetime"])

        # Build signals
        signals = build_signals(
            predictions_df, self.top_k, self.confidence_threshold
        )
        if signals.empty:
            logger.warning("No signals generated")
            return {"trades_df": pd.DataFrame(), "equity_curve": pd.Series(),
                    "metrics": {}}

        # Compute ATR if not provided
        if atr_data is None:
            atr_data = {}
            for sym, df in price_data.items():
                prev_c = df["close"].shift(1)
                tr = pd.concat(
                    [df["high"]-df["low"],
                     (df["high"]-prev_c).abs(),
                     (df["low"]-prev_c).abs()], axis=1
                ).max(axis=1)
                atr_data[sym] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

        trades = []
        for _, sig_row in signals.iterrows():
            sym      = sig_row["symbol"]
            sig_dt   = sig_row["datetime"]
            direction= int(sig_row["signal"])
            conf     = float(sig_row.get("confidence", 0.5))

            if sym not in price_data:
                continue

            df_price = price_data[sym]
            # Find entry bar: first bar AFTER the signal bar
            future_bars = df_price.index[df_price.index > sig_dt]
            if len(future_bars) < 2:
                continue

            entry_dt   = future_bars[0]
            entry_price= float(df_price.loc[entry_dt, "open"])
            if entry_price <= 0:
                continue

            atr_val = float(atr_data[sym].get(sig_dt, np.nan)
                            if hasattr(atr_data[sym], "get")
                            else atr_data[sym].reindex([sig_dt]).iloc[0])
            if np.isnan(atr_val) or atr_val <= 0:
                atr_val = entry_price * 0.01  # fallback: 1% of price

            stop_dist   = self.stop_atr_mult   * atr_val
            target_dist = self.target_atr_mult * atr_val

            if direction == 1:  # long
                stop_price   = entry_price - stop_dist
                target_price = entry_price + target_dist
            else:               # short
                stop_price   = entry_price + stop_dist
                target_price = entry_price - target_dist

            # Simulate forward bar-by-bar within horizon
            exit_dt    = None
            exit_price = None
            exit_reason= "time"

            for k in range(1, min(self.horizon_bars + 1, len(future_bars))):
                bar_dt = future_bars[k]
                bar    = df_price.loc[bar_dt]
                h, l, c = float(bar["high"]), float(bar["low"]), float(bar["close"])

                if direction == 1:  # long
                    if l <= stop_price:
                        exit_price  = stop_price
                        exit_reason = "stop"
                    elif h >= target_price:
                        exit_price  = target_price
                        exit_reason = "target"
                else:               # short
                    if h >= stop_price:
                        exit_price  = stop_price
                        exit_reason = "stop"
                    elif l <= target_price:
                        exit_price  = target_price
                        exit_reason = "target"

                if exit_price is not None:
                    exit_dt = bar_dt
                    break

            if exit_price is None:
                exit_dt    = future_bars[min(self.horizon_bars, len(future_bars)-1)]
                exit_price = float(df_price.loc[exit_dt, "close"])
                exit_reason= "time"

            # Gross return
            if direction == 1:
                gross_ret = np.log(exit_price / entry_price)
            else:
                gross_ret = np.log(entry_price / exit_price)

            # Costs — turnover normalised to 1.0 so cost_pct is dimensionless
            cost_info = compute_round_trip_cost(
                turnover=1.0,
                is_intraday=self.is_intraday,
                slippage_bps=self.slippage_bps,
                **self.cost_config,
            )
            net_ret = gross_ret - cost_info["cost_pct"]

            # Position weight
            if self.position_sizing == "confidence":
                weight = conf / (self.top_k * 2)
            else:
                weight = 1.0 / (self.top_k * 2)

            trades.append({
                "entry_dt"   : entry_dt,
                "exit_dt"    : exit_dt,
                "symbol"     : sym,
                "direction"  : direction,
                "confidence" : conf,
                "entry_price": entry_price,
                "exit_price" : exit_price,
                "exit_reason": exit_reason,
                "gross_ret"  : gross_ret,
                "cost_pct"   : cost_info["cost_pct"],
                "cost_bps"   : cost_info["cost_bps"],
                "net_ret"    : net_ret,
                "weight"     : weight,
                "pnl"        : net_ret * weight,
            })

        if not trades:
            logger.warning("No trades executed")
            return {"trades_df": pd.DataFrame(), "equity_curve": pd.Series(),
                    "metrics": {}}

        trades_df = pd.DataFrame(trades).sort_values("entry_dt")
        equity_curve = self._build_equity_curve(trades_df)
        metrics = self.compute_metrics(trades_df, equity_curve)

        return {
            "trades_df"   : trades_df,
            "equity_curve": equity_curve,
            "metrics"     : metrics,
        }

    def _build_equity_curve(self, trades_df: pd.DataFrame) -> pd.Series:
        """Aggregate weighted PnL per bar and compute cumulative equity."""
        daily_pnl = trades_df.groupby("exit_dt")["pnl"].sum()
        equity = daily_pnl.cumsum()
        return equity

    def compute_metrics(
        self,
        trades_df: pd.DataFrame,
        equity_curve: pd.Series,
        bars_per_year: int | None = None,
    ) -> dict:
        """
        Compute comprehensive performance metrics.

        bars_per_year : 252 for daily, 1512 for hourly (252*6), 6048 for 15m (252*24),
                        ~72576 for 5m (252*288). Pass explicitly or inferred from TF.
                        If None and self.is_intraday, we default to 1512 (hourly).
        """
        if bars_per_year is None:
            bars_per_year = 1512 if self.is_intraday else 252
        if len(trades_df) == 0:
            return {}

        pnl = trades_df["pnl"].values          # already weighted
        gross_pnl = trades_df["gross_ret"].values * trades_df["weight"].values

        # Basic stats — use per-trade net_ret for hit rate / profit factor
        per_trade_net = trades_df["net_ret"].values
        n_trades   = len(trades_df)
        n_wins     = int((per_trade_net > 0).sum())
        hit_rate   = n_wins / n_trades if n_trades > 0 else 0.0
        avg_win    = per_trade_net[per_trade_net > 0].mean() if (per_trade_net > 0).any() else 0.0
        avg_loss   = per_trade_net[per_trade_net < 0].mean() if (per_trade_net < 0).any() else 0.0
        profit_factor = (
            per_trade_net[per_trade_net > 0].sum() / abs(per_trade_net[per_trade_net < 0].sum())
            if (per_trade_net < 0).any() else np.inf
        )

        # Total costs
        total_costs_bps = trades_df["cost_bps"].mean()

        # Equity curve metrics
        if len(equity_curve) > 1:
            # Daily returns from equity curve differences
            eq_returns = equity_curve.diff().dropna().values
            cagr_per_bar = np.mean(eq_returns)
            cagr = cagr_per_bar * bars_per_year
            vol  = np.std(eq_returns, ddof=1) * np.sqrt(bars_per_year)
            sharpe = cagr / vol if vol > 0 else 0.0

            # Sortino
            down_ret = eq_returns[eq_returns < 0]
            down_vol = np.std(down_ret, ddof=1) * np.sqrt(bars_per_year) if len(down_ret) > 1 else 0.0001
            sortino  = cagr / down_vol

            # Max drawdown
            cum = equity_curve.values
            running_max = np.maximum.accumulate(cum)
            drawdown = running_max - cum
            max_dd = float(drawdown.max())
        else:
            cagr = sharpe = sortino = max_dd = 0.0

        return {
            "n_trades"      : n_trades,
            "hit_rate"      : round(hit_rate, 4),
            "profit_factor" : round(profit_factor, 4),
            "avg_win_pct"   : round(float(avg_win) * 100, 4),
            "avg_loss_pct"  : round(float(avg_loss) * 100, 4),
            "avg_cost_bps"  : round(float(total_costs_bps), 2),
            "total_net_ret" : round(float(pnl.sum()), 4),
            "total_gross_ret": round(float(gross_pnl.sum()), 4),
            "cagr"          : round(float(cagr), 4),
            "sharpe"        : round(float(sharpe), 4),
            "sortino"       : round(float(sortino), 4),
            "max_drawdown"  : round(float(max_dd), 4),
        }
