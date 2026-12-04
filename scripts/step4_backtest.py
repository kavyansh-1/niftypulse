"""
step4_backtest.py
-----------------
Step 4: Run the vectorized backtest using out-of-fold predictions from the
trained LightGBM model and report results before and after costs.

Usage:
    python scripts/step4_backtest.py
    python scripts/step4_backtest.py --tf 1d --horizon 1
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml

from src.models.lgbm_model import (
    load_feature_dataset, run_walk_forward, get_feature_cols, LGBMClassifier
)
from src.models.validation import WalkForwardSplitter
from src.backtest.engine import VectorizedBacktest
from src.backtest.costs import default_cost_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_prediction_df(
    df_sorted: pd.DataFrame,
    feat_cols: list[str],
    label_col: str,
    model: LGBMClassifier,
    splitter: WalkForwardSplitter,
) -> pd.DataFrame:
    """
    Run walk-forward inference and collect predictions with timestamps and symbols.
    """
    rows = []
    for _, te_idx in splitter.split(df_sorted):
        sub   = df_sorted.iloc[te_idx].copy()
        valid = sub[feat_cols].notna().all(axis=1) & sub[label_col].notna()
        sub   = sub[valid]
        if sub.empty:
            continue

        probs = model.predict_proba(sub[feat_cols])
        for i, (ts, row) in enumerate(sub.iterrows()):
            rows.append({
                "datetime"  : ts,
                "symbol"    : row.get("symbol", "UNKNOWN"),
                "p_down"    : float(probs[i, 0]),
                "p_flat"    : float(probs[i, 1]),
                "p_up"      : float(probs[i, 2]),
                "true_label": int(row[label_col]),
            })

    return pd.DataFrame(rows)


def load_price_data(proc_dir: str, tf: str) -> dict[str, pd.DataFrame]:
    """Load all processed OHLCV files for a timeframe."""
    feat_dir = Path(proc_dir) / tf
    price_data = {}
    for f in feat_dir.glob("*.parquet"):
        if "_features" in f.name:
            continue
        sym = f.stem
        df  = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index)
        price_data[sym] = df
    return price_data


def print_backtest_summary(result: dict, label: str) -> None:
    m = result["metrics"]
    td = result["trades_df"]
    print(f"\n{'='*60}")
    print(f"Backtest Results: {label}")
    print(f"{'='*60}")
    if not m:
        print("  No trades / empty metrics")
        return
    print(f"  Trades         : {m['n_trades']}")
    print(f"  Hit rate       : {m['hit_rate']:.1%}")
    print(f"  Profit factor  : {m['profit_factor']:.3f}")
    print(f"  Avg win        : {m['avg_win_pct']:.3f}%")
    print(f"  Avg loss       : {m['avg_loss_pct']:.3f}%")
    print(f"  Avg cost       : {m['avg_cost_bps']:.1f} bps")
    print(f"  Total gross ret: {m['total_gross_ret']*100:.2f}%")
    print(f"  Total net ret  : {m['total_net_ret']*100:.2f}%")
    print(f"  CAGR (net)     : {m['cagr']*100:.2f}%")
    print(f"  Sharpe         : {m['sharpe']:.3f}")
    print(f"  Sortino        : {m['sortino']:.3f}")
    print(f"  Max drawdown   : {m['max_drawdown']*100:.2f}%")
    if len(td) > 0:
        exit_counts = td["exit_reason"].value_counts()
        print(f"\n  Exit reasons:")
        for reason, cnt in exit_counts.items():
            print(f"    {reason:10s}: {cnt} ({cnt/len(td)*100:.1f}%)")
        print(f"\n  Top 5 symbols by trade count:")
        print(td["symbol"].value_counts().head(5).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",  default="configs/config.yaml")
    p.add_argument("--tf",      default="1d")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--seed",    type=int, default=42)
    args = p.parse_args()

    cfg       = load_config(args.config)
    proc_dir  = cfg["data"]["processed_dir"]
    bt_cfg    = cfg.get("backtest", {})
    cost_cfg  = cfg.get("costs", {})
    val_cfg   = cfg.get("validation", {})
    label_col = f"label_h{args.horizon}"

    # Map config keys to cost function parameter names
    cost_params = {
        "brokerage_bps"            : cost_cfg.get("brokerage_bps", 0.0),
        "stt_delivery_buy_bps"     : cost_cfg.get("stt_delivery_buy_bps", 10.0),
        "stt_delivery_sell_bps"    : cost_cfg.get("stt_delivery_sell_bps", 10.0),
        "stt_intraday_buy_bps"     : cost_cfg.get("stt_intraday_buy_bps", 0.0),
        "stt_intraday_sell_bps"    : cost_cfg.get("stt_intraday_sell_bps", 2.5),
        "exchange_txn_bps"         : cost_cfg.get("exchange_txn_bps", 0.345),
        "sebi_bps"                 : cost_cfg.get("sebi_bps", 0.01),
        "gst_pct"                  : cost_cfg.get("gst_pct", 18.0),
        "stamp_duty_delivery_bps"  : cost_cfg.get("stamp_duty_delivery_bps", 1.5),
        "stamp_duty_intraday_bps"  : cost_cfg.get("stamp_duty_intraday_bps", 0.3),
    }

    logger.info("Loading feature dataset...")
    df = load_feature_dataset(proc_dir, args.tf, horizon=args.horizon)
    df_sorted = df.sort_index()

    feat_cols = get_feature_cols(df_sorted, label_col)

    # Load saved model if it exists; otherwise retrain
    model_path = Path("models") / f"lgbm_{args.tf}_h{args.horizon}.pkl"
    if model_path.exists():
        logger.info("Loading saved model from %s", model_path)
        model = LGBMClassifier.load(str(model_path))
    else:
        logger.info("No saved model found — training now (this takes ~5 min)...")
        result = run_walk_forward(
            df_sorted, label_col=label_col, cfg=cfg,
            model_type="lgbm", seed=args.seed
        )
        model = result["final_model"]
        model.save(str(model_path))

    # Build walk-forward splitter for OOF inference
    splitter = WalkForwardSplitter(
        min_train_bars = val_cfg.get("min_train_bars", val_cfg.get("train_bars", 500)),
        test_bars      = val_cfg.get("test_bars", 200),
        embargo_bars   = val_cfg.get("embargo_bars", 6),
        n_splits       = val_cfg.get("n_splits", 8),
    )

    logger.info("Building OOF prediction DataFrame...")
    pred_df = build_prediction_df(df_sorted, feat_cols, label_col, model, splitter)
    logger.info("Predictions: %d rows, %d symbols", len(pred_df),
                pred_df["symbol"].nunique())

    if pred_df.empty:
        logger.error("No predictions generated")
        return

    # Load price data for backtest
    logger.info("Loading price data...")
    price_data = load_price_data(proc_dir, args.tf)
    logger.info("Price data: %d symbols", len(price_data))

    # Determine intraday flag
    is_intraday = cfg["data"]["timeframes"][args.tf].get("session_filter", False)

    # --- Backtest: GROSS (no costs, no slippage) ---
    bt_gross = VectorizedBacktest(
        top_k               = bt_cfg.get("top_k", 10),
        position_sizing     = bt_cfg.get("position_sizing", "confidence"),
        max_positions       = bt_cfg.get("max_positions", 20),
        stop_atr_mult       = bt_cfg.get("stop_atr_mult", 2.0),
        target_atr_mult     = bt_cfg.get("target_atr_mult", 3.0),
        is_intraday         = is_intraday,
        slippage_bps        = 0.0,
        cost_config         = {k: 0.0 for k in cost_params},
        confidence_threshold= cfg.get("live", {}).get("confidence_threshold", 0.0),
        horizon_bars        = args.horizon,
    )
    logger.info("Running GROSS backtest (no costs)...")
    gross_result = bt_gross.run(pred_df, price_data)

    # --- Backtest: NET (with realistic costs) ---
    bt_net = VectorizedBacktest(
        top_k               = bt_cfg.get("top_k", 10),
        position_sizing     = bt_cfg.get("position_sizing", "confidence"),
        max_positions       = bt_cfg.get("max_positions", 20),
        stop_atr_mult       = bt_cfg.get("stop_atr_mult", 2.0),
        target_atr_mult     = bt_cfg.get("target_atr_mult", 3.0),
        is_intraday         = is_intraday,
        slippage_bps        = bt_cfg.get("slippage_bps", 5.0),
        cost_config         = cost_params,
        confidence_threshold= cfg.get("live", {}).get("confidence_threshold", 0.0),
        horizon_bars        = args.horizon,
    )
    logger.info("Running NET backtest (with costs)...")
    net_result = bt_net.run(pred_df, price_data)

    print_backtest_summary(gross_result, f"GROSS (tf={args.tf}, h={args.horizon})")
    print_backtest_summary(net_result,   f"NET   (tf={args.tf}, h={args.horizon})")

    # Print cost breakdown sample
    if len(net_result["trades_df"]) > 0:
        td = net_result["trades_df"]
        print(f"\n--- Cost Breakdown (sample delivery trade on 1 share @Rs1000) ---")
        from src.backtest.costs import compute_round_trip_cost
        sample = compute_round_trip_cost(1000, is_intraday=False, slippage_bps=5.0,
                                         **cost_params)
        for k, v in sorted(sample["components"].items()):
            if v > 0:
                print(f"  {k:<25}: Rs{v:.4f}")
        print(f"  {'Total':25}: Rs{sample['cost_abs']:.4f}  "
              f"({sample['cost_bps']:.2f} bps)")

        # Bootstrap CI on Sharpe (1000 resamples)
        print(f"\n--- Bootstrap Sharpe CI (1000 resamples, 95%) ---")
        pnl_series = td.set_index("exit_dt")["pnl"].resample("D").sum().dropna()
        rng = np.random.default_rng(42)
        boot_sharpes = []
        n = len(pnl_series)
        bars_per_year = 252
        for _ in range(1000):
            sample_pnl = rng.choice(pnl_series.values, size=n, replace=True)
            mu  = sample_pnl.mean() * bars_per_year
            sig = sample_pnl.std(ddof=1) * np.sqrt(bars_per_year)
            boot_sharpes.append(mu / sig if sig > 0 else 0.0)
        lo, hi = np.percentile(boot_sharpes, [2.5, 97.5])
        print(f"  NET Sharpe (point): {net_result['metrics']['sharpe']:.3f}")
        print(f"  95% CI            : [{lo:.3f}, {hi:.3f}]")

        # Save backtest metrics JSON
        import json
        metrics_dir = Path("data/metrics")
        metrics_dir.mkdir(parents=True, exist_ok=True)
        bt_out = {
            "tf": args.tf, "horizon": args.horizon,
            "gross": gross_result["metrics"],
            "net":   net_result["metrics"],
            "sharpe_bootstrap_95ci": {"lo": round(float(lo), 3), "hi": round(float(hi), 3)},
            "cost_sample_bps": round(float(sample["cost_bps"]), 2),
        }
        # Convert numpy types
        def _safe(v):
            if isinstance(v, (np.floating, float)): return round(float(v), 4)
            if isinstance(v, (np.integer, int)):     return int(v)
            return v
        bt_out["gross"] = {k: _safe(v) for k, v in bt_out["gross"].items()}
        bt_out["net"]   = {k: _safe(v) for k, v in bt_out["net"].items()}
        json_path = metrics_dir / f"backtest_{args.tf}_h{args.horizon}.json"
        with open(json_path, "w") as f:
            json.dump(bt_out, f, indent=2)
        logger.info("Backtest metrics saved to %s", json_path)

    logger.info("Step 4 complete.")


if __name__ == "__main__":
    main()
