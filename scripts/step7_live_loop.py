"""
step7_live_loop.py
------------------
Step 7: Live paper-trading loop.

Wakes at each bar close for the configured timeframes, pulls latest data,
computes features, runs inference, writes predictions, and logs paper trades.

Schedule (IST):
  5m  : every 5 minutes during 09:15-15:30
  15m : every 15 minutes during 09:15-15:30
  1h  : :15 of each hour during 09:15-15:30
  1d  : 15:35 daily

Usage (run in terminal, do NOT use Makefile as this is long-running):
    python scripts/step7_live_loop.py

Stop with Ctrl+C.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytz
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
IST = pytz.timezone("Asia/Kolkata")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def should_run_now(tf: str, now: datetime) -> bool:
    """Return True if the current time is a bar-close moment for `tf`."""
    h, m, s = now.hour, now.minute, now.second
    # Only run during NSE hours
    start_min = 9 * 60 + 15
    end_min   = 15 * 60 + 30
    cur_min   = h * 60 + m
    if cur_min < start_min or cur_min > end_min:
        if tf != "1d":
            return False

    if tf == "5m":
        return m % 5 == 0 and s < 10
    elif tf == "15m":
        return m % 15 == 0 and s < 10
    elif tf == "1h":
        return m == 15 and s < 10
    elif tf == "1d":
        return h == 15 and m == 35 and s < 10
    return False


def run_cycle(tf: str, cfg: dict, model, tickers: list[str]) -> None:
    """Run one full prediction cycle for a timeframe."""
    from src.live.predictor import run_bar_cycle, get_top_signals
    output_dir = cfg.get("live", {}).get("predictions_dir", "data/live/predictions")

    logger.info("=== Running %s bar cycle ===", tf)
    df_preds = run_bar_cycle(tickers, tf, model, cfg, output_dir)
    if df_preds.empty:
        logger.info("No predictions generated for %s", tf)
        return

    signals = get_top_signals(df_preds, top_k=cfg.get("backtest", {}).get("top_k", 10))
    logger.info(
        "Top longs: %d | Top shorts: %d | Abstained: %d",
        len(signals["top_longs"]),
        len(signals["top_shorts"]),
        signals["abstained"],
    )
    if not signals["top_longs"].empty:
        print(f"\n--- Top LONG signals ({tf}) ---")
        cols = ["symbol", "p_up", "p_down", "confidence", "net_score"]
        print(signals["top_longs"][cols].head(5).to_string(index=False))

    if not signals["top_shorts"].empty:
        print(f"\n--- Top SHORT signals ({tf}) ---")
        cols = ["symbol", "p_down", "p_up", "confidence", "net_score"]
        print(signals["top_shorts"][cols].head(5).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",    default="configs/config.yaml")
    p.add_argument("--tf",        default="1d", help="Run only this TF (default=all)")
    p.add_argument("--once",      action="store_true", help="Run once and exit")
    p.add_argument("--dry-run",   action="store_true", help="Just check what would fire")
    args = p.parse_args()

    cfg = load_config(args.config)

    # Load universe
    from src.data.universe import fetch_nifty500
    universe = fetch_nifty500(args.config)
    n = cfg["data"].get("pilot_symbols", 50)
    tickers = universe["yf_ticker"].tolist()[:n]

    # Load models
    import pickle
    timeframes = [args.tf] if args.tf != "all" else list(cfg["data"]["timeframes"].keys())
    models = {}
    for tf in timeframes:
        model_path = Path("models") / f"lgbm_{tf}_h1.pkl"
        if model_path.exists():
            with open(model_path, "rb") as f:
                models[tf] = pickle.load(f)
            logger.info("Loaded model for %s", tf)
        else:
            logger.warning("No model found for %s at %s", tf, model_path)

    if not models:
        logger.error("No models loaded. Run step3_train_lgbm.py first.")
        return

    if args.once or args.dry_run:
        for tf, model in models.items():
            if args.dry_run:
                logger.info("[DRY RUN] Would run cycle for %s", tf)
            else:
                run_cycle(tf, cfg, model, tickers)
        return

    # Main loop
    logger.info("Starting live loop. Press Ctrl+C to stop.")
    tick_interval = 5  # check every 5 seconds
    fired: set = set()

    try:
        while True:
            now = datetime.now(IST)
            dt_key = now.strftime("%Y%m%d_%H%M")

            for tf, model in models.items():
                key = f"{tf}_{dt_key}"
                if key not in fired and should_run_now(tf, now):
                    fired.add(key)
                    try:
                        run_cycle(tf, cfg, model, tickers)
                    except Exception as exc:
                        logger.error("Cycle error for %s: %s", tf, exc)

            # Prune fired set (keep last 1 hour of keys)
            if len(fired) > 200:
                fired = set(list(fired)[-100:])

            time.sleep(tick_interval)

    except KeyboardInterrupt:
        logger.info("Live loop stopped.")


if __name__ == "__main__":
    main()
