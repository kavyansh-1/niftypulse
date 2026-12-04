"""
step1_collect_data.py
---------------------
Step 1 of the NiftyPulse build: download and clean 1d data for the
first 50 Nifty 500 stocks (the pilot set).

Usage:
    python scripts/step1_collect_data.py              # pilot 50 stocks, 1d
    python scripts/step1_collect_data.py --all        # all 500 stocks
    python scripts/step1_collect_data.py --tf 1h      # specific timeframe

Run from the niftypulse/ directory.
"""

from __future__ import annotations

import argparse
import logging
import sys
import os
from pathlib import Path

# Allow importing from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.universe import fetch_nifty500, get_pilot_symbols, load_config
from src.data.collector import collect_symbols
from src.data.cleaner import clean_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--tf", default="1d", help="Timeframe(s), comma-separated")
    p.add_argument("--all", action="store_true", help="Use all 500 symbols")
    p.add_argument("--n", type=int, default=None, help="Number of pilot symbols")
    p.add_argument("--no-incremental", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # ---- Universe ----
    logger.info("Fetching Nifty 500 universe...")
    universe_df = fetch_nifty500(args.config)
    logger.info("Universe size: %d symbols", len(universe_df))

    if args.all:
        tickers = universe_df["yf_ticker"].tolist()
        logger.info("Using full universe: %d tickers", len(tickers))
    else:
        n = args.n or cfg["data"]["pilot_symbols"]
        tickers = universe_df["yf_ticker"].tolist()[:n]
        logger.info("Using pilot set: %d tickers", len(tickers))

    timeframes = [tf.strip() for tf in args.tf.split(",")]
    incremental = not args.no_incremental

    for tf in timeframes:
        tf_conf = cfg["data"]["timeframes"][tf]
        interval = tf_conf["interval"]
        period   = tf_conf["period"]
        session_filter = tf_conf.get("session_filter", True)
        raw_dir  = cfg["data"]["raw_dir"]
        max_gap  = cfg["data"]["max_gap_bars"]
        adjusted = cfg["data"]["adjusted"]

        logger.info(
            "=== Downloading %s | interval=%s | period=%s | %d tickers ===",
            tf, interval, period, len(tickers)
        )

        results = collect_symbols(
            tickers=tickers,
            interval=interval,
            period=period,
            raw_dir=raw_dir,
            session_filter=session_filter,
            max_gap_bars=max_gap,
            adjusted=adjusted,
            incremental=incremental,
            sleep_between=0.5,
        )

        ok   = [(t, n) for t, n in results.items() if n > 0]
        fail = [t for t, n in results.items() if n < 0]
        logger.info("Download complete: %d succeeded, %d failed", len(ok), len(fail))
        if fail:
            logger.warning("Failed tickers: %s", fail[:20])

        # Print a quick bar-count table
        print(f"\n{'Ticker':<20} {'Bars':>8}")
        print("-" * 30)
        for t, n in ok[:20]:
            print(f"{t:<20} {n:>8}")
        if len(ok) > 20:
            print(f"  ... and {len(ok)-20} more")

    # ---- Cleaning ----
    logger.info("=== Running data cleaner ===")
    summary = clean_all(args.config, timeframes=timeframes)
    if not summary.empty:
        print("\n=== Data Quality Summary ===")
        print(summary.to_string(index=False))

        # Aggregate stats
        total_bars = summary["n_clean"].sum()
        total_gaps = summary["n_gaps"].sum()
        total_stale = summary["n_stale"].sum()
        print(f"\nTotal clean bars : {total_bars:,}")
        print(f"Total gap events : {total_gaps:,}")
        print(f"Total stale bars : {total_stale:,}")
    else:
        logger.warning("No summary generated – check that raw files exist")

    logger.info("Step 1 complete.")


if __name__ == "__main__":
    main()
