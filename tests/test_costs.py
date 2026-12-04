"""
test_costs.py
-------------
Unit tests for the transaction cost model.

NSE rates (FY2024-25):
  Delivery STT  : 0.1% BUY and SELL (10 bps each side)
  Intraday STT  : 0.025% SELL only (2.5 bps sell, 0 buy)
  Stamp duty    : 0.015% BUY delivery, 0.003% BUY intraday
  Exchange      : 0.00345% (0.345 bps) per side
  SEBI          : 0.0001% (0.01 bps) per side
  GST           : 18% on (brokerage + exchange + sebi)
  Brokerage     : 0 (discount broker below Rs67k)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.backtest.costs import compute_one_way_cost, compute_round_trip_cost


# ---------------------------------------------------------------------------
# STT — delivery
# ---------------------------------------------------------------------------

def test_delivery_buy_stt_10bps():
    """Delivery buy STT = 0.1% = 100 on 100,000 turnover."""
    result = compute_one_way_cost(100_000, is_buy=True, is_intraday=False)
    assert abs(result["stt"] - 100.0) < 1e-6, f"Expected 100.0, got {result['stt']}"


def test_delivery_sell_stt_10bps():
    """Delivery sell STT = 0.1% = 100 on 100,000 turnover."""
    result = compute_one_way_cost(100_000, is_buy=False, is_intraday=False)
    assert abs(result["stt"] - 100.0) < 1e-6, f"Expected 100.0, got {result['stt']}"


# ---------------------------------------------------------------------------
# STT — intraday
# ---------------------------------------------------------------------------

def test_intraday_buy_stt_zero():
    """Intraday buy STT = 0."""
    result = compute_one_way_cost(100_000, is_buy=True, is_intraday=True)
    assert result["stt"] == 0.0, f"Expected 0.0, got {result['stt']}"


def test_intraday_sell_stt_25():
    """Intraday sell STT = 0.025% = 25 on 100,000 turnover."""
    result = compute_one_way_cost(100_000, is_buy=False, is_intraday=True)
    assert abs(result["stt"] - 25.0) < 1e-6, f"Expected 25.0, got {result['stt']}"


# ---------------------------------------------------------------------------
# Stamp duty
# ---------------------------------------------------------------------------

def test_stamp_duty_buy_only():
    """Stamp duty only on buy side."""
    buy  = compute_one_way_cost(100_000, is_buy=True,  is_intraday=False)
    sell = compute_one_way_cost(100_000, is_buy=False, is_intraday=False)
    assert buy["stamp_duty"] > 0
    assert sell["stamp_duty"] == 0.0


def test_stamp_duty_delivery_15bps():
    """Delivery stamp duty = 0.015% = 15 on 100,000 turnover."""
    result = compute_one_way_cost(100_000, is_buy=True, is_intraday=False)
    assert abs(result["stamp_duty"] - 15.0) < 1e-6, f"Expected 15.0, got {result['stamp_duty']}"


def test_stamp_duty_intraday_3bps():
    """Intraday stamp duty = 0.003% = 3 on 100,000 turnover."""
    result = compute_one_way_cost(100_000, is_buy=True, is_intraday=True)
    assert abs(result["stamp_duty"] - 3.0) < 1e-6, f"Expected 3.0, got {result['stamp_duty']}"


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------

def test_round_trip_higher_than_one_way():
    """Round-trip cost > either one-way cost."""
    rt = compute_round_trip_cost(100_000, is_intraday=False, slippage_bps=5)
    buy = compute_one_way_cost(100_000, is_buy=True,  is_intraday=False)
    assert rt["cost_abs"] > buy["total"]


def test_delivery_round_trip_bps():
    """
    Delivery round-trip:
      buy STT  10 bps, sell STT  10 bps → 20 bps STT
      stamp    1.5 bps buy only
      exchange 0.345 * 2 = 0.69 bps
      sebi     0.01 * 2 = 0.02 bps
      gst      18% * (0 + 0.69 + 0.02) ≈ 0.13 bps
      slippage 5 bps (buy side) + 5 bps (sell side, applied as a single 5 bps line)
      Total ≈ 20 + 1.5 + 0.69 + 0.02 + 0.13 + 5 ≈ 27 bps
      Range check: 20 < cost_bps < 50
    """
    rt = compute_round_trip_cost(100_000, is_intraday=False, slippage_bps=5)
    assert 20 < rt["cost_bps"] < 50, f"Unexpected delivery round-trip cost: {rt['cost_bps']:.2f} bps"


def test_intraday_cheaper_than_delivery():
    """Intraday STT is lower than delivery STT, so total should be cheaper."""
    rt_del = compute_round_trip_cost(100_000, is_intraday=False, slippage_bps=5)
    rt_int = compute_round_trip_cost(100_000, is_intraday=True,  slippage_bps=5)
    assert rt_int["cost_abs"] < rt_del["cost_abs"], (
        f"Intraday ({rt_int['cost_bps']:.1f} bps) >= delivery ({rt_del['cost_bps']:.1f} bps)"
    )


def test_zero_turnover():
    """Zero turnover should give zero cost (no division error)."""
    rt = compute_round_trip_cost(0.0, is_intraday=False, slippage_bps=5)
    assert rt["cost_abs"] == 0.0
    assert rt["cost_pct"] == 0.0


def test_delivery_buy_stt_hand_computed():
    """
    Hand-computed delivery buy leg at Rs1000 turnover, brokerage=0:
      STT        = 1000 * 10/10000 = 1.00
      exchange   = 1000 * 0.345/10000 = 0.0345
      sebi       = 1000 * 0.01/10000  = 0.001
      gst        = 18% * (0 + 0.0345 + 0.001) = 0.006381
      stamp_duty = 1000 * 1.5/10000  = 0.15
      total      ≈ 1.191881
    """
    r = compute_one_way_cost(1000, is_buy=True, is_intraday=False, brokerage_bps=0)
    expected = 1.0 + 0.0345 + 0.001 + 0.18*(0.0345+0.001) + 0.15
    assert abs(r["total"] - expected) < 1e-9, f"Expected {expected:.6f}, got {r['total']:.6f}"
