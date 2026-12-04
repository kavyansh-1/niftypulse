"""
costs.py
--------
Indian equity transaction cost model (NSE, 2024-25 rates).

Charges per one-way leg (buy or sell separately):
  Brokerage        : flat per-order or bps of turnover (discount broker)
  STT              : Securities Transaction Tax
                     - Delivery buy  : 0.1% of turnover  (FY2024 onwards)
                     - Delivery sell : 0.1% of turnover
                     - Intraday buy  : 0 (exempt)
                     - Intraday sell : 0.025% of turnover
  Exchange txn fee : 0.00345% of turnover (NSE)
  SEBI             : 0.0001% of turnover
  GST              : 18% on (brokerage + exchange + SEBI)
  Stamp duty       : 0.015% on buy turnover, delivery
                     0.003% on buy turnover, intraday

Total round-trip cost (buy + sell) is computed by compute_round_trip_cost().

References
----------
NSE circular: https://www.nseindia.com/
SEBI: https://www.sebi.gov.in/
"""

from __future__ import annotations

import numpy as np


def compute_one_way_cost(
    turnover: float,
    is_buy: bool,
    is_intraday: bool,
    brokerage_bps: float = 0.0,
    stt_delivery_buy_bps: float = 10.0,
    stt_delivery_sell_bps: float = 10.0,
    stt_intraday_buy_bps: float = 0.0,
    stt_intraday_sell_bps: float = 2.5,
    exchange_txn_bps: float = 0.345,
    sebi_bps: float = 0.01,
    gst_pct: float = 18.0,
    stamp_duty_delivery_bps: float = 1.5,
    stamp_duty_intraday_bps: float = 0.3,
    # Legacy aliases kept for backwards compatibility
    stt_delivery_bps: float | None = None,
    stt_intraday_bps: float | None = None,
    stamp_duty_buy_bps: float | None = None,
    **_ignored,
) -> dict:
    """
    Compute one-way transaction cost for a single leg.

    Parameters
    ----------
    turnover   : notional value of the trade (price × quantity)
    is_buy     : True if buy leg, False if sell leg
    is_intraday: True for intraday (5m/15m/1h), False for delivery (1d)

    All bps params are in basis points (1 bps = 0.01%).

    Returns a dict with individual cost components and total_cost.
    """
    # Handle legacy single-sided delivery STT parameter
    if stt_delivery_bps is not None:
        stt_delivery_buy_bps  = stt_delivery_bps
        stt_delivery_sell_bps = stt_delivery_bps
    if stt_intraday_bps is not None:
        stt_intraday_sell_bps = stt_intraday_bps
    if stamp_duty_buy_bps is not None:
        stamp_duty_delivery_bps = stamp_duty_buy_bps

    # Brokerage
    brokerage = turnover * brokerage_bps / 10_000

    # STT: delivery has tax on BOTH buy and sell; intraday only on sell
    if is_intraday:
        stt_rate = stt_intraday_buy_bps if is_buy else stt_intraday_sell_bps
    else:
        stt_rate = stt_delivery_buy_bps if is_buy else stt_delivery_sell_bps
    stt = turnover * stt_rate / 10_000

    # Exchange transaction charge
    exchange = turnover * exchange_txn_bps / 10_000

    # SEBI charge
    sebi = turnover * sebi_bps / 10_000

    # GST on (brokerage + exchange + sebi)
    gst = (brokerage + exchange + sebi) * gst_pct / 100

    # Stamp duty: only on buy leg
    if is_buy:
        sd_rate = stamp_duty_intraday_bps if is_intraday else stamp_duty_delivery_bps
        stamp = turnover * sd_rate / 10_000
    else:
        stamp = 0.0

    total = brokerage + stt + exchange + sebi + gst + stamp

    return {
        "brokerage"   : brokerage,
        "stt"         : stt,
        "exchange_fee": exchange,
        "sebi_charge" : sebi,
        "gst"         : gst,
        "stamp_duty"  : stamp,
        "total"       : total,
    }


def compute_round_trip_cost(
    turnover: float,
    is_intraday: bool = False,
    slippage_bps: float = 5.0,
    **kwargs,
) -> dict:
    """
    Total round-trip cost: buy leg + sell leg + slippage.

    slippage_bps : bid-ask spread / market impact (applied to total turnover)

    Returns a dict with:
        cost_bps       : total cost in basis points of turnover
        cost_pct       : total cost as a fraction
        cost_abs       : absolute cost in ₹
        components     : {component: ₹ amount}
    """
    buy  = compute_one_way_cost(turnover, is_buy=True,  is_intraday=is_intraday, **kwargs)
    sell = compute_one_way_cost(turnover, is_buy=False, is_intraday=is_intraday, **kwargs)
    slip = turnover * slippage_bps / 10_000

    # Sum components
    components = {}
    for k in buy:
        components[f"buy_{k}"] = buy[k]
    for k in sell:
        components[f"sell_{k}"] = sell[k]
    components["slippage"] = slip

    total_abs  = buy["total"] + sell["total"] + slip
    cost_pct   = total_abs / turnover if turnover > 0 else 0.0
    cost_bps   = cost_pct * 10_000

    return {
        "cost_bps"   : cost_bps,
        "cost_pct"   : cost_pct,
        "cost_abs"   : total_abs,
        "components" : components,
    }


def apply_costs_to_returns(
    gross_return: float,
    is_intraday: bool = False,
    slippage_bps: float = 5.0,
    **kwargs,
) -> float:
    """
    Deduct round-trip transaction costs from a gross log-return.
    Assumes turnover ≈ 1 (i.e., returns and costs are both expressed as
    fractions of position size).

    gross_return : log-return of the trade
    Returns net log-return after costs.
    """
    cost = compute_round_trip_cost(
        turnover=1.0,
        is_intraday=is_intraday,
        slippage_bps=slippage_bps,
        **kwargs,
    )
    return gross_return - cost["cost_pct"]


def default_cost_config() -> dict:
    """Return the default cost parameters matching configs/config.yaml."""
    return {
        "brokerage_bps"            : 0.0,
        "stt_delivery_buy_bps"     : 10.0,
        "stt_delivery_sell_bps"    : 10.0,
        "stt_intraday_buy_bps"     : 0.0,
        "stt_intraday_sell_bps"    : 2.5,
        "exchange_txn_bps"         : 0.345,
        "sebi_bps"                 : 0.01,
        "gst_pct"                  : 18.0,
        "stamp_duty_delivery_bps"  : 1.5,
        "stamp_duty_intraday_bps"  : 0.3,
    }
