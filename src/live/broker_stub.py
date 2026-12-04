"""
broker_stub.py
--------------
DISABLED broker adapter stub.  This module contains placeholder code for
connecting to a real broker API.

NO REAL ORDERS ARE PLACED by this code.  It is here only as a scaffold
for future integration.

Supported broker APIs (not implemented):
  - Zerodha Kite Connect (https://kite.trade)
  - Upstox v2 API     (https://upstox.com/developer/api-documentation)
  - Angel One SmartAPI (https://smartapi.angelbroking.com)

To enable:
  1. Set BROKER_ENABLED = True in this file.
  2. Install the relevant SDK (e.g., `pip install kiteconnect`).
  3. Supply API credentials via environment variables (never hardcode them).
  4. Implement the place_order() method body.

WARNING: Enabling real order placement without thorough testing will
result in real financial losses.  Test extensively in paper-trading mode
first.
"""

from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

# ========= BROKER INTEGRATION DISABLED =========
BROKER_ENABLED: bool = False


class BrokerStub:
    """Placeholder broker adapter.  All methods are no-ops."""

    def __init__(self):
        if BROKER_ENABLED:
            raise RuntimeError(
                "BROKER_ENABLED=True but broker integration is not implemented. "
                "See broker_stub.py for instructions."
            )
        logger.info("BrokerStub: order placement DISABLED (paper-trading mode)")

    def place_order(
        self,
        symbol: str,
        direction: str,       # "BUY" or "SELL"
        quantity: int,
        order_type: str = "MARKET",
        price: float = 0.0,
    ) -> None:
        """NO-OP: log the order that would have been placed."""
        logger.info(
            "PAPER ORDER [DISABLED]: %s %d %s @ %s (price=%.2f)",
            direction, quantity, symbol, order_type, price,
        )

    def get_positions(self) -> list:
        return []

    def get_pnl(self) -> float:
        return 0.0
