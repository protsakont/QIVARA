"""Executor — Polymarket CLOB execution + order tracking."""

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from config import (
    POLYMARKET_API_KEY,
    POLYMARKET_SECRET,
    POLYMARKET_PASSPHRASE,
    POLYMARKET_FUNDER,
    POLYMARKET_PRIVATE_KEY,
    POLYMARKET_PROXY,
)
from db_init import get_connection

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
RETRY_DELAY = 3.0


@dataclass
class OrderResult:
    success: bool
    order_id: str = ""
    shares: float = 0.0
    fill_price: float = 0.0
    slippage: float = 0.0
    error: str = ""


class Executor:
    """Handles Polymarket CLOB order execution."""

    def __init__(self):
        self._client = None

    def _get_client(self):
        """Lazy-init the Polymarket CLOB client."""
        if self._client is not None:
            return self._client

        try:
            from py_clob_client.client import ClobClient
            from py_clob_client.clob_types import ApiCreds

            creds = ApiCreds(
                api_key=POLYMARKET_API_KEY,
                api_secret=POLYMARKET_SECRET,
                api_passphrase=POLYMARKET_PASSPHRASE,
            )

            host = "https://clob.polymarket.com"
            self._client = ClobClient(
                host,
                key=POLYMARKET_PRIVATE_KEY,
                chain_id=137,
                creds=creds,
                funder=POLYMARKET_FUNDER,
            )

            if POLYMARKET_PROXY:
                self._client.set_proxy(POLYMARKET_PROXY)

            return self._client
        except Exception as e:
            logger.error(f"Failed to initialize CLOB client: {e}")
            return None

    async def execute_order(
        self,
        token_id: str,
        amount_usd: float,
        side: str,
        expected_price: float,
    ) -> OrderResult:
        """Execute a market order on Polymarket.

        Args:
            token_id: The CLOB token ID for YES or NO.
            amount_usd: Amount in USD to bet.
            side: "YES" or "NO" (for logging).
            expected_price: Expected fill price for slippage tracking.

        Returns:
            OrderResult with execution details.
        """
        client = self._get_client()
        if client is None:
            return OrderResult(success=False, error="CLOB client not initialized")

        for attempt in range(MAX_RETRIES + 1):
            try:
                from py_clob_client.clob_types import MarketOrderArgs, OrderType

                order_args = MarketOrderArgs(
                    token_id=token_id,
                    amount=amount_usd,
                )

                resp = client.create_and_post_order(
                    client.create_market_order(order_args)
                )

                if resp and resp.get("success"):
                    order_id = resp.get("orderID", resp.get("order_id", ""))
                    # Estimate fill
                    fill_price = expected_price
                    shares = amount_usd / fill_price if fill_price > 0 else 0
                    slippage = 0.0  # Will be updated when fill data arrives

                    logger.info(
                        f"Order executed: {side} ${amount_usd:.2f}, "
                        f"order_id={order_id}"
                    )

                    return OrderResult(
                        success=True,
                        order_id=order_id,
                        shares=shares,
                        fill_price=fill_price,
                        slippage=slippage,
                    )
                else:
                    error = resp.get("errorMsg", str(resp)) if resp else "Empty response"
                    logger.warning(f"Order failed (attempt {attempt + 1}): {error}")

            except Exception as e:
                logger.error(f"Order execution error (attempt {attempt + 1}): {e}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY)
                    continue
                return OrderResult(success=False, error=str(e))

        return OrderResult(success=False, error="Max retries exceeded")

    def save_trade(
        self,
        order_result: OrderResult,
        market_id: str,
        question: str,
        side: str,
        bet_usd: float,
        end_date: str,
        ai_probability: float,
        ai_reasoning: str,
        quant_score: float,
        signals_json: str,
        indicators_json: str,
        signal_weights_used: str,
        market_price: float,
        regime: str,
        regime_strength: float,
        btc_price: float,
        market_type: str,
        edge_pct: float,
        kelly_raw: float,
        kelly_bet: float,
        signal_direction: str,
        llm_direction: str,
    ) -> Optional[int]:
        """Save executed trade to database. Returns trade ID."""
        from zoneinfo import ZoneInfo
        hour_et = datetime.now(ZoneInfo("America/New_York")).hour

        conn = get_connection()
        try:
            cursor = conn.execute(
                """INSERT INTO trades (
                    market_id, question, side, shares, price, bet_usd,
                    order_id, end_date, fill_price, slippage,
                    ai_probability, ai_reasoning, quant_score,
                    signals_json, indicators_json, signal_weights_used,
                    market_price, regime, regime_strength, btc_price,
                    market_type, entry_hour_et,
                    edge_pct, kelly_raw, kelly_bet,
                    decision_source, signal_direction, llm_direction
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    'consensus', ?, ?
                )""",
                (
                    market_id, question, side, order_result.shares,
                    order_result.fill_price, bet_usd,
                    order_result.order_id, end_date,
                    order_result.fill_price, order_result.slippage,
                    ai_probability, ai_reasoning, quant_score,
                    signals_json, indicators_json, signal_weights_used,
                    market_price, regime, regime_strength, btc_price,
                    market_type, hour_et,
                    edge_pct, kelly_raw, kelly_bet,
                    signal_direction, llm_direction,
                ),
            )
            conn.commit()
            trade_id = cursor.lastrowid
            logger.info(f"Trade saved: id={trade_id}, {side} ${bet_usd:.2f} on {question[:50]}")
            return trade_id
        except Exception as e:
            logger.error(f"Failed to save trade: {e}", exc_info=True)
            return None
        finally:
            conn.close()

    def cleanup_stale_orders(self, max_age_hours: int = 24):
        """Remove unresolved trades older than max_age_hours with no order_id."""
        conn = get_connection()
        try:
            conn.execute(
                "DELETE FROM trades WHERE resolved = 0 AND order_id IS NULL "
                "AND created_at < datetime('now', ?)",
                (f"-{max_age_hours} hours",),
            )
            conn.commit()
        except Exception as e:
            logger.error(f"Stale order cleanup error: {e}")
        finally:
            conn.close()
