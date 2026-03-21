"""Resolver — Outcome matching + P&L calculation + signal performance recording."""

import json
import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from config import SIGNAL_NAMES
from db_init import get_connection

logger = logging.getLogger(__name__)

GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"


class TradeResolver:
    """Resolves trades and records signal performance."""

    def __init__(self, session: Optional[aiohttp.ClientSession] = None):
        self.session = session

    async def _fetch_market_outcome(self, market_id: str) -> Optional[str]:
        """Fetch market outcome from Polymarket API."""
        try:
            url = f"{GAMMA_MARKETS_URL}/{market_id}"
            if self.session is None:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            return self._extract_outcome(data)
            else:
                async with self.session.get(url, timeout=10) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return self._extract_outcome(data)
        except Exception as e:
            logger.debug(f"Failed to fetch outcome for {market_id}: {e}")
        return None

    def _extract_outcome(self, market_data: dict) -> Optional[str]:
        """Extract YES/NO outcome from market data."""
        if not market_data.get("closed", False):
            return None

        outcome_prices = market_data.get("outcomePrices", "")
        if isinstance(outcome_prices, str):
            try:
                prices = json.loads(outcome_prices)
            except Exception:
                return None
        elif isinstance(outcome_prices, list):
            prices = outcome_prices
        else:
            return None

        if len(prices) >= 2:
            yes_price = float(prices[0])
            if yes_price > 0.9:
                return "YES"
            elif yes_price < 0.1:
                return "NO"
        return None

    def _calculate_pnl(self, trade: dict, outcome: str) -> float:
        """Calculate P&L for a resolved trade."""
        bet_usd = trade["bet_usd"]
        side = trade["side"]
        shares = trade["shares"] or 0

        if side == outcome:
            # Won: each share pays $1, profit = shares - bet
            return shares - bet_usd
        else:
            # Lost: shares are worthless
            return -bet_usd

    def _record_signal_performance(self, trade_id: int, trade: dict, outcome: str):
        """Record per-signal correctness based on direction matching."""
        try:
            signals = json.loads(trade["signals_json"])
        except (json.JSONDecodeError, TypeError):
            logger.warning(f"Cannot parse signals_json for trade {trade_id}")
            return

        # Determine actual direction from outcome
        side = trade["side"]
        # If YES won → price went UP (for up_down markets) or condition was met
        # If NO won → price went DOWN or condition was not met
        actual_direction = "UP" if outcome == "YES" else "DOWN"

        conn = get_connection()
        try:
            for signal_name in SIGNAL_NAMES:
                signal_value = signals.get(signal_name, 0.0)
                if signal_value == 0:
                    continue  # Skip neutral signals

                signal_direction = "UP" if signal_value > 0 else "DOWN"
                correct = 1 if signal_direction == actual_direction else 0

                conn.execute(
                    """INSERT INTO signal_performance
                    (trade_id, signal_name, signal_value, signal_direction,
                     actual_direction, correct, market_type, regime)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        trade_id,
                        signal_name,
                        signal_value,
                        signal_direction,
                        actual_direction,
                        correct,
                        trade["market_type"],
                        trade["regime"],
                    ),
                )
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to record signal performance: {e}")
        finally:
            conn.close()

    def _update_daily_stats(self, pnl: float, won: bool, bet_usd: float):
        """Update daily_stats table."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        conn = get_connection()
        try:
            conn.execute(
                """INSERT INTO daily_stats (date, trades, wins, losses, pnl, total_bet)
                VALUES (?, 1, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    trades = trades + 1,
                    wins = wins + ?,
                    losses = losses + ?,
                    pnl = pnl + ?,
                    total_bet = total_bet + ?""",
                (
                    today,
                    1 if won else 0,
                    0 if won else 1,
                    pnl,
                    bet_usd,
                    1 if won else 0,
                    0 if won else 1,
                    pnl,
                    bet_usd,
                ),
            )
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to update daily stats: {e}")
        finally:
            conn.close()

    async def resolve_trades(self) -> list[dict]:
        """Check and resolve pending trades.

        Returns:
            List of resolved trade dicts with outcome and pnl.
        """
        conn = get_connection()
        try:
            pending = conn.execute(
                "SELECT * FROM trades WHERE resolved = 0"
            ).fetchall()
        finally:
            conn.close()

        if not pending:
            return []

        resolved = []
        for trade in pending:
            trade_dict = dict(trade)
            outcome = await self._fetch_market_outcome(trade_dict["market_id"])

            if outcome is None:
                continue  # Market not yet resolved

            pnl = self._calculate_pnl(trade_dict, outcome)
            won = trade_dict["side"] == outcome
            result = "WIN" if won else "LOSS"
            now = datetime.now(timezone.utc).isoformat()

            # Update trade
            conn = get_connection()
            try:
                conn.execute(
                    "UPDATE trades SET resolved = 1, outcome = ?, pnl = ?, resolved_at = ? "
                    "WHERE id = ?",
                    (result, pnl, now, trade_dict["id"]),
                )
                conn.commit()
            finally:
                conn.close()

            # Record signal performance (rule-based, not AI)
            self._record_signal_performance(trade_dict["id"], trade_dict, outcome)

            # Update daily stats
            self._update_daily_stats(pnl, won, trade_dict["bet_usd"])

            trade_dict["outcome"] = result
            trade_dict["pnl"] = pnl
            resolved.append(trade_dict)

            logger.info(
                f"Trade resolved: {result} ${pnl:+.2f} — {trade_dict['question'][:50]}"
            )

        return resolved
