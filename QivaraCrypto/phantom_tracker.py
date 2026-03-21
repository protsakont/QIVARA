"""Phantom Tracker — Track skipped trades and resolve their outcomes."""

import json
import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from data_collector import MarketSnapshot
from db_init import get_connection

logger = logging.getLogger(__name__)

GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"


class PhantomTracker:
    """Tracks trades that were skipped and resolves their would-have-been outcomes."""

    def __init__(self, session: Optional[aiohttp.ClientSession] = None):
        self.session = session

    def record_phantom(
        self,
        market_id: str,
        question: str,
        direction: str,
        ai_prob: float,
        edge: float,
        bet_usd: float,
        quant_score: float,
        skip_reason: str,
        gate_name: str,
        snapshot: MarketSnapshot,
        market_type: str,
        market_price: float,
    ):
        """Record a skipped trade as a phantom trade."""
        conn = get_connection()
        try:
            conn.execute(
                """INSERT INTO phantom_trades (
                    market_id, question, would_direction, would_ai_prob,
                    would_edge, would_bet_usd, would_quant_score,
                    skip_reason, gate_name,
                    signals_json, indicators_json,
                    regime, market_type, btc_price, market_price
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    market_id,
                    question,
                    direction,
                    ai_prob,
                    edge,
                    bet_usd,
                    quant_score,
                    skip_reason,
                    gate_name,
                    json.dumps(snapshot.signals_dict()),
                    json.dumps(snapshot.indicators_dict()),
                    snapshot.regime,
                    market_type,
                    snapshot.btc_price,
                    market_price,
                ),
            )
            conn.commit()
            logger.info(
                f"Phantom recorded: {gate_name} — {question[:50]} "
                f"(would={direction}, edge={edge:.4f})"
            )
        except Exception as e:
            logger.error(f"Failed to record phantom trade: {e}")
        finally:
            conn.close()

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
            logger.debug(f"Phantom fetch error for {market_id}: {e}")
        return None

    def _extract_outcome(self, data: dict) -> Optional[str]:
        """Extract YES/NO outcome from market data."""
        if not data.get("closed", False):
            return None
        prices = data.get("outcomePrices", "")
        if isinstance(prices, str):
            try:
                prices = json.loads(prices)
            except Exception:
                return None
        if isinstance(prices, list) and len(prices) >= 2:
            yes_price = float(prices[0])
            if yes_price > 0.9:
                return "YES"
            elif yes_price < 0.1:
                return "NO"
        return None

    async def resolve_phantoms(self) -> list[dict]:
        """Resolve pending phantom trades and calculate would-have-been P&L."""
        conn = get_connection()
        try:
            pending = conn.execute(
                "SELECT * FROM phantom_trades WHERE resolved = 0"
            ).fetchall()
        finally:
            conn.close()

        if not pending:
            return []

        resolved = []
        for phantom in pending:
            p = dict(phantom)
            outcome = await self._fetch_market_outcome(p["market_id"])
            if outcome is None:
                continue

            # Calculate would-have-been P&L
            would_direction = p["would_direction"]
            bet_usd = p["would_bet_usd"]
            market_price = p["market_price"]

            if would_direction == "YES":
                price = market_price
            else:
                price = 1.0 - market_price

            would_shares = bet_usd / price if price > 0 else 0
            won = would_direction == outcome
            phantom_pnl = (would_shares - bet_usd) if won else -bet_usd

            conn = get_connection()
            try:
                conn.execute(
                    "UPDATE phantom_trades SET resolved = 1, actual_outcome = ?, "
                    "phantom_pnl = ?, phantom_won = ? WHERE id = ?",
                    (outcome, phantom_pnl, 1 if won else 0, p["id"]),
                )

                # Update daily stats phantom columns
                today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                conn.execute(
                    """INSERT INTO daily_stats (date, phantom_trades, phantom_would_win, phantom_would_pnl)
                    VALUES (?, 1, ?, ?)
                    ON CONFLICT(date) DO UPDATE SET
                        phantom_trades = phantom_trades + 1,
                        phantom_would_win = phantom_would_win + ?,
                        phantom_would_pnl = phantom_would_pnl + ?""",
                    (today, 1 if won else 0, phantom_pnl, 1 if won else 0, phantom_pnl),
                )
                conn.commit()
            finally:
                conn.close()

            p["actual_outcome"] = outcome
            p["phantom_pnl"] = phantom_pnl
            p["phantom_won"] = won
            resolved.append(p)

            logger.info(
                f"Phantom resolved: {'WON' if won else 'LOST'} ${phantom_pnl:+.2f} — "
                f"{p['question'][:50]} (gate: {p['gate_name']})"
            )

        return resolved

    def get_phantom_summary(self) -> dict:
        """Get summary of phantom trade performance."""
        conn = get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) as cnt FROM phantom_trades").fetchone()["cnt"]
            resolved_row = conn.execute(
                "SELECT COUNT(*) as cnt, "
                "SUM(CASE WHEN phantom_won = 1 THEN 1 ELSE 0 END) as wins, "
                "COALESCE(SUM(phantom_pnl), 0) as pnl "
                "FROM phantom_trades WHERE resolved = 1"
            ).fetchone()

            return {
                "total": total,
                "resolved": resolved_row["cnt"],
                "would_have_won": resolved_row["wins"],
                "would_have_pnl": resolved_row["pnl"],
            }
        finally:
            conn.close()

    def get_gate_analysis(self, min_samples: int = 30) -> list[dict]:
        """Analyze which gates help vs hurt performance."""
        conn = get_connection()
        try:
            rows = conn.execute(
                "SELECT gate_name, COUNT(*) as cnt, "
                "SUM(CASE WHEN phantom_won = 1 THEN 1 ELSE 0 END) as wins, "
                "COALESCE(SUM(phantom_pnl), 0) as pnl "
                "FROM phantom_trades WHERE resolved = 1 "
                "GROUP BY gate_name"
            ).fetchall()

            results = []
            for r in rows:
                if r["cnt"] < min_samples:
                    continue
                wr = r["wins"] / r["cnt"] * 100 if r["cnt"] > 0 else 0
                results.append({
                    "gate_name": r["gate_name"],
                    "count": r["cnt"],
                    "would_win_rate": wr,
                    "would_pnl": r["pnl"],
                    "verdict": "costly" if r["pnl"] > 0 else "helpful",
                })

            return sorted(results, key=lambda x: x["would_pnl"], reverse=True)
        finally:
            conn.close()
