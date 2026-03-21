"""Notifier — Telegram alerts for trading events."""

import logging
from typing import Optional

import aiohttp

from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)


class Notifier:
    """Sends notifications via Telegram."""

    def __init__(self, session: Optional[aiohttp.ClientSession] = None):
        self.session = session
        self.enabled = bool(TELEGRAM_TOKEN and TELEGRAM_CHAT_ID)
        if not self.enabled:
            logger.warning("Telegram notifications disabled (missing token or chat_id)")

    async def _send(self, text: str, parse_mode: str = "HTML"):
        """Send a message to Telegram."""
        if not self.enabled:
            return

        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": parse_mode,
        }

        try:
            if self.session is None:
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status != 200:
                            logger.warning(f"Telegram API error: {resp.status}")
            else:
                async with self.session.post(url, json=payload, timeout=10) as resp:
                    if resp.status != 200:
                        logger.warning(f"Telegram API error: {resp.status}")
        except Exception as e:
            logger.error(f"Telegram send error: {e}")

    async def notify_trade(self, trade_info: dict):
        """Notify about a new trade execution."""
        text = (
            f"🎯 <b>New Trade</b>\n"
            f"Market: {trade_info.get('question', '')[:60]}\n"
            f"Side: {trade_info.get('side', '')}\n"
            f"Bet: ${trade_info.get('bet_usd', 0):.2f}\n"
            f"Edge: {trade_info.get('edge', 0):.1%}\n"
            f"Quant: {trade_info.get('quant_score', 0):+.3f}\n"
            f"Regime: {trade_info.get('regime', '')}"
        )
        await self._send(text)

    async def notify_resolve(self, trade_info: dict):
        """Notify about a resolved trade."""
        emoji = "✅" if trade_info.get("outcome") == "WIN" else "❌"
        text = (
            f"{emoji} <b>Trade Resolved: {trade_info.get('outcome', '')}</b>\n"
            f"P&L: ${trade_info.get('pnl', 0):+.2f}\n"
            f"Market: {trade_info.get('question', '')[:60]}"
        )
        await self._send(text)

    async def notify_skip(self, reason: str, market_question: str):
        """Notify about a skipped trade (light notification)."""
        text = (
            f"⏭️ Skip: {reason}\n"
            f"Market: {market_question[:60]}"
        )
        await self._send(text)

    async def notify_circuit_breaker(self, daily_pnl: float, limit: float):
        """Notify when circuit breaker is triggered."""
        text = (
            f"🛑 <b>Circuit Breaker Triggered</b>\n"
            f"Daily P&L: ${daily_pnl:.2f}\n"
            f"Limit: -${limit:.2f}\n"
            f"Trading paused for today."
        )
        await self._send(text)

    async def notify_phantom_report(self, summary: dict, gate_analysis: list):
        """Periodic phantom trade report."""
        lines = [
            f"📈 <b>Phantom Report</b>",
            f"Total tracked: {summary.get('total', 0)}",
            f"Resolved: {summary.get('resolved', 0)}",
        ]

        if summary.get("resolved", 0) > 0:
            wr = summary["would_have_won"] / summary["resolved"] * 100
            lines.append(f"Would-be WR: {wr:.1f}%")
            lines.append(f"Would-be P&L: ${summary['would_have_pnl']:+.2f}")

        if gate_analysis:
            best = gate_analysis[0]
            worst = gate_analysis[-1]
            if best.get("would_pnl", 0) > 0:
                lines.append(f"Gate costing most: {best['gate_name']} (+${best['would_pnl']:.2f} missed)")
            if worst.get("would_pnl", 0) < 0:
                lines.append(f"Gate saving most: {worst['gate_name']} (${worst['would_pnl']:.2f} avoided)")

        await self._send("\n".join(lines))

    async def notify_analytics_report(self, signal_accuracy: dict, adjustments: dict):
        """Analytics cycle report."""
        lines = [f"🔬 <b>Analytics Report</b>"]

        for name, stats in signal_accuracy.items():
            if stats.get("status") != "analyzed":
                continue
            sig = "✅" if stats.get("significant") else "➖"
            lines.append(
                f"  {name}: {stats['accuracy']:.0%} "
                f"(n={stats['n']}, p={stats.get('p_value', 1):.2f}) {sig}"
            )

        proposed = len(adjustments.get("proposed", []))
        approved = len(adjustments.get("approved", []))
        rejected = len(adjustments.get("rejected", []))
        lines.append(f"Adjustments: {approved} approved, {rejected} rejected of {proposed} proposed")

        await self._send("\n".join(lines))

    async def notify_revert(self, revert_info: dict):
        """Alert about a reverted adjustment."""
        text = (
            f"⏪ <b>Adjustment Reverted</b>\n"
            f"Type: {revert_info.get('type', '')}\n"
            f"Reason: {revert_info.get('reason', '')}"
        )
        await self._send(text)

    async def notify_health(self, status: dict):
        """Health check notification."""
        text = (
            f"💓 <b>Bot Health</b>\n"
            f"Active bets: {status.get('active_bets', 0)}\n"
            f"Today trades: {status.get('today_trades', 0)}\n"
            f"Today P&L: ${status.get('today_pnl', 0):+.2f}\n"
            f"Balance: ${status.get('balance', 0):.2f}"
        )
        await self._send(text)
