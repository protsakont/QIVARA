"""Notifier — Telegram alerts for trading events (Claude Edition)."""

import logging
from typing import Optional

import aiohttp

from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)


class Notifier:
    """Sends notifications via Telegram."""

    def __init__(
        self,
        session: Optional[aiohttp.ClientSession] = None,
        claude_client=None,
    ):
        self.session = session
        self.claude_client = claude_client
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
        source = trade_info.get("source", "consensus")
        source_tag = " [FALLBACK]" if "fallback" in source else ""
        model = trade_info.get("claude_model", "")
        model_tag = f" ({model})" if model else ""

        text = (
            f"<b>New Trade{source_tag}</b>\n"
            f"Market: {trade_info.get('question', '')[:60]}\n"
            f"Side: {trade_info.get('side', '')}\n"
            f"Bet: ${trade_info.get('bet_usd', 0):.2f}\n"
            f"Edge: {trade_info.get('edge', 0):.1%}\n"
            f"Quant: {trade_info.get('quant_score', 0):+.3f}\n"
            f"Regime: {trade_info.get('regime', '')}\n"
            f"AI: Claude{model_tag} (${trade_info.get('claude_cost', 0):.4f})"
        )
        await self._send(text)

    async def notify_resolve(self, trade_info: dict):
        """Notify about a resolved trade."""
        outcome = trade_info.get("outcome", "")
        emoji = "WIN" if outcome == "WIN" else "LOSS"
        text = (
            f"<b>Trade Resolved: {emoji}</b>\n"
            f"P&L: ${trade_info.get('pnl', 0):+.2f}\n"
            f"Market: {trade_info.get('question', '')[:60]}"
        )
        await self._send(text)

    async def notify_skip(self, reason: str, market_question: str):
        """Notify about a skipped trade (light notification)."""
        text = (
            f"Skip: {reason}\n"
            f"Market: {market_question[:60]}"
        )
        await self._send(text)

    async def notify_circuit_breaker(self, daily_pnl: float, limit: float):
        """Notify when circuit breaker is triggered."""
        text = (
            f"<b>Circuit Breaker Triggered</b>\n"
            f"Daily P&L: ${daily_pnl:.2f}\n"
            f"Limit: -${limit:.2f}\n"
            f"Trading paused for today."
        )
        await self._send(text)

    async def notify_phantom_report(self, summary: dict, gate_analysis: list):
        """Periodic phantom trade report."""
        lines = [
            f"<b>Phantom Report</b>",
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
        lines = [f"<b>Analytics Report</b>"]

        for name, stats in signal_accuracy.items():
            if stats.get("status") != "analyzed":
                continue
            sig = "[sig]" if stats.get("significant") else "[ - ]"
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
            f"<b>Adjustment Reverted</b>\n"
            f"Type: {revert_info.get('type', '')}\n"
            f"Reason: {revert_info.get('reason', '')}"
        )
        await self._send(text)

    async def notify_health(self, status: dict):
        """Health check notification."""
        claude_info = ""
        if status.get("claude_daily_cost") is not None:
            circuit = " [CIRCUIT OPEN]" if status.get("claude_circuit_open") else ""
            claude_info = (
                f"\nClaude: ${status['claude_daily_cost']:.3f} today, "
                f"{status.get('claude_daily_requests', 0)} req{circuit}"
            )

        text = (
            f"<b>Bot Health</b>\n"
            f"Active bets: {status.get('active_bets', 0)}\n"
            f"Today trades: {status.get('today_trades', 0)}\n"
            f"Today P&L: ${status.get('today_pnl', 0):+.2f}\n"
            f"Balance: ${status.get('balance', 0):.2f}"
            f"{claude_info}"
        )
        await self._send(text)

    async def notify_claude_cost_report(self):
        """Claude API cost report (called every 6 hours)."""
        if not self.claude_client:
            return

        stats = self.claude_client.get_stats()
        model_lines = []
        for model, count in stats.get("model_requests", {}).items():
            model_lines.append(f"  {model}: {count}")

        text = (
            f"<b>Claude API Cost Report</b>\n"
            f"Today: ${stats['daily_cost_usd']:.3f} / ${stats['daily_cost_limit_usd']:.2f} limit\n"
            f"Requests: {stats['daily_requests']}\n"
            f"Cache hit rate: {stats['cache_hit_rate']:.0%}\n"
            f"Circuit: {'OPEN' if stats['circuit_open'] else 'OK'}\n"
            f"Session total: ${stats['total_cost_usd']:.4f}"
        )
        if model_lines:
            text += "\n" + "\n".join(model_lines)

        await self._send(text)

    async def notify_claude_fallback(self, error: str):
        """Alert when Claude API switches to fallback mode."""
        text = (
            f"<b>Claude API Fallback Active</b>\n"
            f"Error: {error}\n"
            f"Trades will use quant-only mode (half bet size)\n"
            f"Will retry automatically"
        )
        await self._send(text)

    async def notify_claude_restored(self, downtime_seconds: float):
        """Alert when Claude API is restored after fallback."""
        text = (
            f"<b>Claude API Restored</b>\n"
            f"Normal mode resumed\n"
            f"Downtime: {downtime_seconds:.0f}s"
        )
        await self._send(text)
