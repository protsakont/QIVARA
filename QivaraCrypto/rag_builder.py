"""RAG Builder — Build factual-only LLM context from DB."""

import logging
from typing import Optional

from db_init import get_connection

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 2000


def build_rag_context(
    market_type: str,
    regime: str,
    hour_et: Optional[int] = None,
) -> str:
    """Build factual context for the LLM (~2000 chars).

    Includes only measurable facts:
    1. Overall market statistics
    2. Market type stats
    3. Time-of-day stats
    4. Current regime stats

    Explicitly excluded (see design doc):
    - Confidence calibration data
    - Lessons from losses (AI self-analysis)
    - Signal reliability opinions
    - Streak analysis
    - Last N trades detail
    """
    conn = get_connection()
    try:
        sections = []

        # 1. Overall Market Statistics
        overall = conn.execute(
            "SELECT COUNT(*) as total, "
            "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(pnl), 0) as total_pnl, "
            "COALESCE(SUM(bet_usd), 0) as total_bet "
            "FROM trades WHERE resolved = 1"
        ).fetchone()

        total = overall["total"]
        if total > 0:
            wr = overall["wins"] / total * 100
            roi = overall["total_pnl"] / overall["total_bet"] * 100 if overall["total_bet"] > 0 else 0
            sections.append(
                f"[Overall Stats]\n"
                f"Total resolved trades: {total}\n"
                f"Win rate: {wr:.1f}%\n"
                f"Total P&L: ${overall['total_pnl']:.2f}\n"
                f"ROI: {roi:.1f}%"
            )
        else:
            sections.append("[Overall Stats]\nNo resolved trades yet.")

        # 2. Market Type Stats
        type_rows = conn.execute(
            "SELECT market_type, "
            "COUNT(*) as cnt, "
            "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(pnl), 0) as pnl "
            "FROM trades WHERE resolved = 1 "
            "GROUP BY market_type"
        ).fetchall()

        if type_rows:
            type_lines = ["[Market Type Stats]"]
            for r in type_rows:
                wr = r["wins"] / r["cnt"] * 100 if r["cnt"] > 0 else 0
                type_lines.append(
                    f"  {r['market_type']}: {r['cnt']} trades, "
                    f"WR {wr:.1f}%, P&L ${r['pnl']:.2f}"
                )
            sections.append("\n".join(type_lines))

        # 3. Time-of-Day Stats (by hour ET)
        hour_rows = conn.execute(
            "SELECT entry_hour_et as hour, "
            "COUNT(*) as cnt, "
            "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins "
            "FROM trades WHERE resolved = 1 AND entry_hour_et IS NOT NULL "
            "GROUP BY entry_hour_et ORDER BY entry_hour_et"
        ).fetchall()

        if hour_rows:
            hour_lines = ["[Time-of-Day Stats (ET)]"]
            for r in hour_rows:
                wr = r["wins"] / r["cnt"] * 100 if r["cnt"] > 0 else 0
                marker = " ← current" if hour_et is not None and r["hour"] == hour_et else ""
                hour_lines.append(
                    f"  {r['hour']:02d}:00: {r['cnt']} trades, WR {wr:.1f}%{marker}"
                )
            sections.append("\n".join(hour_lines))

        # 4. Current Regime Stats
        regime_row = conn.execute(
            "SELECT COUNT(*) as cnt, "
            "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(pnl), 0) as pnl "
            "FROM trades WHERE resolved = 1 AND regime = ?",
            (regime,),
        ).fetchone()

        if regime_row and regime_row["cnt"] > 0:
            wr = regime_row["wins"] / regime_row["cnt"] * 100
            sections.append(
                f"[Current Regime: {regime}]\n"
                f"  Trades: {regime_row['cnt']}, "
                f"WR: {wr:.1f}%, P&L: ${regime_row['pnl']:.2f}"
            )

        context = "\n\n".join(sections)

        # Truncate if too long
        if len(context) > MAX_CONTEXT_CHARS:
            context = context[:MAX_CONTEXT_CHARS - 3] + "..."

        return context

    except Exception as e:
        logger.error(f"RAG builder error: {e}", exc_info=True)
        return ""
    finally:
        conn.close()
