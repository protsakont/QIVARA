"""Rule Gate — Hard pre-filters that must all pass before trading."""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from config import load_params
from data_collector import MarketSnapshot
from db_init import get_connection

logger = logging.getLogger(__name__)


@dataclass
class PortfolioState:
    active_bets: int
    total_exposure_usd: float
    same_direction_yes: int
    same_direction_no: int
    daily_pnl: float
    active_market_ids: set


@dataclass
class GateResult:
    passed: bool
    reason: str
    gate_name: str = ""


def get_portfolio_state() -> PortfolioState:
    """Query DB for current portfolio state."""
    conn = get_connection()
    try:
        # Active bets
        row = conn.execute(
            "SELECT COUNT(*) as cnt, COALESCE(SUM(bet_usd), 0) as exposure "
            "FROM trades WHERE resolved = 0"
        ).fetchone()
        active_bets = row["cnt"]
        total_exposure = row["exposure"]

        # Direction counts
        yes_row = conn.execute(
            "SELECT COUNT(*) as cnt FROM trades WHERE resolved = 0 AND side = 'YES'"
        ).fetchone()
        no_row = conn.execute(
            "SELECT COUNT(*) as cnt FROM trades WHERE resolved = 0 AND side = 'NO'"
        ).fetchone()

        # Daily P&L
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        pnl_row = conn.execute(
            "SELECT COALESCE(SUM(pnl), 0) as daily_pnl FROM trades "
            "WHERE resolved = 1 AND DATE(resolved_at) = ?",
            (today,),
        ).fetchone()

        # Active market IDs
        active_ids = {
            r["market_id"]
            for r in conn.execute(
                "SELECT DISTINCT market_id FROM trades WHERE resolved = 0"
            ).fetchall()
        }

        return PortfolioState(
            active_bets=active_bets,
            total_exposure_usd=total_exposure,
            same_direction_yes=yes_row["cnt"],
            same_direction_no=no_row["cnt"],
            daily_pnl=pnl_row["daily_pnl"],
            active_market_ids=active_ids,
        )
    finally:
        conn.close()


def _get_hour_et() -> int:
    """Get current hour in US Eastern Time."""
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York")).hour


def _check_time_block(params: dict) -> GateResult:
    """Block trading during historically bad hours."""
    hour_et = _get_hour_et()
    blocked = params["gates"].get("blocked_hours_et", [])
    if hour_et in blocked:
        return GateResult(False, f"Hour {hour_et} ET is blocked", "time_block")
    return GateResult(True, "")


def _check_regime_block(snapshot: MarketSnapshot) -> GateResult:
    """Block trading in unfavorable regimes."""
    if snapshot.regime == "volatile" and snapshot.regime_strength > 0.7:
        return GateResult(
            False,
            f"Volatile regime (strength={snapshot.regime_strength:.2f})",
            "regime_block",
        )
    if snapshot.regime == "ranging":
        max_signal = max(
            abs(snapshot.momentum),
            abs(snapshot.taker_buy),
            abs(snapshot.orderbook),
            abs(snapshot.funding),
            abs(snapshot.volume),
            abs(snapshot.mean_revert),
        )
        if max_signal < 0.3:
            return GateResult(
                False,
                f"Ranging regime with weak signals (max={max_signal:.2f})",
                "regime_block",
            )
    return GateResult(True, "")


def _check_exposure(portfolio: PortfolioState, params: dict) -> GateResult:
    """Check exposure limits."""
    gates = params["gates"]

    if portfolio.active_bets >= gates["max_concurrent_bets"]:
        return GateResult(
            False,
            f"Max concurrent bets reached ({portfolio.active_bets})",
            "exposure_limit",
        )

    if portfolio.total_exposure_usd >= gates["max_total_exposure_usd"]:
        return GateResult(
            False,
            f"Max exposure reached (${portfolio.total_exposure_usd:.2f})",
            "exposure_limit",
        )

    if portfolio.same_direction_yes >= gates["max_same_direction"]:
        return GateResult(
            False,
            f"Max same-direction YES reached ({portfolio.same_direction_yes})",
            "exposure_limit",
        )

    if portfolio.same_direction_no >= gates["max_same_direction"]:
        return GateResult(
            False,
            f"Max same-direction NO reached ({portfolio.same_direction_no})",
            "exposure_limit",
        )

    return GateResult(True, "")


def _check_duplicate(market_id: str, portfolio: PortfolioState) -> GateResult:
    """No duplicate bets on same market."""
    if market_id in portfolio.active_market_ids:
        return GateResult(False, "Already have active bet on this market", "duplicate_check")
    return GateResult(True, "")


def _check_daily_circuit_breaker(portfolio: PortfolioState, params: dict) -> GateResult:
    """Stop trading if daily loss exceeds limit."""
    limit = params["gates"]["daily_loss_limit"]
    if portfolio.daily_pnl <= -limit:
        return GateResult(
            False,
            f"Daily circuit breaker: P&L ${portfolio.daily_pnl:.2f} <= -${limit}",
            "daily_circuit_breaker",
        )
    return GateResult(True, "")


def _check_market_type_block(market_type: str, params: dict) -> GateResult:
    """Check if market type is blocked by adjuster."""
    blocked = params["gates"].get("blocked_market_types", [])
    if market_type in blocked:
        return GateResult(False, f"Market type '{market_type}' is blocked", "market_type_gate")
    return GateResult(True, "")


def check_all_gates(
    snapshot: MarketSnapshot,
    market_id: str,
    market_type: str,
    portfolio: Optional[PortfolioState] = None,
    params: Optional[dict] = None,
) -> GateResult:
    """Run all gates. All must pass for trading to proceed.

    Returns:
        GateResult with passed=True if all gates pass,
        or the first failing gate result.
    """
    if params is None:
        params = load_params()
    if portfolio is None:
        portfolio = get_portfolio_state()

    checks = [
        _check_time_block(params),
        _check_regime_block(snapshot),
        _check_exposure(portfolio, params),
        _check_duplicate(market_id, portfolio),
        _check_daily_circuit_breaker(portfolio, params),
        _check_market_type_block(market_type, params),
    ]

    for result in checks:
        if not result.passed:
            logger.info(f"Gate BLOCKED: {result.gate_name} — {result.reason}")
            return result

    return GateResult(True, "All gates passed")
