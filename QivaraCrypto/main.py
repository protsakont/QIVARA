"""Main Loop Orchestrator — Trading Bot v2 (Claude Edition).

Runs every 5 minutes (Phase 1):
1. Scan markets
2. Collect data
3. Run decision engine (gate -> signal -> Claude LLM -> consensus)
4. Execute or phantom-track
5. Resolve trades
6. Run analytics/adjustment when triggered
"""

import asyncio
import json
import logging
import signal
import sys
import time
from datetime import datetime, timezone

import aiohttp

from config import (
    LOOP_INTERVAL_SECONDS,
    HEALTH_CHECK_INTERVAL,
    ANTHROPIC_API_KEY,
    CLAUDE_DEFAULT_MODEL,
    CLAUDE_DAILY_COST_LIMIT,
    CLAUDE_THINKING_BUDGET,
    CLAUDE_ENABLE_CACHING,
    load_params,
    save_runtime_state,
    load_runtime_state,
)
from claude_client import ClaudeClient, ClaudeConfig
from db_init import init_db, get_connection
from market_scanner import MarketScanner
from data_collector import DataCollector
from rule_gate import check_all_gates, get_portfolio_state
from signal_model import compute_signal_score
from llm_analyst import LLMAnalyst
from rag_builder import build_rag_context
from consensus import check_consensus
from risk_manager import calculate_bet_size
from executor import Executor, OrderResult
from resolver import TradeResolver
from phantom_tracker import PhantomTracker
from adjuster import should_run_adjustment, run_adjustment_cycle, check_reverts
from notifier import Notifier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("trading_bot.log", mode="a"),
    ],
)
logger = logging.getLogger("main")

# Graceful shutdown
_shutdown = False


def _handle_signal(signum, frame):
    global _shutdown
    logger.info(f"Received signal {signum}, shutting down gracefully...")
    _shutdown = True


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def _create_claude_client() -> ClaudeClient:
    """Create and configure the Claude API client."""
    if not ANTHROPIC_API_KEY:
        logger.error("ANTHROPIC_API_KEY not set — Claude API will not work")

    config = ClaudeConfig(
        api_key=ANTHROPIC_API_KEY,
        default_model=CLAUDE_DEFAULT_MODEL,
        thinking_budget=CLAUDE_THINKING_BUDGET,
        enable_caching=CLAUDE_ENABLE_CACHING,
        daily_cost_limit=CLAUDE_DAILY_COST_LIMIT,
    )
    return ClaudeClient(config)


async def process_market(
    market,
    snapshot,
    params,
    portfolio,
    session,
    llm_analyst,
    executor,
    phantom_tracker,
    notifier,
):
    """Process a single market through the decision pipeline."""

    # Step 3A: Rule Gate
    gate_result = check_all_gates(
        snapshot=snapshot,
        market_id=market.condition_id,
        market_type=market.market_type,
        portfolio=portfolio,
        params=params,
    )

    if not gate_result.passed:
        logger.info(f"Gate blocked: {gate_result.gate_name} -- {market.question[:50]}")
        # Record phantom for gate blocks (we know the direction from signals at least)
        signal_score = compute_signal_score(snapshot, params)
        direction = "YES" if signal_score.direction == "UP" else "NO"
        phantom_tracker.record_phantom(
            market_id=market.condition_id,
            question=market.question,
            direction=direction,
            ai_prob=0.5,  # unknown since LLM wasn't called
            edge=0.0,
            bet_usd=0.0,
            quant_score=signal_score.score,
            skip_reason=gate_result.reason,
            gate_name=gate_result.gate_name,
            snapshot=snapshot,
            market_type=market.market_type,
            market_price=market.yes_price,
        )
        return

    # Step 3B: Signal Model
    signal_score = compute_signal_score(snapshot, params)

    # Step 3D: RAG Context (facts only)
    from zoneinfo import ZoneInfo
    hour_et = datetime.now(ZoneInfo("America/New_York")).hour
    rag_context = build_rag_context(
        market_type=market.market_type,
        regime=snapshot.regime,
        hour_et=hour_et,
    )

    # Step 3C: LLM Analyst (Claude API)
    llm_result = await llm_analyst.analyze(
        snapshot=snapshot,
        market_question=market.question,
        market_price=market.yes_price,
        time_remaining_min=market.time_remaining_minutes,
        quant_score=signal_score,
        rag_context=rag_context,
    )

    if llm_result is None:
        logger.warning(f"LLM analysis failed for {market.question[:50]}")
        return

    # Step 3E: Consensus Gate (handles fallback mode internally)
    decision = check_consensus(
        signal_score=signal_score,
        llm_analysis=llm_result,
        market_price=market.yes_price,
        params=params,
    )

    if not decision.should_trade:
        logger.info(f"Consensus skip: {decision.skip_reason} -- {market.question[:50]}")
        # Calculate would-be bet for phantom tracking
        would_bet = calculate_bet_size(
            edge=max(decision.edge, 0.01),
            ai_probability=decision.ai_probability,
            market_price=market.yes_price,
            direction=decision.direction or "YES",
            snapshot=snapshot,
            market_type=market.market_type,
            params=params,
        )
        phantom_tracker.record_phantom(
            market_id=market.condition_id,
            question=market.question,
            direction=decision.direction or ("YES" if signal_score.direction == "UP" else "NO"),
            ai_prob=decision.ai_probability,
            edge=decision.edge,
            bet_usd=would_bet.bet_usd,
            quant_score=decision.quant_score,
            skip_reason=decision.skip_reason,
            gate_name=decision.gate_name,
            snapshot=snapshot,
            market_type=market.market_type,
            market_price=market.yes_price,
        )
        await notifier.notify_skip(decision.skip_reason, market.question)
        return

    # Step 4A: Risk Manager — Position Sizing
    bet_size = calculate_bet_size(
        edge=decision.edge,
        ai_probability=decision.ai_probability,
        market_price=market.yes_price,
        direction=decision.direction,
        snapshot=snapshot,
        market_type=market.market_type,
        params=params,
    )

    # Apply fallback bet modifier
    if decision.bet_modifier < 1.0:
        bet_size = bet_size._replace(
            bet_usd=bet_size.bet_usd * decision.bet_modifier
        ) if hasattr(bet_size, '_replace') else bet_size
        # If bet_size is a dataclass, modify directly
        if hasattr(bet_size, 'bet_usd') and not hasattr(bet_size, '_replace'):
            bet_size.bet_usd *= decision.bet_modifier

    if bet_size.bet_usd <= 0:
        logger.info(f"Bet size zero: {bet_size.reason} -- {market.question[:50]}")
        return

    # Step 4B: Execute Trade
    # Find the right token
    token_id = ""
    for token in market.tokens:
        if token.get("outcome", "").upper() == decision.direction:
            token_id = token["token_id"]
            break

    if not token_id:
        logger.warning(f"No token found for {decision.direction} on {market.question[:50]}")
        return

    order_result = await executor.execute_order(
        token_id=token_id,
        amount_usd=bet_size.bet_usd,
        side=decision.direction,
        expected_price=market.yes_price if decision.direction == "YES" else market.no_price,
    )

    if not order_result.success:
        logger.error(f"Order failed: {order_result.error} -- {market.question[:50]}")
        return

    # Save trade to DB (with Claude metadata)
    trade_id = executor.save_trade(
        order_result=order_result,
        market_id=market.condition_id,
        question=market.question,
        side=decision.direction,
        bet_usd=bet_size.bet_usd,
        end_date=market.end_date,
        ai_probability=decision.ai_probability,
        ai_reasoning=llm_result.reasoning,
        quant_score=decision.quant_score,
        signals_json=json.dumps(snapshot.signals_dict()),
        indicators_json=json.dumps(snapshot.indicators_dict()),
        signal_weights_used=json.dumps(params["signal_weights"]),
        market_price=market.yes_price,
        regime=snapshot.regime,
        regime_strength=snapshot.regime_strength,
        btc_price=snapshot.btc_price,
        market_type=market.market_type,
        edge_pct=decision.edge,
        kelly_raw=bet_size.kelly_raw,
        kelly_bet=bet_size.kelly_adjusted,
        signal_direction=signal_score.direction,
        llm_direction=llm_result.direction,
    )

    if trade_id:
        # Save Claude-specific metadata
        _save_claude_metadata(trade_id, llm_result, decision)

        await notifier.notify_trade({
            "question": market.question,
            "side": decision.direction,
            "bet_usd": bet_size.bet_usd,
            "edge": decision.edge,
            "quant_score": decision.quant_score,
            "regime": snapshot.regime,
            "source": decision.source,
            "claude_model": llm_result.model,
            "claude_cost": llm_result.cost_usd,
        })
        logger.info(
            f"TRADE EXECUTED: {decision.direction} ${bet_size.bet_usd:.2f} "
            f"on {market.question[:50]} (trade_id={trade_id}, source={decision.source})"
        )


def _save_claude_metadata(trade_id: int, llm_result, decision):
    """Save Claude-specific tracking data to DB."""
    try:
        conn = get_connection()
        # Update trades table with Claude columns (if they exist)
        conn.execute(
            "UPDATE trades SET claude_model=?, claude_cost_usd=?, claude_latency_ms=?, "
            "claude_cached=?, decision_source=? WHERE id=?",
            (
                llm_result.model or llm_result.source,
                llm_result.cost_usd,
                llm_result.latency_ms,
                1 if llm_result.cached else 0,
                decision.source,
                trade_id,
            ),
        )

        # Save to claude_quality table
        conn.execute(
            "INSERT INTO claude_quality (trade_id, model, thinking_tokens, "
            "json_parse_success, probability_in_range, reasoning_length, was_escalated) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                trade_id,
                llm_result.model or llm_result.source,
                len(llm_result.thinking) if llm_result.thinking else 0,
                1,  # if we got here, parse succeeded
                1 if 0.0 <= llm_result.probability_up <= 1.0 else 0,
                len(llm_result.reasoning),
                1 if "sonnet" in (llm_result.model or "") else 0,
            ),
        )

        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"Failed to save Claude metadata: {e}")


async def run_cycle(
    session: aiohttp.ClientSession,
    cycle_count: int,
    claude_client: ClaudeClient,
):
    """Run one complete trading cycle."""
    logger.info(f"=== Cycle {cycle_count} starting ===")
    start_time = time.time()

    params = load_params()
    scanner = MarketScanner(session)
    collector = DataCollector(session)
    llm_analyst = LLMAnalyst(claude_client)
    executor_inst = Executor()
    trade_resolver = TradeResolver(session)
    phantom_tracker = PhantomTracker(session)
    notifier = Notifier(session, claude_client=claude_client)

    # Step 5: Resolve existing trades first
    resolved = await trade_resolver.resolve_trades()
    if resolved:
        for t in resolved:
            await notifier.notify_resolve(t)
        logger.info(f"Resolved {len(resolved)} trades")

    # Resolve phantoms
    phantom_resolved = await phantom_tracker.resolve_phantoms()
    if phantom_resolved:
        logger.info(f"Resolved {len(phantom_resolved)} phantom trades")

    # Step 6: Check if analytics/adjustment should run
    if should_run_adjustment():
        logger.info("Running adjustment cycle...")
        adj_results = run_adjustment_cycle()
        params = load_params()  # Reload after adjustment

        # Check for reverts
        reverts = check_reverts(params)
        for r in reverts:
            await notifier.notify_revert(r)

        # Analytics notification
        from analytics import analyze_signal_accuracy
        signal_acc = analyze_signal_accuracy()
        await notifier.notify_analytics_report(signal_acc, adj_results)

    # Phantom report every 50 resolved phantoms
    state = load_runtime_state()
    phantom_summary = phantom_tracker.get_phantom_summary()
    if phantom_summary["resolved"] > 0 and phantom_summary["resolved"] % 50 == 0:
        gate_analysis = phantom_tracker.get_gate_analysis()
        await notifier.notify_phantom_report(phantom_summary, gate_analysis)

    # Update runtime state
    state["phantom_summary"] = phantom_summary
    save_runtime_state(state)

    # Step 1: Scan markets
    portfolio = get_portfolio_state()
    markets = await scanner.scan(active_market_ids=portfolio.active_market_ids)

    if not markets:
        logger.info("No eligible markets found")
        return

    # Step 2: Collect data
    snapshot = await collector.collect()
    if snapshot is None:
        logger.warning("Data collection failed, skipping cycle")
        return

    logger.info(
        f"BTC: ${snapshot.btc_price:,.2f} | Regime: {snapshot.regime} "
        f"({snapshot.regime_strength:.2f}) | Markets: {len(markets)} | "
        f"Claude: {'available' if claude_client.is_available else 'FALLBACK'}"
    )

    # Step 3-4: Process each market
    for market in markets:
        if _shutdown:
            break
        try:
            await process_market(
                market=market,
                snapshot=snapshot,
                params=params,
                portfolio=portfolio,
                session=session,
                llm_analyst=llm_analyst,
                executor=executor_inst,
                phantom_tracker=phantom_tracker,
                notifier=notifier,
            )
        except Exception as e:
            logger.error(f"Error processing market {market.question[:50]}: {e}", exc_info=True)

    # Cleanup stale orders
    executor_inst.cleanup_stale_orders()

    # Log Claude stats
    stats = claude_client.get_stats()
    logger.info(
        f"Claude stats: {stats['daily_requests']} req today, "
        f"${stats['daily_cost_usd']:.3f} cost, "
        f"cache hit: {stats['cache_hit_rate']:.0%}"
    )

    elapsed = time.time() - start_time
    logger.info(f"=== Cycle {cycle_count} complete in {elapsed:.1f}s ===")


async def health_check(
    session: aiohttp.ClientSession,
    claude_client: ClaudeClient,
):
    """Periodic health check with notification."""
    notifier = Notifier(session, claude_client=claude_client)
    conn = get_connection()
    try:
        active = conn.execute("SELECT COUNT(*) as cnt FROM trades WHERE resolved = 0").fetchone()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        daily = conn.execute(
            "SELECT COALESCE(SUM(CASE WHEN resolved = 1 THEN 1 ELSE 0 END), 0) as trades, "
            "COALESCE(SUM(pnl), 0) as pnl "
            "FROM trades WHERE DATE(created_at) = ?",
            (today,),
        ).fetchone()

        claude_stats = claude_client.get_stats()

        await notifier.notify_health({
            "active_bets": active["cnt"],
            "today_trades": daily["trades"],
            "today_pnl": daily["pnl"],
            "balance": 100.0,  # TODO: fetch from Polymarket
            "claude_daily_cost": claude_stats["daily_cost_usd"],
            "claude_daily_requests": claude_stats["daily_requests"],
            "claude_circuit_open": claude_stats["circuit_open"],
        })
    except Exception as e:
        logger.error(f"Health check error: {e}")
    finally:
        conn.close()


async def main():
    """Main entry point."""
    logger.info("Trading Bot v2 (Claude Edition) starting...")

    # Initialize database
    init_db()

    # Initialize Claude client
    claude_client = _create_claude_client()
    logger.info(f"Claude client initialized: model={CLAUDE_DEFAULT_MODEL}, "
                f"cost_limit=${CLAUDE_DAILY_COST_LIMIT}/day")

    cycle_count = 0
    last_health_check = 0
    last_cost_report = 0
    last_daily_reset_date = ""

    async with aiohttp.ClientSession() as session:
        while not _shutdown:
            cycle_count += 1
            now = time.time()

            # Daily cost reset at midnight UTC
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if today != last_daily_reset_date:
                claude_client.reset_daily_cost()
                last_daily_reset_date = today
                logger.info(f"New day: {today} — daily cost counters reset")

            try:
                await run_cycle(session, cycle_count, claude_client)
            except Exception as e:
                logger.error(f"Cycle error: {e}", exc_info=True)

            # Health check
            if now - last_health_check > HEALTH_CHECK_INTERVAL:
                await health_check(session, claude_client)
                last_health_check = now

            # Claude cost report every 6 hours
            if now - last_cost_report > 21600:
                notifier = Notifier(session, claude_client=claude_client)
                await notifier.notify_claude_cost_report()
                last_cost_report = now

            # Wait for next cycle
            if not _shutdown:
                logger.info(f"Sleeping {LOOP_INTERVAL_SECONDS}s until next cycle...")
                for _ in range(LOOP_INTERVAL_SECONDS):
                    if _shutdown:
                        break
                    await asyncio.sleep(1)

    # Final cost summary
    stats = claude_client.get_stats()
    logger.info(f"Session total: {stats['total_requests']} requests, ${stats['total_cost_usd']:.4f}")
    logger.info("Trading Bot v2 shutdown complete.")


def print_dashboard():
    """Print current status dashboard to console."""
    conn = get_connection()
    try:
        # Real trades
        real = conn.execute(
            "SELECT COUNT(*) as total, "
            "SUM(CASE WHEN resolved = 1 THEN 1 ELSE 0 END) as resolved, "
            "SUM(CASE WHEN resolved = 0 THEN 1 ELSE 0 END) as active, "
            "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(pnl), 0) as pnl, "
            "COALESCE(SUM(bet_usd), 0) as total_bet "
            "FROM trades"
        ).fetchone()

        # Phantom trades
        phantom = conn.execute(
            "SELECT COUNT(*) as total, "
            "SUM(CASE WHEN resolved = 1 THEN 1 ELSE 0 END) as resolved, "
            "SUM(CASE WHEN phantom_won = 1 THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(phantom_pnl), 0) as pnl "
            "FROM phantom_trades"
        ).fetchone()

        resolved = real["resolved"] or 0
        wins = real["wins"] or 0
        wr = wins / resolved * 100 if resolved > 0 else 0
        roi = real["pnl"] / real["total_bet"] * 100 if real["total_bet"] > 0 else 0

        print("\n" + "=" * 55)
        print("TRADING BOT v2 DASHBOARD (Claude Edition)")
        print("=" * 55)
        print(f"\nREAL TRADES")
        print(f"  Total: {real['total']} | Resolved: {resolved} | Active: {real['active'] or 0}")
        print(f"  WR: {wr:.1f}% | P&L: ${real['pnl']:+.2f} | ROI: {roi:.1f}%")

        p_resolved = phantom["resolved"] or 0
        p_wins = phantom["wins"] or 0
        p_wr = p_wins / p_resolved * 100 if p_resolved > 0 else 0

        print(f"\nPHANTOM TRADES")
        print(f"  Total: {phantom['total']} | Resolved: {p_resolved}")
        print(f"  Would-be WR: {p_wr:.1f}% | Would-be P&L: ${phantom['pnl'] or 0:+.2f}")

        # Signal accuracy
        from analytics import analyze_signal_accuracy
        signals = analyze_signal_accuracy(min_sample=10)
        print(f"\nSIGNAL ACCURACY")
        for name, stats in signals.items():
            acc = stats.get("accuracy", 0)
            n = stats.get("n", 0)
            if n > 0:
                sig = "[sig]" if stats.get("significant") else "[ - ]"
                print(f"  {name:12s}: {acc:.0%} (n={n}) {sig}")
            else:
                print(f"  {name:12s}: no data")

        # Claude API costs
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            cost_row = conn.execute(
                "SELECT SUM(requests) as reqs, SUM(cost_usd) as cost "
                "FROM api_costs WHERE date = ?",
                (today,),
            ).fetchone()
            if cost_row and cost_row["reqs"]:
                print(f"\nCLAUDE API (today)")
                print(f"  Requests: {cost_row['reqs']} | Cost: ${cost_row['cost']:.3f}")
        except Exception:
            pass  # Table may not exist yet

        # Next adjustment
        state = load_runtime_state()
        remaining = state.get("next_adjustment_at_trade", 200) - resolved
        print(f"\nNEXT ADJUSTMENT: at trade #{state.get('next_adjustment_at_trade', 200)} ({max(0, remaining)} to go)")
        print("=" * 55 + "\n")

    finally:
        conn.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "dashboard":
        init_db()
        print_dashboard()
    else:
        asyncio.run(main())
