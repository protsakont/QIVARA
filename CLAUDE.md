# CLAUDE.md — Polymarket AI Trading Bot v2 (Claude Edition)

## Project Overview

Automated BTC prediction market trading bot for Polymarket. Uses a decorrelated quant + LLM consensus approach with evidence-gated parameter adjustment.

**Design philosophy:** Evidence before action, measure don't guess, fail safe (default = don't trade).

**AI Engine:** Claude API (Haiku 4.5 default / Sonnet 4.6 escalation / Opus 4.6 analytics batch).

## Architecture

```
main.py (loop every 5min Phase 1, 2min Phase 2+)
  → market_scanner.py    — Polymarket API → BTC markets
  → data_collector.py    — Binance Futures → MarketSnapshot (6 signals, 7 indicators, regime)
  → rule_gate.py         — Hard pre-filters (time, regime, exposure, circuit breaker)
  → signal_model.py      — Weighted quant score (rule-based, no AI)
  → claude_client.py     — Claude API client (caching, retry, circuit breaker, cost tracking)
  → llm_analyst.py       — Claude Haiku/Sonnet via API (curated context, no self-reference)
  → consensus.py         — Both must agree on direction + edge ≥ 3% (+ quant-only fallback)
  → risk_manager.py      — Kelly criterion sizing
  → executor.py          — Polymarket CLOB execution
  → resolver.py          — Outcome matching + signal performance recording
  → phantom_tracker.py   — Track skipped trades + resolve would-have-been P&L
  → analytics.py         — Rule-based signal scoring + Opus batch reports
  → adjuster.py          — Gated parameter adjustment (every 200 trades, p<0.05)
  → notifier.py          — Telegram alerts + Claude cost reports
```

## Key Files

- `config.py` — Environment variables, constants, params/state I/O
- `claude_client.py` — Central Claude API client with resilience (NEW)
- `params.json` — Tunable parameters (signal weights, gate thresholds, sizing, Claude routing)
- `runtime_state.json` — Runtime counters, next adjustment trigger
- `db_init.py` — SQLite schema (trades, phantom_trades, signal_performance, adjustments, daily_stats, api_costs, claude_quality)
- `.env` — API keys (not committed)

## Tech Stack

- Python 3.11+, asyncio, aiohttp
- SQLite (WAL mode) for persistence
- Anthropic Claude API (Haiku 4.5 / Sonnet 4.6 / Opus 4.6)
- Binance Futures API for market data
- Polymarket CLOB API + py-clob-client for execution
- scipy/statsmodels for statistical tests

## Model Routing Strategy

| Task | Model | Notes |
|------|-------|-------|
| Main analysis (default) | Haiku 4.5 | Fast, $1/$5 per 1M tok, no thinking |
| High-value opportunities | Sonnet 4.6 | Extended thinking, escalated when quant_score > 0.30 |
| Deep analytics (every 200 trades) | Opus 4.6 | Batch API (50% off) |
| API down fallback | Quant-only | No LLM, half bet size, tighter thresholds |

## Commands

```bash
# Run the bot
python main.py

# Print dashboard
python main.py dashboard

# Initialize/migrate database
python db_init.py

# Install dependencies
pip install -r requirements.txt
```

## Development Rules

1. **No AI self-analysis** — Signal evaluation is rule-based (direction matching), never AI opinion
2. **No circular reasoning** — AI never sees its own past performance calibration, lessons, or streak data
3. **Statistical significance required** — No parameter adjustment without n>=200, p<0.05, temporal validation
4. **Phantom tracking** — Every skipped trade must be recorded and resolved for counterfactual analysis
5. **Fail safe** — Default is don't trade; must pass ALL gates (rule gate -> quant score -> LLM -> consensus)
6. **Conservative sizing** — Kelly fraction 0.05, max $2.50/trade, $30 total exposure
7. **Cost control** — Daily cost limit ($5 default), prompt caching, model routing by value
8. **Graceful degradation** — Claude API down -> quant-only mode with tighter thresholds

## Database

SQLite at `trading_bot.db`. Key tables:
- `trades` — Executed trades with full signal/indicator snapshots + Claude metadata
- `phantom_trades` — Skipped trades with gate that blocked them
- `signal_performance` — Per-signal correctness records (rule-based)
- `adjustments` — Audit trail for all parameter changes
- `daily_stats` — Daily aggregates including phantom stats
- `api_costs` — Claude API cost tracking per hour/model (NEW)
- `claude_quality` — Claude response quality tracking per trade (NEW)

## Testing

No test suite yet. When adding tests:
- Use pytest with asyncio support (`pytest-asyncio`)
- Mock external APIs (Binance, Polymarket, Claude)
- Test signal computations with known inputs
- Test gate logic with edge cases
- Test consensus agreement/disagreement/fallback paths
- Test Claude client circuit breaker and retry logic
