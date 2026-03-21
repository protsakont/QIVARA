# CLAUDE.md — Polymarket AI Trading Bot v2

## Project Overview

Automated BTC prediction market trading bot for Polymarket. Uses a decorrelated quant + LLM consensus approach with evidence-gated parameter adjustment.

**Design philosophy:** Evidence before action, measure don't guess, fail safe (default = don't trade).

## Architecture

```
main.py (loop every 2min)
  → market_scanner.py    — Polymarket API → BTC markets
  → data_collector.py    — Binance Futures → MarketSnapshot (6 signals, 7 indicators, regime)
  → rule_gate.py         — Hard pre-filters (time, regime, exposure, circuit breaker)
  → signal_model.py      — Weighted quant score (rule-based, no AI)
  → llm_analyst.py       — Qwen 35B via Ollama (curated context, no self-reference)
  → consensus.py         — Both must agree on direction + edge ≥ 3%
  → risk_manager.py      — Kelly criterion sizing
  → executor.py          — Polymarket CLOB execution
  → resolver.py          — Outcome matching + signal performance recording
  → phantom_tracker.py   — Track skipped trades + resolve would-have-been P&L
  → analytics.py         — Rule-based signal scoring + statistical tests
  → adjuster.py          — Gated parameter adjustment (every 200 trades, p<0.05)
  → notifier.py          — Telegram alerts
```

## Key Files

- `config.py` — Environment variables, constants, params/state I/O
- `params.json` — Tunable parameters (signal weights, gate thresholds, sizing)
- `runtime_state.json` — Runtime counters, next adjustment trigger
- `db_init.py` — SQLite schema (trades, phantom_trades, signal_performance, adjustments, daily_stats)
- `.env` — API keys (not committed)

## Tech Stack

- Python 3.11+, asyncio, aiohttp
- SQLite (WAL mode) for persistence
- Ollama (local) for Qwen 35B LLM
- Binance Futures API for market data
- Polymarket CLOB API + py-clob-client for execution
- scipy/statsmodels for statistical tests

## Commands

```bash
# Run the bot
python main.py

# Print dashboard
python main.py dashboard

# Initialize database only
python db_init.py

# Install dependencies
pip install -r requirements.txt
```

## Development Rules

1. **No AI self-analysis** — Signal evaluation is rule-based (direction matching), never AI opinion
2. **No circular reasoning** — AI never sees its own past performance calibration, lessons, or streak data
3. **Statistical significance required** — No parameter adjustment without n≥200, p<0.05, temporal validation
4. **Phantom tracking** — Every skipped trade must be recorded and resolved for counterfactual analysis
5. **Fail safe** — Default is don't trade; must pass ALL gates (rule gate → quant score → LLM → consensus)
6. **Conservative sizing** — Kelly fraction 0.05, max $2.50/trade, $30 total exposure

## Database

SQLite at `trading_bot.db`. Key tables:
- `trades` — Executed trades with full signal/indicator snapshots
- `phantom_trades` — Skipped trades with gate that blocked them
- `signal_performance` — Per-signal correctness records (rule-based)
- `adjustments` — Audit trail for all parameter changes
- `daily_stats` — Daily aggregates including phantom stats

## Testing

No test suite yet. When adding tests:
- Use pytest with asyncio support (`pytest-asyncio`)
- Mock external APIs (Binance, Polymarket, Ollama)
- Test signal computations with known inputs
- Test gate logic with edge cases
- Test consensus agreement/disagreement paths
