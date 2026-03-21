# User Guide — Polymarket AI Trading Bot v2

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Running the Bot](#running-the-bot)
5. [Dashboard](#dashboard)
6. [How It Works](#how-it-works)
7. [Trading Pipeline](#trading-pipeline)
8. [Signals & Indicators](#signals--indicators)
9. [Gates & Filters](#gates--filters)
10. [LLM Analysis](#llm-analysis)
11. [Consensus & Edge](#consensus--edge)
12. [Position Sizing](#position-sizing)
13. [Phantom Tracking](#phantom-tracking)
14. [Analytics & Auto-Adjustment](#analytics--auto-adjustment)
15. [Telegram Notifications](#telegram-notifications)
16. [Parameter Tuning](#parameter-tuning)
17. [Database](#database)
18. [Troubleshooting](#troubleshooting)

---

## Prerequisites

- **Python 3.11+**
- **Ollama** running locally with the `qwen3:32b` model pulled
- **Polymarket account** with API credentials (API key, secret, passphrase, private key, funder address)
- **Binance Futures** API key (read-only access sufficient)
- **Telegram bot** (optional, for notifications)

### Install Ollama & Pull Model

```bash
# Install Ollama (https://ollama.ai)
curl -fsSL https://ollama.ai/install.sh | sh

# Pull the model
ollama pull qwen3:32b

# Verify it's running
curl http://localhost:11434/api/tags
```

---

## Installation

```bash
git clone <repo-url> && cd QIVARA

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Initialize the database
python db_init.py

# Copy and fill in environment variables
cp .env.example .env
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `aiohttp` | Async HTTP client for all API calls |
| `numpy` | Numerical computations |
| `scipy` | Statistical tests (binomial test, Wilson CI) |
| `statsmodels` | Additional statistical analysis |
| `python-dotenv` | Load `.env` file |
| `py-clob-client` | Polymarket CLOB API client |

---

## Configuration

### Environment Variables (`.env`)

```bash
# Polymarket (required for trading)
POLYMARKET_API_KEY=your_api_key
POLYMARKET_SECRET=your_secret
POLYMARKET_PASSPHRASE=your_passphrase
POLYMARKET_FUNDER=your_funder_address
POLYMARKET_PRIVATE_KEY=your_private_key_hex
POLYMARKET_PROXY=                          # Optional HTTP proxy

# Binance (required for market data)
BINANCE_API_KEY=your_binance_key
BINANCE_SECRET=your_binance_secret

# Telegram (optional)
TELEGRAM_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id

# Ollama (defaults shown)
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:32b

# Loop timing (defaults shown)
LOOP_INTERVAL_SECONDS=120
HEALTH_CHECK_INTERVAL=600
```

### Parameters (`params.json`)

This is the primary configuration file for tuning bot behavior. It is created automatically with defaults on first run. Key sections:

**Signal Weights** — Control how much each signal contributes to the quant score:

| Signal | Default Weight | Description |
|--------|---------------|-------------|
| `momentum` | 0.40 | Multi-timeframe price momentum (5m + 1m) |
| `taker_buy` | 0.20 | Buyer vs seller volume ratio |
| `orderbook` | 0.15 | Bid/ask depth imbalance |
| `funding` | 0.10 | Futures funding rate (inverted) |
| `volume` | 0.10 | Volume spike magnitude × direction |
| `mean_revert` | 0.05 | RSI extreme reversion signal |

**Gate Thresholds** — Hard limits that block trades:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_edge_pct` | 0.03 | Minimum edge (AI prob - market price) to trade |
| `max_edge_pct` | 0.25 | Edges above this are suspicious, skip |
| `min_quant_score` | 0.15 | Minimum quant signal magnitude |
| `max_concurrent_bets` | 15 | Maximum open positions |
| `max_total_exposure_usd` | 30 | Maximum total dollars at risk |
| `max_same_direction` | 10 | Max bets in same direction (YES or NO) |
| `daily_loss_limit` | 15 | Daily loss circuit breaker (USD) |
| `blocked_hours_et` | [15, 16, 17] | Hours to skip (ET, 0-23) |
| `blocked_market_types` | [] | Market types to block |

**Sizing** — Position sizing controls:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `kelly_fraction` | 0.05 | Fraction of full Kelly (5% = very conservative) |
| `max_bet_usd` | 2.50 | Maximum bet per trade |
| `min_bet_usd` | 0.25 | Minimum bet per trade |
| `regime_modifiers.trending` | 1.0 | Size multiplier in trending markets |
| `regime_modifiers.ranging` | 0.7 | Size multiplier in ranging markets |
| `regime_modifiers.volatile` | 0.5 | Size multiplier in volatile markets |

**Analytics** — Auto-adjustment controls:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `adjustment_interval` | 200 | Run adjustment every N resolved trades |
| `min_sample_for_adjustment` | 200 | Minimum samples for statistical tests |
| `significance_threshold` | 0.05 | p-value cutoff for significance |
| `max_weight_change_per_cycle` | 0.05 | Maximum weight change per adjustment |
| `revert_watch_trades` | 100 | Monitor next N trades after adjustment |
| `revert_wr_drop_threshold` | 0.05 | Auto-revert if win rate drops by 5% |

---

## Running the Bot

```bash
# Start the trading bot (loops every 2 minutes)
python main.py

# View dashboard (prints stats and exits)
python main.py dashboard
```

The bot logs to both stdout and `trading_bot.log`.

### Startup Sequence

1. Load environment variables from `.env`
2. Initialize database (if not exists)
3. Load `params.json` and `runtime_state.json`
4. Start main loop (every 120 seconds by default)
5. Register graceful shutdown on SIGINT/SIGTERM

### Graceful Shutdown

Press `Ctrl+C` to stop. The bot finishes the current cycle before exiting.

---

## Dashboard

Run `python main.py dashboard` to see:

- Total trades, win rate, P&L
- Active positions and exposure
- Phantom trade summary
- Signal accuracy breakdown
- Recent trade history
- Next adjustment trigger

---

## How It Works

The bot follows a **decorrelated quant + LLM consensus** approach:

1. A **rule-based quant model** computes a directional score from 6 market signals
2. A **local LLM** (Qwen 35B) independently analyzes the same market data
3. Both must **agree on direction** and the edge must exceed 3%
4. Only then is a trade placed, sized by Kelly criterion

The key design principle is **evidence before action**: the default is always "don't trade."

---

## Trading Pipeline

Each cycle (every 2 minutes) runs this pipeline:

```
1. Resolve previous trades     — Check if open trades have settled
2. Check adjustment trigger    — Run analytics every 200 trades
3. Scan markets                — Find active BTC markets on Polymarket
4. For each market:
   a. Collect data             — Fetch Binance Futures data, compute signals
   b. Rule gate check          — Hard pre-filters (time, regime, exposure, etc.)
   c. Signal scoring           — Weighted quant score (rule-based)
   d. LLM analysis             — Qwen 35B probability estimate
   e. Consensus check          — Both agree on direction + sufficient edge
   f. Risk sizing              — Kelly criterion with regime modifiers
   g. Execute order            — Place on Polymarket CLOB
   h. Record phantom           — If skipped, track for counterfactual analysis
5. Send health check           — Every 10 minutes via Telegram
```

If any step fails or a gate blocks, the trade is skipped and recorded as a phantom.

---

## Signals & Indicators

### 6 Trading Signals (each in [-1.0, +1.0])

| Signal | Source | Bullish (+1) | Bearish (-1) |
|--------|--------|-------------|-------------|
| **Momentum** | Binance klines | Price rising on 5m+1m | Price falling |
| **Taker Buy** | Aggregate trades | Buyers dominating | Sellers dominating |
| **Orderbook** | Depth (L2) | Bid volume > ask | Ask volume > bid |
| **Funding** | Funding rate | Negative funding (shorts pay) | Positive funding (longs pay) |
| **Volume** | 24h ticker | Volume spike + up move | Volume spike + down move |
| **Mean Revert** | RSI calculation | RSI < 20 (oversold) | RSI > 80 (overbought) |

### 7 Technical Indicators

| Indicator | Description |
|-----------|-------------|
| RSI (5m, 1m) | Relative Strength Index on two timeframes |
| Bollinger Position | Where price sits within Bollinger Bands (0=lower, 1=upper) |
| Bollinger Width | Band width relative to SMA (volatility gauge) |
| EMA Crossover | EMA9 vs EMA21 spread as % of price |
| MACD Histogram | MACD signal line divergence |
| ATR | Average True Range (absolute volatility) |
| VWAP Deviation | % deviation from Volume-Weighted Average Price |

### Regime Detection

The bot classifies the current market into one of three regimes:

| Regime | Condition | Effect |
|--------|-----------|--------|
| **Trending** | EMA20 slope > 0.15% | Full bet size (1.0x) |
| **Volatile** | ATR% > 0.8 | Reduced size (0.5x), may be gate-blocked |
| **Ranging** | Neither of above | Reduced size (0.7x) |

---

## Gates & Filters

All gates must pass for a trade to proceed. Checked in order:

| Gate | What It Checks | Fail Condition |
|------|---------------|----------------|
| **Time Block** | Current hour (ET) | Hour in `blocked_hours_et` |
| **Regime Block** | Market regime | Volatile (strength > 0.7) or ranging with weak signals |
| **Exposure Limit** | Portfolio state | Too many bets, too much exposure, or directional imbalance |
| **Duplicate Check** | Active positions | Already have a bet on this market |
| **Circuit Breaker** | Daily P&L | Daily loss exceeds `daily_loss_limit` |
| **Market Type Gate** | Market category | Market type in `blocked_market_types` |
| **Edge Threshold** | Consensus edge | Edge < `min_edge_pct` or > `max_edge_pct` |
| **Weak Signal** | Quant magnitude | Quant score magnitude < `min_quant_score` |
| **Disagreement** | Consensus | Quant and LLM disagree on direction |

When a gate blocks a trade, the trade is recorded as a **phantom** for counterfactual analysis.

---

## LLM Analysis

The bot uses **Qwen 35B** running locally via Ollama. The LLM receives:

- Market question and time remaining
- Current BTC price and market YES price
- All 6 signals and 7 indicators
- Current regime information
- Quant score
- RAG context (factual stats only — win rates by market type, time, regime)

The LLM outputs:
- `probability_up` (0.0–1.0)
- `confidence` (0.0–1.0)
- `reasoning` (brief analysis)

**Important design rules:**
- The LLM **never** sees its own past performance calibration
- The LLM **never** sees "lessons learned" or streak data
- RAG context contains only factual aggregates (win rates, P&L by category)
- This prevents circular reasoning where the AI adjusts based on its own biases

---

## Consensus & Edge

Both the quant model and LLM must agree:

1. **Direction agreement**: Quant says UP and LLM says UP (or both DOWN)
2. **Edge calculation**: `edge = AI_probability - market_price` (for the agreed direction)
3. **Edge range**: Must be between 3% and 25%
4. **Signal strength**: Quant magnitude must be ≥ 0.15

If any condition fails, the trade is skipped.

---

## Position Sizing

Uses the **Kelly Criterion** with conservative fractioning:

```
kelly_raw = (b × p - q) / b
    where p = win probability, q = 1-p, b = payout odds

bet = kelly_raw × kelly_fraction × balance
bet × regime_modifier × market_type_modifier
bet = clamp(min_bet, bet, max_bet)
```

Default settings:
- Kelly fraction: **5%** of full Kelly (very conservative)
- Max per trade: **$2.50**
- Min per trade: **$0.25**
- Max total exposure: **$30.00**

---

## Phantom Tracking

Every trade skipped by a gate is recorded as a **phantom trade**. When the market resolves, the bot calculates what would have happened:

- **Would-have-been P&L**: Simulated profit/loss
- **Per-gate analysis**: Which gates are helping (blocking losers) vs costly (blocking winners)

This data drives automatic gate adjustments. For example, if the `time_block` gate is consistently blocking profitable trades at hour 15, the bot may remove that hour from the blocked list.

View phantom stats in the dashboard or via Telegram notifications (sent every 50 resolved phantoms).

---

## Analytics & Auto-Adjustment

Every **200 resolved trades**, the bot runs an analytics cycle:

### Signal Accuracy Analysis
- Per-signal correctness rate (did the signal's direction match the outcome?)
- Binomial test against 50% baseline (p < 0.05 required)
- Wilson 95% confidence intervals

### Automatic Adjustments (all require statistical evidence)

| Adjustment | Trigger | Guard |
|-----------|---------|-------|
| **Signal weights** | Accuracy significantly ≠ 50% | n ≥ 200, p < 0.05, temporal validation |
| **Time blocks** | Hour WR < 35% (n ≥ 30) | Auto-approved |
| **Market type blocks** | Type WR < 40% (n ≥ 100) | Auto-approved |
| **Edge threshold** | Near-edge trades WR < 40% (n ≥ 50) | Auto-approved |

### Safety: Auto-Revert
After any adjustment, the bot monitors the next 100 trades. If win rate drops by more than 5%, the adjustment is automatically reverted and a notification is sent.

All adjustments are logged in the `adjustments` database table as a full audit trail.

---

## Telegram Notifications

Set `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` to receive alerts:

| Alert | When |
|-------|------|
| Trade executed | New position opened |
| Trade resolved | WIN/LOSS with P&L |
| Trade skipped | Gate blocked a trade (optional, can be noisy) |
| Circuit breaker | Daily loss limit hit |
| Phantom report | Every 50 resolved phantoms |
| Analytics report | After each adjustment cycle |
| Adjustment reverted | Auto-revert triggered |
| Health check | Every 10 minutes |

### Setting Up Telegram

1. Message `@BotFather` on Telegram → `/newbot` → get your token
2. Message your bot, then visit `https://api.telegram.org/bot<TOKEN>/getUpdates` to find your chat ID
3. Add both to `.env`

---

## Parameter Tuning

### Manual Tuning

Edit `params.json` directly. The bot reloads it each cycle. Key parameters to consider:

- **Increase `min_edge_pct`** (e.g., 0.05) to trade less but with higher conviction
- **Decrease `kelly_fraction`** (e.g., 0.03) to reduce bet sizes further
- **Add hours to `blocked_hours_et`** to avoid specific times
- **Adjust `regime_modifiers`** to be more/less aggressive per regime

### Automatic Tuning

The bot auto-adjusts parameters every 200 trades if statistical evidence supports it. Changes are:
- Limited to ±0.05 per weight per cycle
- Limited to ±20% per parameter per cycle
- Validated on held-out data (70/30 temporal split)
- Auto-reverted if they degrade performance

Check the `adjustments` table in the database for a full audit trail.

---

## Database

SQLite database at `./trading_bot.db` (WAL mode for concurrent reads).

### Tables

| Table | Purpose |
|-------|---------|
| `trades` | All executed trades with full signal snapshots |
| `phantom_trades` | Skipped trades for counterfactual analysis |
| `signal_performance` | Per-signal correctness records |
| `adjustments` | Audit trail for parameter changes |
| `daily_stats` | Aggregated daily metrics |

### Querying

```bash
sqlite3 trading_bot.db

-- Recent trades
SELECT created_at, question, side, bet_usd, outcome, pnl
FROM trades ORDER BY created_at DESC LIMIT 10;

-- Win rate
SELECT COUNT(*) as total,
       SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END) as wins,
       ROUND(SUM(CASE WHEN outcome='WIN' THEN 1.0 ELSE 0.0 END) / COUNT(*), 3) as wr,
       ROUND(SUM(pnl), 2) as total_pnl
FROM trades WHERE resolved=1;

-- Signal accuracy
SELECT signal_name,
       COUNT(*) as n,
       ROUND(AVG(correct), 3) as accuracy
FROM signal_performance
GROUP BY signal_name ORDER BY accuracy DESC;

-- Phantom gate analysis
SELECT gate_name,
       COUNT(*) as n,
       ROUND(AVG(phantom_won), 3) as would_have_wr,
       ROUND(SUM(phantom_pnl), 2) as would_have_pnl
FROM phantom_trades WHERE resolved=1
GROUP BY gate_name;
```

---

## Troubleshooting

### Bot won't start
- Check that `.env` exists and has valid credentials
- Verify Ollama is running: `curl http://localhost:11434/api/tags`
- Check the model is available: `ollama list` should show `qwen3:32b`
- Run `python db_init.py` to initialize the database

### No trades being placed
- Check the dashboard (`python main.py dashboard`) to see which gates are blocking
- Review `trading_bot.log` for gate failure reasons
- Verify Polymarket has active BTC markets (check polymarket.com)
- Ensure you have sufficient USDC balance on Polymarket

### LLM timeouts
- Qwen 35B requires significant GPU memory (~20GB+ VRAM)
- Check Ollama logs: `journalctl -u ollama -f`
- Consider a smaller model if hardware is limited (update `OLLAMA_MODEL` in `.env`)

### Database locked errors
- The bot uses WAL mode which allows concurrent reads
- If locked, check for zombie processes: `ps aux | grep main.py`
- As a last resort, restart the bot (it handles graceful shutdown)

### Telegram not working
- Verify token: `curl https://api.telegram.org/bot<TOKEN>/getMe`
- Verify chat ID: Send a message to your bot, then check `/getUpdates`
- Notifications are optional; the bot works without them

### Circuit breaker triggered
- The bot stops trading when daily losses exceed `daily_loss_limit` ($15 default)
- Resets at midnight ET
- Increase `daily_loss_limit` in `params.json` if needed (not recommended)

### Adjustments being reverted
- Check the `adjustments` table for `reverted=1` entries
- Review `revert_reason` to understand why
- This is expected behavior — the bot protects itself from harmful changes
