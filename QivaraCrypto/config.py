"""Configuration loader and constants for Trading Bot v2 — Claude Edition."""

import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# === Paths ===
BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "trading_bot.db"
PARAMS_PATH = BASE_DIR / "params.json"
RUNTIME_STATE_PATH = BASE_DIR / "runtime_state.json"

# === API Keys ===
POLYMARKET_API_KEY = os.getenv("POLYMARKET_API_KEY", "")
POLYMARKET_SECRET = os.getenv("POLYMARKET_SECRET", "")
POLYMARKET_PASSPHRASE = os.getenv("POLYMARKET_PASSPHRASE", "")
POLYMARKET_FUNDER = os.getenv("POLYMARKET_FUNDER", "")
POLYMARKET_PRIVATE_KEY = os.getenv("POLYMARKET_PRIVATE_KEY", "")
POLYMARKET_PROXY = os.getenv("POLYMARKET_PROXY", "")

BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_SECRET = os.getenv("BINANCE_SECRET", "")

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# === Claude API (replaces Ollama) ===
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_DEFAULT_MODEL = os.getenv("CLAUDE_DEFAULT_MODEL", "claude-haiku-4-5-20251001")
CLAUDE_ESCALATION_MODEL = os.getenv("CLAUDE_ESCALATION_MODEL", "claude-sonnet-4-6")
CLAUDE_ANALYTICS_MODEL = os.getenv("CLAUDE_ANALYTICS_MODEL", "claude-opus-4-6")
CLAUDE_DAILY_COST_LIMIT = float(os.getenv("CLAUDE_DAILY_COST_LIMIT", "5.00"))
CLAUDE_THINKING_BUDGET = int(os.getenv("CLAUDE_THINKING_BUDGET", "2048"))
CLAUDE_ENABLE_CACHING = os.getenv("CLAUDE_ENABLE_CACHING", "true").lower() == "true"

# === Loop Timing ===
LOOP_INTERVAL_SECONDS = int(os.getenv("LOOP_INTERVAL_SECONDS", "300"))  # 5min default (Phase 1)
HEALTH_CHECK_INTERVAL = int(os.getenv("HEALTH_CHECK_INTERVAL", "600"))

# === Signal Names ===
SIGNAL_NAMES = ["momentum", "taker_buy", "orderbook", "funding", "volume", "mean_revert"]
GATE_NAMES = ["time_block", "regime_block", "exposure_limit", "duplicate_check",
              "daily_circuit_breaker", "market_type_gate", "edge_threshold",
              "weak_quant_signal", "disagreement", "suspicious_edge"]


def load_params() -> dict:
    """Load parameters from params.json."""
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH) as f:
            return json.load(f)
    return _default_params()


def save_params(params: dict):
    """Save parameters to params.json."""
    with open(PARAMS_PATH, "w") as f:
        json.dump(params, f, indent=2)


def load_runtime_state() -> dict:
    """Load runtime state from runtime_state.json."""
    if RUNTIME_STATE_PATH.exists():
        with open(RUNTIME_STATE_PATH) as f:
            return json.load(f)
    return _default_runtime_state()


def save_runtime_state(state: dict):
    """Save runtime state to runtime_state.json."""
    with open(RUNTIME_STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def _default_params() -> dict:
    return {
        "version": 3,
        "updated_at": "",
        "updated_by": "initial",
        "signal_weights": {
            "momentum": 0.40,
            "taker_buy": 0.20,
            "orderbook": 0.15,
            "funding": 0.10,
            "volume": 0.10,
            "mean_revert": 0.05,
        },
        "gates": {
            "min_edge_pct": 0.03,
            "max_edge_pct": 0.25,
            "min_quant_score": 0.15,
            "max_concurrent_bets": 15,
            "max_total_exposure_usd": 30,
            "max_same_direction": 10,
            "daily_loss_limit": 15,
            "blocked_hours_et": [15, 16, 17],
            "blocked_market_types": [],
        },
        "sizing": {
            "kelly_fraction": 0.05,
            "max_bet_usd": 2.50,
            "min_bet_usd": 0.25,
            "regime_modifiers": {"trending": 1.0, "ranging": 0.7, "volatile": 0.5},
            "market_type_modifiers": {"up_down_15m": 0.8, "price_level": 1.0},
        },
        "analytics": {
            "adjustment_interval": 200,
            "min_sample_for_adjustment": 200,
            "significance_threshold": 0.05,
            "max_weight_change_per_cycle": 0.05,
            "max_param_change_pct": 0.20,
            "revert_watch_trades": 100,
            "revert_wr_drop_threshold": 0.05,
        },
        "claude": {
            "model_routing": {
                "default": "haiku",
                "escalation_threshold": {
                    "quant_score_min": 0.30,
                    "edge_min": 0.05,
                },
                "escalation_model": "sonnet",
                "thinking_budget": {
                    "light": 1024,
                    "deep": 4096,
                },
            },
            "cost_tracking": {
                "daily_limit_usd": 5.00,
                "monthly_budget_usd": 100.00,
                "alert_at_pct": 80,
            },
            "fallback": {
                "quant_only_min_score": 0.25,
                "quant_only_min_edge": 0.05,
                "quant_only_bet_modifier": 0.5,
            },
        },
    }


def _default_runtime_state() -> dict:
    return {
        "total_resolved": 0,
        "last_adjustment_at_trade": 0,
        "next_adjustment_at_trade": 200,
        "signal_accuracy": {},
        "adjustment_history": [],
        "active_reverts": [],
        "phantom_summary": {
            "total": 0,
            "resolved": 0,
            "would_have_won": 0,
            "would_have_pnl": 0.0,
        },
    }
