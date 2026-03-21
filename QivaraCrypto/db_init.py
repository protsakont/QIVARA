"""Database initialization — SQLite schema for Trading Bot v2."""

import sqlite3
import logging
from config import DB_PATH

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    market_id TEXT NOT NULL,
    question TEXT NOT NULL,

    side TEXT NOT NULL,
    shares REAL,
    price REAL,
    bet_usd REAL NOT NULL,
    order_id TEXT,
    end_date TEXT,
    fill_price REAL,
    slippage REAL,

    ai_probability REAL NOT NULL,
    ai_reasoning TEXT,
    quant_score REAL NOT NULL,

    signals_json TEXT NOT NULL,
    indicators_json TEXT NOT NULL,
    signal_weights_used TEXT,

    market_price REAL NOT NULL,
    regime TEXT NOT NULL,
    regime_strength REAL,
    btc_price REAL NOT NULL,
    market_type TEXT NOT NULL,
    entry_hour_et INTEGER,

    edge_pct REAL NOT NULL,
    kelly_raw REAL,
    kelly_bet REAL,

    decision_source TEXT NOT NULL DEFAULT 'consensus',
    signal_direction TEXT,
    llm_direction TEXT,

    resolved INTEGER DEFAULT 0,
    outcome TEXT,
    pnl REAL,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS phantom_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    market_id TEXT NOT NULL,
    question TEXT NOT NULL,

    would_direction TEXT NOT NULL,
    would_ai_prob REAL NOT NULL,
    would_edge REAL NOT NULL,
    would_bet_usd REAL NOT NULL,
    would_quant_score REAL,

    skip_reason TEXT NOT NULL,
    gate_name TEXT NOT NULL,

    signals_json TEXT NOT NULL,
    indicators_json TEXT NOT NULL,
    regime TEXT NOT NULL,
    market_type TEXT NOT NULL,
    btc_price REAL NOT NULL,
    market_price REAL NOT NULL,

    resolved INTEGER DEFAULT 0,
    actual_outcome TEXT,
    phantom_pnl REAL,
    phantom_won INTEGER
);

CREATE TABLE IF NOT EXISTS signal_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id INTEGER NOT NULL,
    signal_name TEXT NOT NULL,
    signal_value REAL NOT NULL,
    signal_direction TEXT NOT NULL,
    actual_direction TEXT NOT NULL,
    correct INTEGER NOT NULL,
    market_type TEXT NOT NULL,
    regime TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (trade_id) REFERENCES trades(id)
);

CREATE TABLE IF NOT EXISTS adjustments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    trigger_trade_count INTEGER NOT NULL,
    adjustment_type TEXT NOT NULL,
    parameter_name TEXT NOT NULL,
    old_value TEXT NOT NULL,
    new_value TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    validation_result TEXT NOT NULL,
    applied INTEGER NOT NULL DEFAULT 0,
    reverted INTEGER DEFAULT 0,
    reverted_at TEXT,
    revert_reason TEXT
);

CREATE TABLE IF NOT EXISTS daily_stats (
    date TEXT PRIMARY KEY,
    trades INTEGER DEFAULT 0,
    wins INTEGER DEFAULT 0,
    losses INTEGER DEFAULT 0,
    pnl REAL DEFAULT 0,
    total_bet REAL DEFAULT 0,
    phantom_trades INTEGER DEFAULT 0,
    phantom_would_win INTEGER DEFAULT 0,
    phantom_would_pnl REAL DEFAULT 0,
    max_drawdown REAL DEFAULT 0,
    sharpe_ratio REAL
);

CREATE INDEX IF NOT EXISTS idx_trades_market_id ON trades(market_id);
CREATE INDEX IF NOT EXISTS idx_trades_resolved ON trades(resolved);
CREATE INDEX IF NOT EXISTS idx_trades_created ON trades(created_at);
CREATE INDEX IF NOT EXISTS idx_phantom_resolved ON phantom_trades(resolved);
CREATE INDEX IF NOT EXISTS idx_phantom_market ON phantom_trades(market_id);
CREATE INDEX IF NOT EXISTS idx_signal_perf_signal ON signal_performance(signal_name);
CREATE INDEX IF NOT EXISTS idx_signal_perf_trade ON signal_performance(trade_id);
"""


def init_db():
    """Initialize the database with the v2 schema."""
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.executescript(SCHEMA)
        conn.commit()
        logger.info(f"Database initialized at {DB_PATH}")
    finally:
        conn.close()


def get_connection() -> sqlite3.Connection:
    """Get a database connection with row factory."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_db()
    print(f"Database created at {DB_PATH}")
