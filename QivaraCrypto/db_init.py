"""Database initialization — SQLite schema for Trading Bot v2 (Claude Edition)."""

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

    -- Claude-specific columns
    claude_model TEXT,
    claude_thinking TEXT,
    claude_cost_usd REAL,
    claude_latency_ms INTEGER,
    claude_cached INTEGER,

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

-- Claude API cost tracking
CREATE TABLE IF NOT EXISTS api_costs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    hour INTEGER NOT NULL,
    model TEXT NOT NULL,
    requests INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    cache_write_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    avg_latency_ms REAL DEFAULT 0,
    errors INTEGER DEFAULT 0,
    fallback_count INTEGER DEFAULT 0,
    UNIQUE(date, hour, model)
);

-- Claude response quality tracking
CREATE TABLE IF NOT EXISTS claude_quality (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    thinking_tokens INTEGER,
    json_parse_success INTEGER NOT NULL,
    probability_in_range INTEGER NOT NULL,
    reasoning_length INTEGER,
    was_escalated INTEGER DEFAULT 0,
    FOREIGN KEY (trade_id) REFERENCES trades(id)
);

CREATE INDEX IF NOT EXISTS idx_trades_market_id ON trades(market_id);
CREATE INDEX IF NOT EXISTS idx_trades_resolved ON trades(resolved);
CREATE INDEX IF NOT EXISTS idx_trades_created ON trades(created_at);
CREATE INDEX IF NOT EXISTS idx_phantom_resolved ON phantom_trades(resolved);
CREATE INDEX IF NOT EXISTS idx_phantom_market ON phantom_trades(market_id);
CREATE INDEX IF NOT EXISTS idx_signal_perf_signal ON signal_performance(signal_name);
CREATE INDEX IF NOT EXISTS idx_signal_perf_trade ON signal_performance(trade_id);
CREATE INDEX IF NOT EXISTS idx_api_costs_date ON api_costs(date);
CREATE INDEX IF NOT EXISTS idx_claude_quality_trade ON claude_quality(trade_id);
"""

# Migration SQL for existing databases (adds new columns to trades table)
MIGRATION_SQL = """
-- Add Claude columns to existing trades table (safe to run multiple times)
ALTER TABLE trades ADD COLUMN claude_model TEXT;
ALTER TABLE trades ADD COLUMN claude_thinking TEXT;
ALTER TABLE trades ADD COLUMN claude_cost_usd REAL;
ALTER TABLE trades ADD COLUMN claude_latency_ms INTEGER;
ALTER TABLE trades ADD COLUMN claude_cached INTEGER;
"""


def init_db():
    """Initialize the database with the v2 Claude Edition schema."""
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.executescript(SCHEMA)
        conn.commit()
        logger.info(f"Database initialized at {DB_PATH}")
    finally:
        conn.close()


def migrate_db():
    """Run migrations for existing databases (adds Claude columns)."""
    conn = sqlite3.connect(str(DB_PATH))
    try:
        # Check if claude_model column already exists
        cursor = conn.execute("PRAGMA table_info(trades)")
        columns = [row[1] for row in cursor.fetchall()]

        if "claude_model" not in columns:
            for line in MIGRATION_SQL.strip().split("\n"):
                line = line.strip()
                if line and not line.startswith("--"):
                    try:
                        conn.execute(line)
                    except sqlite3.OperationalError as e:
                        if "duplicate column" not in str(e).lower():
                            logger.warning(f"Migration warning: {e}")
            conn.commit()
            logger.info("Database migrated: Claude columns added to trades table")
        else:
            logger.info("Database already has Claude columns")

        # Ensure new tables exist
        conn.executescript(SCHEMA)
        conn.commit()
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
    migrate_db()
    print(f"Database created/migrated at {DB_PATH}")
