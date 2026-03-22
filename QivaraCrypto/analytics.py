"""Analytics Engine — Rule-based signal scoring + statistical tests (Claude Edition).

Replaces: research_loop.py, learner.py, calibrator.py, ml_classifier.py
Trigger: Every 200 resolved trades
New: Opus Batch API for deep analytics reports (every 200 trades).
"""

import json
import logging
import math
from collections import defaultdict
from typing import Optional

from scipy import stats as scipy_stats
from statsmodels.stats.proportion import proportion_confint

from config import SIGNAL_NAMES, load_params, ANTHROPIC_API_KEY, CLAUDE_ANALYTICS_MODEL
from db_init import get_connection

logger = logging.getLogger(__name__)


# === 6A: Signal Performance Analysis ===

def analyze_signal_accuracy(min_sample: int = 200) -> dict:
    """Rule-based signal accuracy analysis.

    For each signal, counts how often signal direction matched outcome direction.
    No AI opinion involved — purely directional matching.

    Returns:
        Dict of signal_name -> accuracy stats.
    """
    conn = get_connection()
    try:
        results = {}
        for signal_name in SIGNAL_NAMES:
            rows = conn.execute(
                "SELECT correct, COUNT(*) as cnt "
                "FROM signal_performance WHERE signal_name = ? "
                "GROUP BY correct",
                (signal_name,),
            ).fetchall()

            correct = 0
            wrong = 0
            for r in rows:
                if r["correct"] == 1:
                    correct = r["cnt"]
                else:
                    wrong = r["cnt"]

            total = correct + wrong

            if total < min_sample:
                results[signal_name] = {
                    "status": "insufficient_data",
                    "accuracy": correct / total if total > 0 else 0,
                    "n": total,
                    "note": f"Need {min_sample - total} more trades",
                }
                continue

            accuracy = correct / total

            # Binomial test: is this signal better than random (50%)?
            p_value = float(scipy_stats.binomtest(correct, total, 0.5).pvalue)

            # Wilson confidence interval
            ci_low, ci_high = proportion_confint(correct, total, method="wilson")

            results[signal_name] = {
                "status": "analyzed",
                "accuracy": accuracy,
                "n": total,
                "correct": correct,
                "wrong": wrong,
                "p_value": p_value,
                "significant": p_value < 0.05,
                "ci_95": (float(ci_low), float(ci_high)),
            }

        return results
    finally:
        conn.close()


def analyze_signal_accuracy_by_context(
    signal_name: str,
    group_by: str = "market_type",
    min_sample: int = 50,
) -> dict:
    """Analyze signal accuracy broken down by market_type or regime."""
    conn = get_connection()
    try:
        rows = conn.execute(
            f"SELECT {group_by}, correct, COUNT(*) as cnt "
            f"FROM signal_performance WHERE signal_name = ? "
            f"GROUP BY {group_by}, correct",
            (signal_name,),
        ).fetchall()

        groups = defaultdict(lambda: {"correct": 0, "wrong": 0})
        for r in rows:
            key = r[group_by]
            if r["correct"] == 1:
                groups[key]["correct"] = r["cnt"]
            else:
                groups[key]["wrong"] = r["cnt"]

        results = {}
        for key, counts in groups.items():
            total = counts["correct"] + counts["wrong"]
            if total < min_sample:
                continue
            results[key] = {
                "accuracy": counts["correct"] / total,
                "n": total,
                "p_value": float(scipy_stats.binomtest(counts["correct"], total, 0.5).pvalue),
            }
        return results
    finally:
        conn.close()


# === 6B: Confidence Calibration Analysis ===

def analyze_calibration() -> dict:
    """Measure how well AI probabilities match actual outcomes.

    Uses Brier Score + calibration curve.
    NOT fed back to AI (prevents circular reasoning).
    Used only by adjuster for decision-making.
    """
    conn = get_connection()
    try:
        trades = conn.execute(
            "SELECT ai_probability, side, outcome "
            "FROM trades WHERE resolved = 1 AND ai_probability IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()

    if len(trades) < 20:
        return {"status": "insufficient_data", "n": len(trades)}

    buckets = defaultdict(list)
    brier_sum = 0.0

    for t in trades:
        prob = t["ai_probability"]
        won = 1 if t["outcome"] == "WIN" else 0

        # Bucket by predicted probability
        bucket = round(prob, 1)
        buckets[bucket].append(won)

        # Brier score component
        brier_sum += (prob - won) ** 2

    calibration = {}
    for predicted_prob, outcomes in sorted(buckets.items()):
        if len(outcomes) < 20:
            continue
        actual_wr = sum(outcomes) / len(outcomes)
        calibration[str(predicted_prob)] = {
            "predicted": predicted_prob,
            "actual": actual_wr,
            "gap": abs(predicted_prob - actual_wr),
            "n": len(outcomes),
        }

    brier_score = brier_sum / len(trades)

    return {
        "status": "analyzed",
        "calibration": calibration,
        "brier_score": brier_score,
        "n": len(trades),
    }


# === 6C: Phantom vs Actual Comparison ===

def compare_phantom_vs_actual(min_gate_samples: int = 30) -> dict:
    """Compare phantom (skipped) trades vs actual trades.

    Answers:
    1. Overall: phantom WR vs actual WR
    2. Per gate: which gates help vs hurt
    3. Net value: P&L impact of each gate
    """
    conn = get_connection()
    try:
        # Actual trades
        actual = conn.execute(
            "SELECT COUNT(*) as cnt, "
            "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(pnl), 0) as pnl "
            "FROM trades WHERE resolved = 1"
        ).fetchone()

        # Phantom trades
        phantom = conn.execute(
            "SELECT COUNT(*) as cnt, "
            "SUM(CASE WHEN phantom_won = 1 THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(phantom_pnl), 0) as pnl "
            "FROM phantom_trades WHERE resolved = 1"
        ).fetchone()

        result = {
            "actual": {
                "count": actual["cnt"],
                "win_rate": actual["wins"] / actual["cnt"] * 100 if actual["cnt"] > 0 else 0,
                "pnl": actual["pnl"],
            },
            "phantom": {
                "count": phantom["cnt"],
                "win_rate": phantom["wins"] / phantom["cnt"] * 100 if phantom["cnt"] > 0 else 0,
                "pnl": phantom["pnl"],
            },
        }

        # Per-gate analysis
        gate_rows = conn.execute(
            "SELECT gate_name, COUNT(*) as cnt, "
            "SUM(CASE WHEN phantom_won = 1 THEN 1 ELSE 0 END) as wins, "
            "COALESCE(SUM(phantom_pnl), 0) as pnl "
            "FROM phantom_trades WHERE resolved = 1 "
            "GROUP BY gate_name"
        ).fetchall()

        actual_wr = actual["wins"] / actual["cnt"] if actual["cnt"] > 0 else 0.5
        gates = {}
        for r in gate_rows:
            if r["cnt"] < min_gate_samples:
                gates[r["gate_name"]] = {
                    "status": "insufficient_data",
                    "count": r["cnt"],
                }
                continue

            gate_wr = r["wins"] / r["cnt"]
            gates[r["gate_name"]] = {
                "count": r["cnt"],
                "win_rate": gate_wr * 100,
                "pnl": r["pnl"],
                # If phantom WR > actual WR -> gate is blocking profitable trades
                "verdict": "costly" if gate_wr > actual_wr else "helpful",
                "wr_vs_actual": (gate_wr - actual_wr) * 100,
            }

        result["gates"] = gates
        return result

    finally:
        conn.close()


# === 6D: Temporal Validation ===

def validate_adjustment(
    proposed_weights: dict,
    split_ratio: float = 0.7,
) -> dict:
    """Validate a proposed weight change using temporal train/test split.

    Args:
        proposed_weights: New signal weights to test.
        split_ratio: Fraction for training (rest for validation).

    Returns:
        Dict with approval status and metrics.
    """
    conn = get_connection()
    try:
        trades = conn.execute(
            "SELECT * FROM trades WHERE resolved = 1 ORDER BY created_at ASC"
        ).fetchall()
    finally:
        conn.close()

    if len(trades) < 100:
        return {"approved": False, "reason": "insufficient_trades", "n": len(trades)}

    split_idx = int(len(trades) * split_ratio)
    validate_set = [dict(t) for t in trades[split_idx:]]

    if len(validate_set) < 30:
        return {"approved": False, "reason": "validation_set_too_small", "n": len(validate_set)}

    current_params = load_params()
    current_weights = current_params["signal_weights"]

    # Simulate both weight sets on validation data
    current_metrics = _simulate_weights(validate_set, current_weights)
    proposed_metrics = _simulate_weights(validate_set, proposed_weights)

    improvement_pnl = proposed_metrics["correct"] - current_metrics["correct"]
    improvement_wr = proposed_metrics["accuracy"] - current_metrics["accuracy"]

    approved = improvement_pnl > 0 and improvement_wr > 0

    return {
        "approved": approved,
        "current_accuracy": current_metrics["accuracy"],
        "proposed_accuracy": proposed_metrics["accuracy"],
        "improvement_wr": improvement_wr,
        "improvement_correct_count": improvement_pnl,
        "validation_n": len(validate_set),
    }


def _simulate_weights(trades: list[dict], weights: dict) -> dict:
    """Simulate signal-weighted predictions on historical trades.

    For each trade, compute weighted score from signals, check if
    direction matches actual outcome.
    """
    correct = 0
    total = 0

    for trade in trades:
        try:
            signals = json.loads(trade["signals_json"])
        except (json.JSONDecodeError, TypeError):
            continue

        # Compute weighted score
        score = sum(
            signals.get(name, 0) * weights.get(name, 0)
            for name in SIGNAL_NAMES
        )

        predicted_direction = "UP" if score > 0 else "DOWN"
        if trade["side"] == "YES":
            actual_direction = "UP" if trade["outcome"] == "WIN" else "DOWN"
        else:
            actual_direction = "DOWN" if trade["outcome"] == "WIN" else "UP"

        if predicted_direction == actual_direction:
            correct += 1
        total += 1

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total > 0 else 0,
    }


# === 6E: Claude API Cost Analysis ===

def analyze_api_costs(days: int = 7) -> dict:
    """Analyze Claude API costs over the past N days."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT date, model, SUM(requests) as reqs, SUM(cost_usd) as cost, "
            "SUM(input_tokens) as input_tok, SUM(output_tokens) as output_tok, "
            "SUM(cache_read_tokens) as cache_read, SUM(errors) as errs, "
            "SUM(fallback_count) as fallbacks "
            "FROM api_costs "
            "GROUP BY date, model "
            "ORDER BY date DESC "
            "LIMIT ?",
            (days * 5,),  # max 5 models per day
        ).fetchall()

        daily = defaultdict(lambda: {"requests": 0, "cost": 0, "errors": 0, "models": {}})
        for r in rows:
            d = daily[r["date"]]
            d["requests"] += r["reqs"]
            d["cost"] += r["cost"]
            d["errors"] += r["errs"]
            d["models"][r["model"]] = {
                "requests": r["reqs"],
                "cost": r["cost"],
                "cache_read_tokens": r["cache_read"],
            }

        return {
            "daily": dict(daily),
            "total_cost": sum(d["cost"] for d in daily.values()),
            "total_requests": sum(d["requests"] for d in daily.values()),
            "avg_daily_cost": sum(d["cost"] for d in daily.values()) / max(len(daily), 1),
        }
    except Exception as e:
        logger.warning(f"API cost analysis error: {e}")
        return {"daily": {}, "total_cost": 0, "total_requests": 0, "avg_daily_cost": 0}
    finally:
        conn.close()


# === 6F: Deep Analytics via Opus Batch (every 200 trades) ===

def generate_opus_report_prompt() -> Optional[str]:
    """Generate a comprehensive analytics prompt for Opus Batch API.

    Called every 200 trades. Sends full analytics data to Opus for
    deep analysis and recommendations. Uses Batch API for 50% discount.

    Returns prompt string or None if insufficient data.
    """
    report = generate_analytics_report()

    if report["signal_accuracy"].get("momentum", {}).get("status") == "insufficient_data":
        return None

    # Build comprehensive prompt with all analytics data
    prompt = f"""Analyze this trading bot performance data and provide recommendations.

SIGNAL ACCURACY:
{json.dumps(report['signal_accuracy'], indent=2, default=str)}

CALIBRATION:
{json.dumps(report['calibration'], indent=2, default=str)}

PHANTOM vs ACTUAL:
{json.dumps(report['phantom_comparison'], indent=2, default=str)}

API COSTS:
{json.dumps(report.get('api_costs', {}), indent=2, default=str)}

Provide your analysis as JSON:
{{
  "overall_assessment": "<2-3 sentences>",
  "signal_recommendations": [
    {{"signal": "<name>", "action": "increase|decrease|keep", "reason": "<why>"}}
  ],
  "gate_recommendations": [
    {{"gate": "<name>", "action": "tighten|loosen|keep", "reason": "<why>"}}
  ],
  "cost_optimization": "<suggestions for reducing API costs>",
  "risk_warnings": ["<any concerns>"]
}}"""

    return prompt


def submit_opus_batch_report(claude_client) -> Optional[str]:
    """Submit analytics report to Opus via Batch API.

    Returns batch_id for tracking, or None if skipped.
    """
    prompt = generate_opus_report_prompt()
    if prompt is None:
        logger.info("Opus report skipped: insufficient data")
        return None

    if not ANTHROPIC_API_KEY:
        logger.warning("Opus report skipped: no API key")
        return None

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        # Use Batch API for 50% discount on Opus
        batch = client.messages.batches.create(
            requests=[
                {
                    "custom_id": "analytics-report",
                    "params": {
                        "model": CLAUDE_ANALYTICS_MODEL,
                        "max_tokens": 2048,
                        "system": [
                            {
                                "type": "text",
                                "text": (
                                    "You are a quantitative trading analyst. "
                                    "Analyze the bot's performance data and provide "
                                    "actionable recommendations. Be specific and data-driven. "
                                    "Do NOT suggest changes without statistical evidence."
                                ),
                            }
                        ],
                        "messages": [{"role": "user", "content": prompt}],
                    },
                }
            ]
        )

        logger.info(f"Opus batch report submitted: {batch.id}")
        return batch.id

    except Exception as e:
        logger.error(f"Opus batch submission failed: {e}")
        return None


# === Comprehensive Report ===

def generate_analytics_report() -> dict:
    """Generate a full analytics report combining all analyses."""
    return {
        "signal_accuracy": analyze_signal_accuracy(),
        "calibration": analyze_calibration(),
        "phantom_comparison": compare_phantom_vs_actual(),
        "api_costs": analyze_api_costs(),
    }
