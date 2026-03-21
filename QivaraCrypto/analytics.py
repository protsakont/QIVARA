"""Analytics Engine — Rule-based signal scoring + statistical tests.

Replaces: research_loop.py, learner.py, calibrator.py, ml_classifier.py
Trigger: Every 200 resolved trades
"""

import logging
import math
from collections import defaultdict
from typing import Optional

from scipy import stats as scipy_stats
from statsmodels.stats.proportion import proportion_confint

from config import SIGNAL_NAMES, load_params
from db_init import get_connection

logger = logging.getLogger(__name__)


# === 6A: Signal Performance Analysis ===

def analyze_signal_accuracy(min_sample: int = 200) -> dict:
    """Rule-based signal accuracy analysis.

    For each signal, counts how often signal direction matched outcome direction.
    No AI opinion involved — purely directional matching.

    Returns:
        Dict of signal_name → accuracy stats.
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
                # If phantom WR > actual WR → gate is blocking profitable trades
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
    import json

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
        actual_direction = "UP" if trade["outcome"] == "WIN" and trade["side"] == "YES" else "DOWN"
        # More precise: if outcome matches side, the market direction confirmed the bet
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


# === Comprehensive Report ===

def generate_analytics_report() -> dict:
    """Generate a full analytics report combining all analyses."""
    return {
        "signal_accuracy": analyze_signal_accuracy(),
        "calibration": analyze_calibration(),
        "phantom_comparison": compare_phantom_vs_actual(),
    }
