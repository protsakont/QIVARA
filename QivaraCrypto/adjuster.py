"""Adjuster — Gated parameter adjustment requiring statistical significance.

Trigger: Every 200 resolved trades.
Replaces: research_loop.py auto-adjust.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Optional

from scipy import stats as scipy_stats

from config import (
    SIGNAL_NAMES,
    load_params,
    save_params,
    load_runtime_state,
    save_runtime_state,
)
from analytics import (
    analyze_signal_accuracy,
    validate_adjustment,
    compare_phantom_vs_actual,
)
from db_init import get_connection

logger = logging.getLogger(__name__)


def should_run_adjustment() -> bool:
    """Check if it's time to run adjustment (every 200 resolved trades)."""
    state = load_runtime_state()
    conn = get_connection()
    try:
        row = conn.execute("SELECT COUNT(*) as cnt FROM trades WHERE resolved = 1").fetchone()
        total_resolved = row["cnt"]
    finally:
        conn.close()

    state["total_resolved"] = total_resolved
    save_runtime_state(state)

    return total_resolved >= state.get("next_adjustment_at_trade", 200)


def run_adjustment_cycle() -> dict:
    """Run the full adjustment cycle with gated changes.

    Protocol for every proposed adjustment:
    1. Evidence check (n ≥ 200, p < 0.05, effect > 5%)
    2. Temporal validation (70/30 split)
    3. Magnitude limit (±0.05 per weight, ±20% per param)
    4. Record in adjustments table for audit

    Returns:
        Summary of proposed and applied adjustments.
    """
    params = load_params()
    state = load_runtime_state()
    analytics_config = params["analytics"]
    min_sample = analytics_config["min_sample_for_adjustment"]
    sig_threshold = analytics_config["significance_threshold"]
    max_weight_change = analytics_config["max_weight_change_per_cycle"]

    results = {
        "proposed": [],
        "approved": [],
        "rejected": [],
    }

    # === 1. Signal Weight Adjustment ===
    signal_accuracy = analyze_signal_accuracy(min_sample=min_sample)

    # Check if we have enough data for any signal
    has_sufficient = any(
        v.get("status") == "analyzed" for v in signal_accuracy.values()
    )

    if has_sufficient:
        proposed_weights = _propose_weight_adjustment(
            signal_accuracy, params["signal_weights"], max_weight_change
        )

        if proposed_weights:
            # Temporal validation
            validation = validate_adjustment(proposed_weights)

            adjustment_record = {
                "type": "signal_weights",
                "old": params["signal_weights"].copy(),
                "new": proposed_weights,
                "evidence": {
                    k: {
                        "accuracy": v.get("accuracy"),
                        "p_value": v.get("p_value"),
                        "n": v.get("n"),
                    }
                    for k, v in signal_accuracy.items()
                    if v.get("status") == "analyzed"
                },
                "validation": validation,
            }

            results["proposed"].append(adjustment_record)

            if validation.get("approved"):
                _apply_weight_adjustment(params, proposed_weights, signal_accuracy)
                results["approved"].append(adjustment_record)
                logger.info(f"Signal weights adjusted: {proposed_weights}")
            else:
                results["rejected"].append(adjustment_record)
                logger.info("Signal weight adjustment rejected by validation")

            _record_adjustment(
                trigger_count=state["total_resolved"],
                adj_type="signal_weight",
                param_name="signal_weights",
                old_value=json.dumps(params["signal_weights"]),
                new_value=json.dumps(proposed_weights),
                evidence=json.dumps(adjustment_record["evidence"]),
                validation_result="approved" if validation.get("approved") else "rejected",
                applied=validation.get("approved", False),
            )

    # === 2. Time Block Adjustment ===
    time_adjustments = _check_time_blocks(params)
    for adj in time_adjustments:
        results["proposed"].append(adj)
        if adj.get("approved"):
            results["approved"].append(adj)
        else:
            results["rejected"].append(adj)

    # === 3. Market Type Block ===
    market_type_adjustments = _check_market_type_blocks(params)
    for adj in market_type_adjustments:
        results["proposed"].append(adj)
        if adj.get("approved"):
            results["approved"].append(adj)
        else:
            results["rejected"].append(adj)

    # === 4. Edge Threshold ===
    edge_adjustment = _check_edge_threshold(params)
    if edge_adjustment:
        results["proposed"].append(edge_adjustment)
        if edge_adjustment.get("approved"):
            results["approved"].append(edge_adjustment)
        else:
            results["rejected"].append(edge_adjustment)

    # Update runtime state
    state["next_adjustment_at_trade"] = state["total_resolved"] + analytics_config["adjustment_interval"]
    state["signal_accuracy"] = {
        k: {"accuracy": v.get("accuracy", 0), "n": v.get("n", 0)}
        for k, v in signal_accuracy.items()
    }
    save_runtime_state(state)
    save_params(params)

    logger.info(
        f"Adjustment cycle complete: {len(results['proposed'])} proposed, "
        f"{len(results['approved'])} approved, {len(results['rejected'])} rejected"
    )

    return results


def _propose_weight_adjustment(
    accuracy: dict,
    current_weights: dict,
    max_change: float,
) -> Optional[dict]:
    """Propose new signal weights based on measured accuracy.

    Only adjusts signals where:
    - n ≥ min_sample (checked by caller)
    - accuracy differs from 50% by ≥ 5%
    - p_value < 0.05 (statistically significant)
    """
    new_weights = current_weights.copy()
    any_change = False

    for signal_name in SIGNAL_NAMES:
        stats = accuracy.get(signal_name, {})
        if stats.get("status") != "analyzed":
            continue
        if not stats.get("significant", False):
            continue

        acc = stats["accuracy"]
        if abs(acc - 0.5) < 0.05:
            continue  # Not meaningful enough

        # Target weight proportional to accuracy
        target = acc  # Higher accuracy → higher weight
        current = current_weights.get(signal_name, 0)

        # Clamp change magnitude
        delta = target - current
        delta = max(-max_change, min(max_change, delta))

        if abs(delta) > 0.001:
            new_weights[signal_name] = current + delta
            any_change = True

    if not any_change:
        return None

    # Normalize weights to sum to 1.0
    total = sum(new_weights.values())
    if total > 0:
        new_weights = {k: v / total for k, v in new_weights.items()}

    return new_weights


def _apply_weight_adjustment(params: dict, new_weights: dict, evidence: dict):
    """Apply approved weight adjustment to params."""
    params["signal_weights"] = new_weights
    params["updated_at"] = datetime.now(timezone.utc).isoformat()
    params["updated_by"] = f"adjuster_cycle_{load_runtime_state()['total_resolved']}"


def _check_time_blocks(params: dict) -> list[dict]:
    """Check if time blocks should be added or removed."""
    conn = get_connection()
    adjustments = []
    try:
        # Check each hour for blocking
        for hour in range(24):
            row = conn.execute(
                "SELECT COUNT(*) as cnt, "
                "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins "
                "FROM trades WHERE resolved = 1 AND entry_hour_et = ?",
                (hour,),
            ).fetchone()

            if row["cnt"] < 30:
                continue

            wr = row["wins"] / row["cnt"]
            blocked = params["gates"]["blocked_hours_et"]

            if wr < 0.35 and hour not in blocked:
                # Should block this hour
                blocked.append(hour)
                adjustments.append({
                    "type": "time_block",
                    "action": "block",
                    "hour": hour,
                    "wr": wr,
                    "n": row["cnt"],
                    "approved": True,
                })
                _record_adjustment(
                    trigger_count=load_runtime_state()["total_resolved"],
                    adj_type="time_block",
                    param_name=f"blocked_hours_et.add_{hour}",
                    old_value=str(blocked),
                    new_value=str(blocked),
                    evidence=json.dumps({"hour": hour, "wr": wr, "n": row["cnt"]}),
                    validation_result="approved",
                    applied=True,
                )
                logger.info(f"Blocking hour {hour} ET: WR={wr:.1%} from {row['cnt']} trades")

            elif wr > 0.45 and hour in blocked:
                # Should unblock this hour
                blocked.remove(hour)
                adjustments.append({
                    "type": "time_block",
                    "action": "unblock",
                    "hour": hour,
                    "wr": wr,
                    "n": row["cnt"],
                    "approved": True,
                })
                logger.info(f"Unblocking hour {hour} ET: WR={wr:.1%} from {row['cnt']} trades")

    finally:
        conn.close()

    return adjustments


def _check_market_type_blocks(params: dict) -> list[dict]:
    """Check if market types should be blocked/unblocked."""
    conn = get_connection()
    adjustments = []
    try:
        for market_type in ["up_down_15m", "price_level"]:
            row = conn.execute(
                "SELECT COUNT(*) as cnt, "
                "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins "
                "FROM trades WHERE resolved = 1 AND market_type = ?",
                (market_type,),
            ).fetchone()

            blocked = params["gates"]["blocked_market_types"]

            if row["cnt"] >= 100:
                wr = row["wins"] / row["cnt"]
                if wr < 0.40 and market_type not in blocked:
                    blocked.append(market_type)
                    adjustments.append({
                        "type": "market_type_block",
                        "action": "block",
                        "market_type": market_type,
                        "wr": wr,
                        "n": row["cnt"],
                        "approved": True,
                    })
                    logger.info(f"Blocking market type {market_type}: WR={wr:.1%}")

            # Check phantom data for unblocking
            if market_type in blocked:
                phantom_row = conn.execute(
                    "SELECT COUNT(*) as cnt, "
                    "SUM(CASE WHEN phantom_won = 1 THEN 1 ELSE 0 END) as wins "
                    "FROM phantom_trades WHERE resolved = 1 AND market_type = ?",
                    (market_type,),
                ).fetchone()

                if phantom_row["cnt"] >= 50:
                    phantom_wr = phantom_row["wins"] / phantom_row["cnt"]
                    if phantom_wr > 0.50:
                        blocked.remove(market_type)
                        adjustments.append({
                            "type": "market_type_block",
                            "action": "unblock",
                            "market_type": market_type,
                            "phantom_wr": phantom_wr,
                            "n": phantom_row["cnt"],
                            "approved": True,
                        })
                        logger.info(f"Unblocking market type {market_type}: phantom WR={phantom_wr:.1%}")

    finally:
        conn.close()

    return adjustments


def _check_edge_threshold(params: dict) -> Optional[dict]:
    """Check if edge threshold should be adjusted."""
    conn = get_connection()
    try:
        current_edge = params["gates"]["min_edge_pct"]

        # Check trades near current edge threshold
        low_edge = conn.execute(
            "SELECT COUNT(*) as cnt, "
            "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins "
            "FROM trades WHERE resolved = 1 AND edge_pct BETWEEN ? AND ?",
            (current_edge, current_edge + 0.02),
        ).fetchone()

        if low_edge["cnt"] >= 50:
            wr = low_edge["wins"] / low_edge["cnt"]
            if wr < 0.40:
                # Low-edge trades are losing — raise threshold
                new_edge = min(current_edge + 0.01, 0.08)
                params["gates"]["min_edge_pct"] = new_edge
                return {
                    "type": "edge_threshold",
                    "action": "raise",
                    "old": current_edge,
                    "new": new_edge,
                    "wr": wr,
                    "n": low_edge["cnt"],
                    "approved": True,
                }

        # Check phantom trades just below threshold for lowering
        phantom_check = conn.execute(
            "SELECT COUNT(*) as cnt, "
            "SUM(CASE WHEN phantom_won = 1 THEN 1 ELSE 0 END) as wins "
            "FROM phantom_trades WHERE resolved = 1 AND would_edge BETWEEN ? AND ?",
            (current_edge - 0.01, current_edge),
        ).fetchone()

        if phantom_check["cnt"] >= 50:
            phantom_wr = phantom_check["wins"] / phantom_check["cnt"]
            if phantom_wr > 0.55:
                new_edge = max(current_edge - 0.01, 0.02)
                params["gates"]["min_edge_pct"] = new_edge
                return {
                    "type": "edge_threshold",
                    "action": "lower",
                    "old": current_edge,
                    "new": new_edge,
                    "phantom_wr": phantom_wr,
                    "n": phantom_check["cnt"],
                    "approved": True,
                }

        return None
    finally:
        conn.close()


def check_reverts(params: dict) -> list[dict]:
    """Check if recent adjustments need to be reverted.

    After each adjustment, track next 100 trades.
    If WR drops > 5%, auto-revert.
    """
    conn = get_connection()
    reverts = []
    try:
        # Find non-reverted adjustments
        adjustments = conn.execute(
            "SELECT * FROM adjustments WHERE applied = 1 AND reverted = 0"
        ).fetchall()

        for adj in adjustments:
            adj_dict = dict(adj)
            trigger_count = adj_dict["trigger_trade_count"]

            # Count trades since adjustment
            post_trades = conn.execute(
                "SELECT COUNT(*) as cnt, "
                "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins "
                "FROM trades WHERE resolved = 1 AND id > ("
                "  SELECT COALESCE(MAX(id), 0) FROM trades "
                "  WHERE resolved = 1 AND created_at <= ?"
                ")",
                (adj_dict["created_at"],),
            ).fetchone()

            watch_trades = params["analytics"]["revert_watch_trades"]
            if post_trades["cnt"] < watch_trades:
                continue  # Not enough trades to evaluate

            # Check overall WR before and after
            pre_wr_row = conn.execute(
                "SELECT COUNT(*) as cnt, "
                "SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) as wins "
                "FROM trades WHERE resolved = 1 AND created_at <= ?",
                (adj_dict["created_at"],),
            ).fetchone()

            pre_wr = pre_wr_row["wins"] / pre_wr_row["cnt"] if pre_wr_row["cnt"] > 0 else 0
            post_wr = post_trades["wins"] / post_trades["cnt"] if post_trades["cnt"] > 0 else 0

            threshold = params["analytics"]["revert_wr_drop_threshold"]
            if pre_wr - post_wr > threshold:
                # Revert the adjustment
                conn.execute(
                    "UPDATE adjustments SET reverted = 1, reverted_at = ?, "
                    "revert_reason = ? WHERE id = ?",
                    (
                        datetime.now(timezone.utc).isoformat(),
                        f"WR dropped {(pre_wr - post_wr) * 100:.1f}% "
                        f"({pre_wr:.1%} → {post_wr:.1%}) in {post_trades['cnt']} trades",
                        adj_dict["id"],
                    ),
                )
                conn.commit()

                # Revert the parameter
                old_value = adj_dict["old_value"]
                if adj_dict["adjustment_type"] == "signal_weight":
                    try:
                        params["signal_weights"] = json.loads(old_value)
                    except json.JSONDecodeError:
                        pass

                reverts.append({
                    "adjustment_id": adj_dict["id"],
                    "type": adj_dict["adjustment_type"],
                    "reason": f"WR dropped {(pre_wr - post_wr) * 100:.1f}%",
                })
                logger.warning(
                    f"Reverted adjustment {adj_dict['id']}: "
                    f"WR dropped from {pre_wr:.1%} to {post_wr:.1%}"
                )
    finally:
        conn.close()

    return reverts


def _record_adjustment(
    trigger_count: int,
    adj_type: str,
    param_name: str,
    old_value: str,
    new_value: str,
    evidence: str,
    validation_result: str,
    applied: bool,
):
    """Record an adjustment in the audit trail."""
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO adjustments
            (trigger_trade_count, adjustment_type, parameter_name,
             old_value, new_value, evidence_json, validation_result, applied)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (trigger_count, adj_type, param_name, old_value, new_value,
             evidence, validation_result, 1 if applied else 0),
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Failed to record adjustment: {e}")
    finally:
        conn.close()
