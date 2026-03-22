"""Consensus Gate — Agreement check between signal model and LLM.

Supports normal mode (quant + LLM consensus) and fallback mode (quant-only
when Claude API is unavailable).
"""

import logging
from dataclasses import dataclass
from typing import Optional

from config import load_params
from signal_model import SignalScore
from llm_analyst import LLMAnalysis

logger = logging.getLogger(__name__)


@dataclass
class TradeDecision:
    should_trade: bool
    direction: str  # "YES" or "NO"
    edge: float
    ai_probability: float
    quant_score: float
    skip_reason: str = ""
    gate_name: str = ""
    source: str = "consensus"  # "consensus" or "quant_only_fallback"
    bet_modifier: float = 1.0  # reduced in fallback mode


def check_consensus(
    signal_score: SignalScore,
    llm_analysis: LLMAnalysis,
    market_price: float,
    params: Optional[dict] = None,
) -> TradeDecision:
    """Check agreement between quant model and LLM.

    If LLM source is "fallback" (Claude unavailable), uses conservative
    quant-only decision path with tighter thresholds and half bet size.

    Args:
        signal_score: Output from signal_model.
        llm_analysis: Output from llm_analyst (may be fallback).
        market_price: Current YES price (implied probability).
        params: Parameters dict.

    Returns:
        TradeDecision indicating whether to trade and details.
    """
    if params is None:
        params = load_params()

    # Fallback mode: Claude API unavailable
    if llm_analysis.source == "fallback":
        return _quant_only_decision(signal_score, market_price, params)

    # Normal consensus mode
    return _consensus_decision(signal_score, llm_analysis, market_price, params)


def _consensus_decision(
    signal_score: SignalScore,
    llm_analysis: LLMAnalysis,
    market_price: float,
    params: dict,
) -> TradeDecision:
    """Normal mode: both quant and LLM must agree."""
    gates = params["gates"]
    min_edge = gates["min_edge_pct"]
    max_edge = gates["max_edge_pct"]
    min_quant = gates["min_quant_score"]

    signal_direction = signal_score.direction  # "UP" or "DOWN"
    llm_direction = llm_analysis.direction  # "UP" or "DOWN"

    # Both must agree on direction
    if signal_direction != llm_direction:
        return TradeDecision(
            should_trade=False,
            direction="",
            edge=0,
            ai_probability=llm_analysis.probability_up,
            quant_score=signal_score.score,
            skip_reason=f"Disagreement: quant={signal_direction}, llm={llm_direction}",
            gate_name="disagreement",
        )

    # Calculate edge
    if llm_direction == "UP":
        ai_prob = llm_analysis.probability_up
        trade_direction = "YES"
    else:
        ai_prob = 1.0 - llm_analysis.probability_up
        trade_direction = "NO"
        market_price = 1.0 - market_price  # NO price

    edge = ai_prob - market_price

    # Edge must be sufficient (minimum 3%)
    if edge < min_edge:
        return TradeDecision(
            should_trade=False,
            direction=trade_direction,
            edge=edge,
            ai_probability=llm_analysis.probability_up,
            quant_score=signal_score.score,
            skip_reason=f"Insufficient edge: {edge:.4f} < {min_edge}",
            gate_name="edge_threshold",
        )

    # Edge must not be suspiciously large
    if edge > max_edge:
        return TradeDecision(
            should_trade=False,
            direction=trade_direction,
            edge=edge,
            ai_probability=llm_analysis.probability_up,
            quant_score=signal_score.score,
            skip_reason=f"Suspicious edge: {edge:.4f} > {max_edge}",
            gate_name="suspicious_edge",
        )

    # Quant score must be strong enough
    if signal_score.magnitude < min_quant:
        return TradeDecision(
            should_trade=False,
            direction=trade_direction,
            edge=edge,
            ai_probability=llm_analysis.probability_up,
            quant_score=signal_score.score,
            skip_reason=f"Weak quant signal: {signal_score.magnitude:.4f} < {min_quant}",
            gate_name="weak_quant_signal",
        )

    logger.info(
        f"Consensus reached: {trade_direction}, edge={edge:.4f}, "
        f"quant={signal_score.score:+.4f}, ai_prob={ai_prob:.4f}"
    )

    return TradeDecision(
        should_trade=True,
        direction=trade_direction,
        edge=edge,
        ai_probability=llm_analysis.probability_up,
        quant_score=signal_score.score,
        source="consensus",
    )


def _quant_only_decision(
    signal_score: SignalScore,
    market_price: float,
    params: dict,
) -> TradeDecision:
    """Fallback mode: quant score only, tighter thresholds, half bet size.

    Used when Claude API is unavailable (circuit breaker, cost limit, errors).
    More conservative than normal consensus to compensate for missing AI validation.
    """
    fallback = params.get("claude", {}).get("fallback", {})
    min_score = fallback.get("quant_only_min_score", 0.25)
    min_edge = fallback.get("quant_only_min_edge", 0.05)
    bet_modifier = fallback.get("quant_only_bet_modifier", 0.5)

    # Require stronger quant signal in fallback mode
    if signal_score.magnitude < min_score:
        return TradeDecision(
            should_trade=False,
            direction="",
            edge=0,
            ai_probability=0.5,
            quant_score=signal_score.score,
            skip_reason=f"Quant-only weak signal: {signal_score.magnitude:.4f} < {min_score}",
            gate_name="quant_only_weak",
            source="quant_only_fallback",
        )

    # Derive direction and conservative probability estimate
    if signal_score.direction == "UP":
        trade_direction = "YES"
        ai_prob = 0.5 + (signal_score.magnitude * 0.15)
    else:
        trade_direction = "NO"
        ai_prob = 0.5 + (signal_score.magnitude * 0.15)
        market_price = 1.0 - market_price

    edge = ai_prob - market_price

    # Higher edge threshold in fallback mode
    if edge < min_edge:
        return TradeDecision(
            should_trade=False,
            direction=trade_direction,
            edge=edge,
            ai_probability=ai_prob if trade_direction == "YES" else 1.0 - ai_prob,
            quant_score=signal_score.score,
            skip_reason=f"Quant-only low edge: {edge:.4f} < {min_edge}",
            gate_name="quant_only_low_edge",
            source="quant_only_fallback",
        )

    logger.info(
        f"Quant-only fallback: {trade_direction}, edge={edge:.4f}, "
        f"quant={signal_score.score:+.4f}, bet_modifier={bet_modifier}"
    )

    return TradeDecision(
        should_trade=True,
        direction=trade_direction,
        edge=edge,
        ai_probability=ai_prob if trade_direction == "YES" else 1.0 - ai_prob,
        quant_score=signal_score.score,
        source="quant_only_fallback",
        bet_modifier=bet_modifier,
    )
