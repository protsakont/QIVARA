"""Consensus Gate — Agreement check between signal model and LLM."""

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


def check_consensus(
    signal_score: SignalScore,
    llm_analysis: LLMAnalysis,
    market_price: float,
    params: Optional[dict] = None,
) -> TradeDecision:
    """Check agreement between quant model and LLM.

    Both must agree on direction, edge must be sufficient,
    and quant signal must be strong enough.

    Args:
        signal_score: Output from signal_model.
        llm_analysis: Output from llm_analyst.
        market_price: Current YES price (implied probability).
        params: Parameters dict.

    Returns:
        TradeDecision indicating whether to trade and details.
    """
    if params is None:
        params = load_params()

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
    )
