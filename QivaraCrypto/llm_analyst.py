"""LLM Analyst — Claude API decision with curated context.

Replaces: Qwen 35B via Ollama
Uses: Claude Haiku 4.5 (default) / Sonnet 4.6 (escalation) via Anthropic API
Features: Prompt caching, extended thinking, structured JSON output, fallback mode.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from claude_client import ClaudeClient, ModelTier
from config import load_params
from data_collector import MarketSnapshot
from signal_model import SignalScore

logger = logging.getLogger(__name__)

# System prompt is cached — pay full price only on first call per 5-min window.
# Subsequent cache hits cost 10% of input price.
SYSTEM_PROMPT = """You are a BTC short-term price analyst for Polymarket prediction markets.

Your job: Analyze real-time market data and estimate the probability that BTC will move in a specific direction within a short timeframe (usually 15 minutes to a few hours).

RULES:
- Focus ONLY on what the current data tells you
- DO NOT reference your past performance or trading history
- DO NOT assume you know which signals are reliable — treat all data equally
- Base your analysis on: signal values, technical indicators, market regime, and market context
- Be honest about uncertainty — if signals conflict, say so
- Output ONLY valid JSON matching the schema below

OUTPUT SCHEMA:
{
  "probability_up": <float 0.0-1.0>,
  "confidence": <float 0.0-1.0>,
  "reasoning": "<2-3 sentences explaining your analysis>",
  "signal_conflicts": "<any conflicting signals noted, or 'none'>",
  "market_type_note": "<observation about this market type>"
}"""


@dataclass
class LLMAnalysis:
    probability_up: float
    confidence: float
    reasoning: str
    market_type_note: str
    raw_response: str
    direction: str  # derived: "UP" if prob > 0.5, else "DOWN"
    source: str = "claude"
    cost_usd: float = 0.0
    latency_ms: int = 0
    thinking: str = ""
    model: str = ""
    cached: bool = False
    signal_conflicts: str = ""


def _build_user_prompt(
    snapshot: MarketSnapshot,
    market_question: str,
    market_price: float,
    time_remaining_min: float,
    quant_score: SignalScore,
    rag_context: str = "",
) -> str:
    """Build concise user prompt — fewer tokens = lower cost."""
    signals = snapshot.signals_dict()
    indicators = snapshot.indicators_dict()

    signal_lines = " ".join(
        f"{name}={val:+.3f}" for name, val in signals.items()
    )

    prompt = f"""MARKET: {market_question}
BTC: ${snapshot.btc_price:,.2f} | Market Price: {market_price:.3f} | Remaining: {time_remaining_min:.1f}min

SIGNALS (each -1.0 to +1.0):
{signal_lines}

INDICATORS:
RSI(5m)={indicators.get('rsi_5m', 0):.1f} RSI(1m)={indicators.get('rsi_1m', 0):.1f} BB={indicators.get('bollinger_position', 0):.2f}
BB_width={indicators.get('bollinger_width', 0):.3f} EMA_cross={indicators.get('ema_crossover', 0):+.4f}
MACD={indicators.get('macd_histogram', 0):+.4f} ATR={indicators.get('atr', 0):.2f} VWAP_dev={indicators.get('vwap_deviation', 0):+.4f}

REGIME: {snapshot.regime} (strength={snapshot.regime_strength:.2f})
QUANT SCORE: {quant_score.score:+.3f} ({quant_score.direction}, mag={quant_score.magnitude:.3f})"""

    if rag_context:
        prompt += f"\n\nCONTEXT:\n{rag_context}"

    prompt += "\n\nRespond with JSON only."
    return prompt


def _should_escalate(quant_score: SignalScore, market_price: float, params: dict) -> bool:
    """Determine if this analysis should escalate to Sonnet with thinking."""
    claude_params = params.get("claude", {})
    routing = claude_params.get("model_routing", {})
    threshold = routing.get("escalation_threshold", {})

    min_quant = threshold.get("quant_score_min", 0.30)
    min_edge = threshold.get("edge_min", 0.05)

    # Rough edge estimate from quant score
    estimated_edge = abs(quant_score.score) * 0.3
    return quant_score.magnitude >= min_quant and estimated_edge >= min_edge


class LLMAnalyst:
    """Manages LLM analysis using Claude API.

    Default: Haiku 4.5 (fast, cheap, no thinking)
    Escalation: Sonnet 4.6 (extended thinking) for high-value opportunities
    Fallback: Returns neutral analysis when API is unavailable
    """

    def __init__(self, claude_client: ClaudeClient):
        self.client = claude_client

    async def analyze(
        self,
        snapshot: MarketSnapshot,
        market_question: str,
        market_price: float,
        time_remaining_min: float,
        quant_score: SignalScore,
        rag_context: str = "",
    ) -> Optional[LLMAnalysis]:
        """Get LLM analysis for a market.

        Returns LLMAnalysis or None if analysis fails completely.
        Handles fallback internally when Claude API is unavailable.
        """
        params = load_params()

        user_prompt = _build_user_prompt(
            snapshot, market_question, market_price,
            time_remaining_min, quant_score, rag_context,
        )

        # Determine model tier based on escalation logic
        escalate = _should_escalate(quant_score, market_price, params)
        model = ModelTier.SONNET if escalate else ModelTier.HAIKU
        use_thinking = escalate

        # Get thinking budget from params
        claude_params = params.get("claude", {})
        routing = claude_params.get("model_routing", {})
        thinking_budgets = routing.get("thinking_budget", {})
        thinking_budget = thinking_budgets.get("deep" if escalate else "light", 2048)

        result = await self.client.analyze(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model=model,
            use_thinking=use_thinking,
            thinking_budget=thinking_budget,
        )

        # Fallback: Claude API unavailable -> return fallback analysis
        if result.get("fallback"):
            logger.warning(f"Claude fallback: {result.get('error', 'unknown')}")
            return LLMAnalysis(
                probability_up=0.5,
                confidence=0.0,
                reasoning=f"API unavailable ({result.get('error', 'unknown')}) — fallback to quant-only",
                market_type_note="",
                raw_response="",
                direction="UP" if quant_score.direction == "UP" else "DOWN",
                source="fallback",
                cost_usd=0,
                latency_ms=0,
                thinking="",
            )

        # Parse error in response
        if result.get("error") == "json_parse_failed":
            logger.warning(f"JSON parse failed: {result.get('raw', '')[:200]}")
            return None

        # Extract fields
        prob_up = float(result.get("probability_up", 0.5))
        prob_up = max(0.01, min(0.99, prob_up))

        return LLMAnalysis(
            probability_up=prob_up,
            confidence=float(result.get("confidence", 0.5)),
            reasoning=result.get("reasoning", ""),
            market_type_note=result.get("market_type_note", ""),
            raw_response=str(result),
            direction="UP" if prob_up > 0.5 else "DOWN",
            source=f"claude-{model.name.lower()}",
            cost_usd=result.get("_cost_usd", 0),
            latency_ms=result.get("_latency_ms", 0),
            thinking=result.get("_thinking", ""),
            model=result.get("_model", ""),
            cached=result.get("_cached", False),
            signal_conflicts=result.get("signal_conflicts", "none"),
        )
