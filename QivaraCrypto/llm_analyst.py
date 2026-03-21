"""LLM Analyst — Qwen 35B decision with curated context."""

import json
import logging
from dataclasses import dataclass
from typing import Optional

import aiohttp

from config import OLLAMA_URL, OLLAMA_MODEL
from data_collector import MarketSnapshot
from signal_model import SignalScore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a BTC short-term price analyst.
Analyze the data and give your probability estimate.
DO NOT reference your past performance.
DO NOT assume you know which signals are reliable.
Focus ONLY on what the current data tells you.

Respond in JSON format:
{
  "probability_up": <float 0.0-1.0>,
  "confidence": <float 0.0-1.0>,
  "reasoning": "<brief analysis>",
  "market_type_note": "<observation about market type if relevant>"
}"""


@dataclass
class LLMAnalysis:
    probability_up: float
    confidence: float
    reasoning: str
    market_type_note: str
    raw_response: str
    direction: str  # derived: "UP" if prob > 0.5, else "DOWN"


def _build_user_prompt(
    snapshot: MarketSnapshot,
    market_question: str,
    market_price: float,
    time_remaining_min: float,
    quant_score: SignalScore,
    rag_context: str = "",
) -> str:
    """Build the curated user prompt for the LLM."""
    signals = snapshot.signals_dict()
    indicators = snapshot.indicators_dict()

    signal_lines = "\n".join(
        f"  {name}: {val:+.3f} ({'bullish' if val > 0 else 'bearish' if val < 0 else 'neutral'})"
        for name, val in signals.items()
    )

    indicator_lines = "\n".join(
        f"  {name}: {val:.4f}" for name, val in indicators.items()
    )

    prompt = f"""Market Question: {market_question}
Current BTC Price: ${snapshot.btc_price:,.2f}
Market YES Price: {market_price:.4f} (implied probability)
Time Remaining: {time_remaining_min:.1f} minutes

=== SIGNALS (each -1.0 to +1.0) ===
{signal_lines}

=== INDICATORS ===
{indicator_lines}

=== MARKET REGIME ===
  Type: {snapshot.regime}
  Strength: {snapshot.regime_strength:.2f}

=== QUANT MODEL ===
  Score: {quant_score.score:+.4f}
  Direction: {quant_score.direction}
  Magnitude: {quant_score.magnitude:.4f}"""

    if rag_context:
        prompt += f"\n\n=== HISTORICAL CONTEXT ===\n{rag_context}"

    prompt += "\n\nAnalyze the data above and provide your probability estimate in JSON format."
    return prompt


def _parse_llm_response(text: str) -> Optional[dict]:
    """Extract JSON from LLM response, handling thinking tags and markdown."""
    # Remove thinking tags if present
    import re
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # Try to find JSON in the response
    # First try: direct JSON parse
    text = text.strip()
    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    # Second try: find JSON block in markdown
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # Third try: find any JSON-like object
    json_match = re.search(r"\{[^{}]*\"probability_up\"[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


class LLMAnalyst:
    """Manages LLM analysis using Ollama."""

    def __init__(self, session: Optional[aiohttp.ClientSession] = None):
        self.session = session
        self.url = f"{OLLAMA_URL}/api/generate"

    async def analyze(
        self,
        snapshot: MarketSnapshot,
        market_question: str,
        market_price: float,
        time_remaining_min: float,
        quant_score: SignalScore,
        rag_context: str = "",
    ) -> Optional[LLMAnalysis]:
        """Get LLM analysis for a market."""
        user_prompt = _build_user_prompt(
            snapshot, market_question, market_price,
            time_remaining_min, quant_score, rag_context,
        )

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": user_prompt,
            "system": SYSTEM_PROMPT,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 1024,
            },
        }

        try:
            if self.session is None:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        self.url, json=payload,
                        timeout=aiohttp.ClientTimeout(total=120),
                    ) as resp:
                        if resp.status != 200:
                            logger.error(f"Ollama API error: {resp.status}")
                            return None
                        result = await resp.json()
            else:
                async with self.session.post(
                    self.url, json=payload,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as resp:
                    if resp.status != 200:
                        logger.error(f"Ollama API error: {resp.status}")
                        return None
                    result = await resp.json()

            raw_text = result.get("response", "")
            parsed = _parse_llm_response(raw_text)

            if parsed is None:
                logger.warning(f"Failed to parse LLM response: {raw_text[:200]}")
                return None

            prob_up = float(parsed.get("probability_up", 0.5))
            prob_up = max(0.01, min(0.99, prob_up))

            return LLMAnalysis(
                probability_up=prob_up,
                confidence=float(parsed.get("confidence", 0.5)),
                reasoning=parsed.get("reasoning", ""),
                market_type_note=parsed.get("market_type_note", ""),
                raw_response=raw_text,
                direction="UP" if prob_up > 0.5 else "DOWN",
            )

        except Exception as e:
            logger.error(f"LLM analysis error: {e}", exc_info=True)
            return None
