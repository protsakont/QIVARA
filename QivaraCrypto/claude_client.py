"""Claude API Client — Central client with resilience, caching, and cost tracking.

Replaces: Ollama local inference
Features: Prompt caching, extended thinking, circuit breaker, rate limiting, cost tracking.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)


class ModelTier(Enum):
    HAIKU = "claude-haiku-4-5-20251001"  # Fast, cheap pre-filter
    SONNET = "claude-sonnet-4-6"          # Main analysis
    OPUS = "claude-opus-4-6"              # Deep research (batch)


# Pricing per 1M tokens (USD)
MODEL_PRICING = {
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0, "cache_read": 0.1, "cache_write": 1.25},
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "cache_read": 0.3, "cache_write": 3.75},
    "claude-opus-4-6": {"input": 5.0, "output": 25.0, "cache_read": 0.5, "cache_write": 6.25},
}


@dataclass
class ClaudeConfig:
    api_key: str
    default_model: str = ModelTier.HAIKU.value
    max_retries: int = 3
    base_timeout: float = 30.0
    thinking_budget: int = 2048
    max_output_tokens: int = 1024
    enable_caching: bool = True
    rate_limit_rpm: int = 50
    rate_limit_tpm: int = 40000
    daily_cost_limit: float = 5.0


@dataclass
class CostRecord:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    model: str = ""
    cached: bool = False


class TokenBucket:
    """Simple token bucket rate limiter for RPM."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self._requests: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.time()
            self._requests = [t for t in self._requests if now - t < 60]
            if len(self._requests) >= self.rpm:
                wait = 60 - (now - self._requests[0])
                if wait > 0:
                    logger.warning(f"Rate limit: waiting {wait:.1f}s")
                    await asyncio.sleep(wait)
            self._requests.append(time.time())


class ClaudeClient:
    """Centralized Claude API client with resilience.

    Features:
    - Prompt caching (system prompt cached, ~90% savings on input)
    - Extended thinking (controllable budget per request)
    - Exponential backoff retry (rate limit, server errors, timeouts)
    - Circuit breaker (5 consecutive failures -> 60s cooldown)
    - Rate limiting (token bucket, RPM safety margin)
    - Cost tracking per request with daily limit
    """

    def __init__(self, config: ClaudeConfig):
        self.client = anthropic.Anthropic(api_key=config.api_key)
        self.config = config
        self._circuit_open = False
        self._circuit_open_until = 0.0
        self._consecutive_failures = 0
        self._request_count = 0
        self._total_cost = 0.0
        self._daily_cost = 0.0
        self._daily_requests = 0
        self._model_request_counts: dict[str, int] = {}
        self._total_cache_hits = 0
        self._total_cache_misses = 0
        self._token_bucket = TokenBucket(rpm=config.rate_limit_rpm)

    async def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[ModelTier] = None,
        use_thinking: bool = False,
        thinking_budget: Optional[int] = None,
    ) -> dict:
        """Main entry point for Claude API calls.

        Returns dict with parsed response or {"error": ..., "fallback": True}.
        """
        # Circuit breaker check
        if self._circuit_open:
            if time.time() < self._circuit_open_until:
                logger.warning("Circuit breaker OPEN — returning fallback")
                return {"error": "circuit_open", "fallback": True}
            self._circuit_open = False
            self._consecutive_failures = 0
            logger.info("Circuit breaker CLOSED — retrying")

        # Daily cost check
        if self._daily_cost >= self.config.daily_cost_limit:
            logger.warning(
                f"Daily cost limit reached: ${self._daily_cost:.2f} >= ${self.config.daily_cost_limit:.2f}"
            )
            return {"error": "daily_cost_limit", "fallback": True}

        # Rate limit
        await self._token_bucket.acquire()

        model_value = (model or ModelTier(self.config.default_model)).value
        if isinstance(model, ModelTier):
            model_value = model.value

        # Build request params
        params = self._build_request(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model_value,
            use_thinking=use_thinking,
            thinking_budget=thinking_budget or self.config.thinking_budget,
        )

        # Execute with retry
        start_time = time.time()
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.messages.create(**params)
                latency_ms = int((time.time() - start_time) * 1000)
                result = self._parse_response(response)
                cost_record = self._track_cost(response, latency_ms)
                result["_cost_usd"] = cost_record.cost_usd
                result["_latency_ms"] = latency_ms
                result["_model"] = response.model
                result["_cached"] = cost_record.cached
                self._consecutive_failures = 0
                return result

            except anthropic.RateLimitError:
                wait = 2 ** attempt * 5
                logger.warning(f"Rate limited, retrying in {wait}s (attempt {attempt + 1})")
                await asyncio.sleep(wait)

            except anthropic.APIStatusError as e:
                if e.status_code >= 500:
                    wait = 2 ** attempt * 3
                    logger.warning(f"Server error {e.status_code}, retrying in {wait}s")
                    await asyncio.sleep(wait)
                else:
                    logger.error(f"API error {e.status_code}: {e}")
                    self._handle_failure()
                    return {"error": str(e), "fallback": True}

            except anthropic.APITimeoutError:
                wait = 2 ** attempt * 2
                logger.warning(f"Timeout, retrying in {wait}s")
                await asyncio.sleep(wait)

            except Exception as e:
                logger.error(f"Unexpected error: {e}", exc_info=True)
                self._handle_failure()
                return {"error": str(e), "fallback": True}

        self._handle_failure()
        return {"error": "max_retries_exceeded", "fallback": True}

    def _build_request(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        use_thinking: bool,
        thinking_budget: int,
    ) -> dict:
        """Build API request with optional caching and thinking."""
        system_content = [
            {
                "type": "text",
                "text": system_prompt,
            }
        ]

        # Add cache control for caching
        if self.config.enable_caching:
            system_content[0]["cache_control"] = {"type": "ephemeral"}

        params = {
            "model": model,
            "max_tokens": self.config.max_output_tokens,
            "system": system_content,
            "messages": [{"role": "user", "content": user_prompt}],
        }

        # Extended thinking (only for Sonnet/Opus, requires max_tokens adjustment)
        if use_thinking and "haiku" not in model:
            params["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget,
            }
            # Thinking output counts toward max_tokens; ensure enough room
            params["max_tokens"] = thinking_budget + self.config.max_output_tokens

        return params

    def _parse_response(self, response) -> dict:
        """Extract text and thinking content from response."""
        text_content = ""
        thinking_content = ""

        for block in response.content:
            if block.type == "thinking":
                thinking_content = block.thinking
            elif block.type == "text":
                text_content = block.text

        # Parse JSON from text
        try:
            clean = text_content.strip()
            if clean.startswith("```"):
                clean = clean.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            result = json.loads(clean)
        except (json.JSONDecodeError, IndexError):
            # Try regex fallback
            import re
            json_match = re.search(r"\{[^{}]*\"probability_up\"[^{}]*\}", text_content, re.DOTALL)
            if json_match:
                try:
                    result = json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    result = {"error": "json_parse_failed", "raw": text_content[:500]}
            else:
                result = {"error": "json_parse_failed", "raw": text_content[:500]}

        result["_thinking"] = thinking_content
        return result

    def _track_cost(self, response, latency_ms: int) -> CostRecord:
        """Track API cost per request."""
        usage = response.usage
        model = response.model

        # Find matching pricing
        pricing = MODEL_PRICING.get("claude-sonnet-4-6")  # default
        for key in MODEL_PRICING:
            if key in model:
                pricing = MODEL_PRICING[key]
                break

        input_cost = (usage.input_tokens / 1_000_000) * pricing["input"]
        output_cost = (usage.output_tokens / 1_000_000) * pricing["output"]

        cache_read_tokens = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_write_tokens = getattr(usage, "cache_creation_input_tokens", 0) or 0
        cached = cache_read_tokens > 0

        # Adjust for cache pricing
        cache_read_cost = (cache_read_tokens / 1_000_000) * pricing["cache_read"]
        cache_write_cost = (cache_write_tokens / 1_000_000) * pricing["cache_write"]

        # Cache read tokens are charged at reduced rate, not full input rate
        base_input_tokens = usage.input_tokens - cache_read_tokens - cache_write_tokens
        adjusted_input_cost = (max(0, base_input_tokens) / 1_000_000) * pricing["input"]

        total = adjusted_input_cost + cache_read_cost + cache_write_cost + output_cost

        self._total_cost += total
        self._daily_cost += total
        self._request_count += 1
        self._daily_requests += 1

        # Track per-model counts
        model_key = "unknown"
        for key in MODEL_PRICING:
            if key in model:
                model_key = key
                break
        self._model_request_counts[model_key] = self._model_request_counts.get(model_key, 0) + 1

        if cached:
            self._total_cache_hits += 1
        else:
            self._total_cache_misses += 1

        record = CostRecord(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cost_usd=round(total, 6),
            latency_ms=latency_ms,
            model=model,
            cached=cached,
        )

        logger.debug(
            f"Claude API: {model} | {usage.input_tokens}in/{usage.output_tokens}out | "
            f"cache={cache_read_tokens}r/{cache_write_tokens}w | "
            f"${total:.4f} | {latency_ms}ms"
        )

        return record

    def _handle_failure(self):
        """Circuit breaker logic."""
        self._consecutive_failures += 1
        if self._consecutive_failures >= 5:
            self._circuit_open = True
            self._circuit_open_until = time.time() + 60
            logger.error("Circuit breaker OPENED — 5 consecutive failures, 60s cooldown")

    def reset_daily_cost(self):
        """Call at midnight to reset daily counters."""
        self._daily_cost = 0.0
        self._daily_requests = 0
        self._model_request_counts.clear()
        self._total_cache_hits = 0
        self._total_cache_misses = 0
        logger.info("Daily cost counters reset")

    def get_stats(self) -> dict:
        """Get client statistics for monitoring."""
        total_cache = self._total_cache_hits + self._total_cache_misses
        cache_hit_rate = self._total_cache_hits / total_cache if total_cache > 0 else 0

        return {
            "total_requests": self._request_count,
            "daily_requests": self._daily_requests,
            "total_cost_usd": round(self._total_cost, 4),
            "daily_cost_usd": round(self._daily_cost, 4),
            "daily_cost_limit_usd": self.config.daily_cost_limit,
            "circuit_open": self._circuit_open,
            "consecutive_failures": self._consecutive_failures,
            "model_requests": dict(self._model_request_counts),
            "cache_hit_rate": round(cache_hit_rate, 2),
        }

    @property
    def is_available(self) -> bool:
        """Check if the client is available (not circuit-broken, not cost-limited)."""
        if self._circuit_open and time.time() < self._circuit_open_until:
            return False
        if self._daily_cost >= self.config.daily_cost_limit:
            return False
        return True
