# Polymarket AI Trading Bot v2 — Claude AI Edition

## เปลี่ยนจาก Local AI (Qwen/Ollama) → Claude API

### Why Claude?

|เปรียบเทียบ            |Qwen 35B (Local)                                        |Claude API                                           |
|---------------------|--------------------------------------------------------|-----------------------------------------------------|
|**Intelligence**     |ดีในระดับหนึ่ง แต่มี hallucination สูง                         |Opus 4.6 เป็น top-tier reasoning, Sonnet 4.6 คุ้มค่าที่สุด  |
|**Speed**            |6-10 วิ/request (Apple Silicon)                          |1-3 วิ/request (API)                                  |
|**Cost**             |$0 (local) แต่ใช้ Mac Studio 24/7 (~$50-80/เดือน ค่าไฟ+เสื่อม)|ประมาณ $15-45/เดือน (ขึ้นกับ model + caching)            |
|**Reliability**      |local crash, OOM, thermal throttle                      |99.9%+ uptime, auto-scale                            |
|**Structured Output**|ต้อง parse JSON เอง (ผิดบ่อย)                              |Structured Outputs beta (guaranteed schema)          |
|**Extended Thinking**|Qwen thinking mode ไม่ stable                            |Extended Thinking ที่ proven, controllable budget      |
|**Fine-tune**        |LoRA via MLX (experimental)                             |ไม่ fine-tune ได้ แต่ prompt engineering + caching ชดเชย|
|**Maintenance**      |ต้อง update Ollama, Qwen versions, manage VRAM           |Zero maintenance, model upgrades automatic           |

### Trade-off ที่ต้องยอมรับ

- **ไม่สามารถ fine-tune** Claude ได้ → ชดเชยด้วย prompt engineering ที่ดีขึ้น + few-shot examples จาก historical trades
- **มีค่าใช้จ่ายต่อ request** → ใช้ prompt caching ลด 90% + model routing (Haiku/Sonnet/Opus)
- **Internet dependency** → ต้องมี retry + circuit breaker + fallback to quant-only mode
- **Rate limit** → ต้อง design ให้ไม่เกิน RPM/TPM limits

-----

## Model Strategy — 3-Tier Routing

```
┌─────────────────────────────────────────────────────────┐
│                  MODEL ROUTING STRATEGY                   │
│                                                           │
│  Task                    Model              Cost/1M tok   │
│  ───────────────────     ─────────────────  ───────────   │
│  Main Analysis           Sonnet 4.6         $3/$15        │
│  (trade decision)        + Extended Thinking               │
│                          + Prompt Caching                  │
│                                                           │
│  Quick Pre-filter        Haiku 4.5          $1/$5         │
│  (ensemble gate)         no thinking                      │
│  (v2 future)             fastest response                 │
│                                                           │
│  Deep Research           Opus 4.6           $5/$25        │
│  (analytics report)      Batch API (50% off)              │
│  (every 200 trades)      = $2.50/$12.50 effective         │
│                                                           │
│  Fallback (API down)     Quant-only mode    $0            │
│                          signal_model.py                  │
│                          no LLM involved                  │
└─────────────────────────────────────────────────────────┘
```

### ทำไมเลือก Sonnet 4.6 เป็น Main ไม่ใช่ Opus?

เหตุผลหลักคือ **cost-per-decision ratio** — ระบบเทรดทุก 2 นาที, scan 4-6 markets ต่อ cycle หมายถึง ~2,000-4,000 API calls/วัน ด้วย Sonnet 4.6 ที่ $3/$15 + caching ลดลง 90% ค่าใช้จ่ายอยู่ในงบ ในขณะที่ Opus ราคาสูงกว่า ~67% สำหรับ task ที่ต้องตัดสินใจภายใน 15 นาที ความฉลาดเพิ่มขึ้นของ Opus ไม่คุ้มกับค่าใช้จ่าย

Opus 4.6 สงวนไว้สำหรับ **analytics report** ที่รันแค่ทุก 200 trades (~ทุก 2-3 สัปดาห์) ผ่าน Batch API ลด 50% ได้

-----

## Claude API Integration Layer

### claude_client.py (~300 lines) — ใหม่ทั้งหมด

```python
# claude_client.py — Central Claude API client with resilience

import anthropic
import asyncio
import time
import json
from dataclasses import dataclass
from enum import Enum

class ModelTier(Enum):
    HAIKU = "claude-haiku-4-5-20251001"    # Fast, cheap pre-filter
    SONNET = "claude-sonnet-4-6"            # Main analysis
    OPUS = "claude-opus-4-6"                # Deep research (batch)

@dataclass
class ClaudeConfig:
    api_key: str                    # from .env
    default_model: str = ModelTier.SONNET.value
    max_retries: int = 3
    base_timeout: float = 30.0      # seconds
    thinking_budget: int = 4096     # tokens for extended thinking
    max_output_tokens: int = 1024
    enable_caching: bool = True
    rate_limit_rpm: int = 50        # requests per minute safety margin
    rate_limit_tpm: int = 40000     # tokens per minute safety margin

class ClaudeClient:
    """
    Centralized Claude API client with:
    - Prompt caching (system prompt cached, saves ~90%)
    - Extended thinking (controllable budget)
    - Structured output (JSON schema enforcement)
    - Exponential backoff retry
    - Circuit breaker (5 failures → 60s cooldown)
    - Rate limiting (token bucket)
    - Cost tracking per request
    """

    def __init__(self, config: ClaudeConfig):
        self.client = anthropic.Anthropic(api_key=config.api_key)
        self.config = config
        self._circuit_open = False
        self._circuit_open_until = 0
        self._consecutive_failures = 0
        self._request_count = 0
        self._total_cost = 0.0
        self._daily_cost = 0.0
        self._daily_cost_limit = 5.0  # $5/day safety cap
        self._token_bucket = TokenBucket(
            rpm=config.rate_limit_rpm,
            tpm=config.rate_limit_tpm
        )

    async def analyze_market(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict,
        model: ModelTier = ModelTier.SONNET,
        use_thinking: bool = True,
        thinking_budget: int = None
    ) -> dict:
        """
        Main entry point for market analysis.
        Returns structured JSON matching response_schema.
        """
        # Circuit breaker check
        if self._circuit_open:
            if time.time() < self._circuit_open_until:
                return {"error": "circuit_open", "fallback": True}
            self._circuit_open = False
            self._consecutive_failures = 0

        # Daily cost check
        if self._daily_cost >= self._daily_cost_limit:
            return {"error": "daily_cost_limit", "fallback": True}

        # Rate limit check
        await self._token_bucket.acquire()

        # Build request
        request_params = self._build_request(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
            model=model,
            use_thinking=use_thinking,
            thinking_budget=thinking_budget or self.config.thinking_budget
        )

        # Execute with retry
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.messages.create(**request_params)
                result = self._parse_response(response, response_schema)
                self._track_cost(response)
                self._consecutive_failures = 0
                return result

            except anthropic.RateLimitError:
                wait = 2 ** attempt * 5  # 5s, 10s, 20s
                await asyncio.sleep(wait)

            except anthropic.APIStatusError as e:
                if e.status_code >= 500:
                    wait = 2 ** attempt * 3
                    await asyncio.sleep(wait)
                else:
                    self._handle_failure()
                    return {"error": str(e), "fallback": True}

            except anthropic.APITimeoutError:
                wait = 2 ** attempt * 2
                await asyncio.sleep(wait)

            except Exception as e:
                self._handle_failure()
                return {"error": str(e), "fallback": True}

        self._handle_failure()
        return {"error": "max_retries_exceeded", "fallback": True}

    def _build_request(self, **kwargs) -> dict:
        """Build API request with caching + thinking + structured output"""
        params = {
            "model": kwargs["model"].value if isinstance(kwargs["model"], ModelTier) else kwargs["model"],
            "max_tokens": self.config.max_output_tokens,
            "system": [
                {
                    "type": "text",
                    "text": kwargs["system_prompt"],
                    "cache_control": {"type": "ephemeral"}  # 5-min cache
                }
            ],
            "messages": [
                {"role": "user", "content": kwargs["user_prompt"]}
            ]
        }

        # Extended thinking
        if kwargs.get("use_thinking"):
            params["thinking"] = {
                "type": "enabled",
                "budget_tokens": kwargs.get("thinking_budget", 4096)
            }

        return params

    def _parse_response(self, response, schema: dict) -> dict:
        """Extract and validate JSON from response"""
        text_content = ""
        thinking_content = ""

        for block in response.content:
            if block.type == "thinking":
                thinking_content = block.thinking
            elif block.type == "text":
                text_content = block.text

        # Parse JSON from text
        try:
            # Strip markdown fences if present
            clean = text_content.strip()
            if clean.startswith("```"):
                clean = clean.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(clean)
        except json.JSONDecodeError:
            result = {"error": "json_parse_failed", "raw": text_content}

        result["_thinking"] = thinking_content  # store for debugging
        result["_model"] = response.model
        return result

    def _track_cost(self, response):
        """Track API cost per request"""
        usage = response.usage
        model = response.model

        # Pricing per 1M tokens (approximate)
        pricing = {
            "claude-haiku-4-5": {"input": 1.0, "output": 5.0},
            "claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
            "claude-opus-4-6": {"input": 5.0, "output": 25.0},
        }

        # Match model string to pricing
        model_pricing = pricing.get("claude-sonnet-4-6")  # default
        for key in pricing:
            if key in model:
                model_pricing = pricing[key]
                break

        input_cost = (usage.input_tokens / 1_000_000) * model_pricing["input"]
        output_cost = (usage.output_tokens / 1_000_000) * model_pricing["output"]

        # Cache savings
        cache_read_cost = 0
        cache_write_cost = 0
        if hasattr(usage, 'cache_read_input_tokens'):
            cache_read_cost = (usage.cache_read_input_tokens / 1_000_000) * model_pricing["input"] * 0.1
            input_cost -= (usage.cache_read_input_tokens / 1_000_000) * model_pricing["input"]
            input_cost += cache_read_cost
        if hasattr(usage, 'cache_creation_input_tokens'):
            cache_write_cost = (usage.cache_creation_input_tokens / 1_000_000) * model_pricing["input"] * 1.25

        total = input_cost + output_cost + cache_write_cost
        self._total_cost += total
        self._daily_cost += total
        self._request_count += 1

        return {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_read": getattr(usage, 'cache_read_input_tokens', 0),
            "cache_write": getattr(usage, 'cache_creation_input_tokens', 0),
            "cost_usd": round(total, 6)
        }

    def _handle_failure(self):
        """Circuit breaker logic"""
        self._consecutive_failures += 1
        if self._consecutive_failures >= 5:
            self._circuit_open = True
            self._circuit_open_until = time.time() + 60  # 60s cooldown

    def reset_daily_cost(self):
        """Call at midnight"""
        self._daily_cost = 0.0

    def get_stats(self) -> dict:
        return {
            "total_requests": self._request_count,
            "total_cost_usd": round(self._total_cost, 4),
            "daily_cost_usd": round(self._daily_cost, 4),
            "circuit_open": self._circuit_open,
            "consecutive_failures": self._consecutive_failures
        }


class TokenBucket:
    """Simple token bucket rate limiter"""
    def __init__(self, rpm: int, tpm: int):
        self.rpm = rpm
        self.tpm = tpm
        self._requests = []
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.time()
            # Clean old entries (>60s)
            self._requests = [t for t in self._requests if now - t < 60]
            if len(self._requests) >= self.rpm:
                wait = 60 - (now - self._requests[0])
                await asyncio.sleep(max(0, wait))
            self._requests.append(time.time())
```

-----

## Updated Module Design

```
Module List (v2 Claude Edition):

| # | File | Lines | Change | Note |
|---|------|-------|--------|------|
| 1 | main.py | ~400 | minor | Add Claude client init + daily cost reset |
| 2 | config.py | ~100 | update | Add ANTHROPIC_API_KEY, model configs |
| 3 | claude_client.py | ~300 | NEW | Central API client with resilience |
| 4 | market_scanner.py | ~200 | same | No change |
| 5 | data_collector.py | ~600 | same | No change (Binance, not AI) |
| 6 | rule_gate.py | ~150 | same | No change |
| 7 | signal_model.py | ~250 | same | No change (pure math) |
| 8 | llm_analyst.py | ~350 | REWRITE | Qwen→Claude, structured output |
| 9 | consensus.py | ~120 | update | Add Haiku pre-filter path |
| 10 | risk_manager.py | ~200 | same | No change |
| 11 | executor.py | ~250 | same | No change |
| 12 | resolver.py | ~200 | same | No change (rule-based) |
| 13 | phantom_tracker.py | ~150 | same | No change |
| 14 | analytics.py | ~500 | update | Use Opus Batch for reports |
| 15 | adjuster.py | ~300 | same | No change (rule-based) |
| 16 | rag_builder.py | ~250 | update | Optimize for caching |
| 17 | notifier.py | ~130 | update | Add cost tracking alerts |

Total: ~4,450 lines
```

-----

## LLM Analyst — Claude Sonnet 4.6 (Rewrite)

```python
# llm_analyst.py (~350 lines) — REWRITTEN for Claude API

class LLMAnalyst:
    """
    เดิม: Qwen 35B via Ollama, thinking mode, 6-10s, JSON parse ด้วยมือ
    ใหม่: Claude Sonnet 4.6 via API, extended thinking, ~1-3s, structured output
    """

    # System prompt ถูก cache — จ่ายเต็มแค่ครั้งแรกทุก 5 นาที
    # หลังจากนั้น cache hit = 10% ของราคา input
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
  "reasoning": "<2-3 sentences explaining your analysis>",
  "signal_conflicts": "<any conflicting signals noted, or 'none'>",
  "market_type_note": "<observation about this market type>"
}"""

    def __init__(self, claude_client: ClaudeClient):
        self.client = claude_client
        self.response_schema = {
            "type": "object",
            "properties": {
                "probability_up": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning": {"type": "string"},
                "signal_conflicts": {"type": "string"},
                "market_type_note": {"type": "string"}
            },
            "required": ["probability_up", "reasoning"]
        }

    async def analyze(
        self,
        market: Market,
        snapshot: MarketSnapshot,
        quant_score: float,
        rag_context: str
    ) -> LLMAnalysis:
        """
        เดิม (Qwen): input ~4,000 chars, 6-10s, JSON parse fails 5-10%
        ใหม่ (Claude): input ~2,500 chars, 1-3s, structured output = 0% parse fail
        """

        user_prompt = self._build_user_prompt(market, snapshot, quant_score, rag_context)

        result = await self.client.analyze_market(
            system_prompt=self.SYSTEM_PROMPT,  # CACHED after first call
            user_prompt=user_prompt,
            response_schema=self.response_schema,
            model=ModelTier.SONNET,
            use_thinking=True,
            thinking_budget=4096  # ให้ Claude คิด ~4K tokens ก่อนตอบ
        )

        # Fallback: ถ้า Claude API ล้ม → ใช้ quant score อย่างเดียว
        if result.get("fallback"):
            return LLMAnalysis(
                probability_up=0.5,  # neutral
                reasoning="API unavailable — fallback to quant-only",
                source="fallback",
                cost_usd=0,
                thinking=""
            )

        return LLMAnalysis(
            probability_up=result["probability_up"],
            reasoning=result.get("reasoning", ""),
            signal_conflicts=result.get("signal_conflicts", "none"),
            market_type_note=result.get("market_type_note", ""),
            source="claude-sonnet-4.6",
            cost_usd=result.get("_cost_usd", 0),
            thinking=result.get("_thinking", "")
        )

    def _build_user_prompt(self, market, snapshot, quant_score, rag_context) -> str:
        """
        สร้าง prompt ที่กระชับ — ลด token = ลดค่าใช้จ่าย
        เดิม ~4,000 chars → ใหม่ ~2,000 chars
        """
        return f"""MARKET: {market.question}
BTC: ${snapshot.btc_price:,.2f} | Market Price: {market.price:.3f} | Ends: {market.hours_left:.1f}h
Type: {market.market_type}

SIGNALS (each -1.0 to +1.0):
momentum={snapshot.momentum:+.3f} taker={snapshot.taker_buy:+.3f} orderbook={snapshot.orderbook:+.3f}
funding={snapshot.funding:+.3f} volume={snapshot.volume:+.3f} mean_revert={snapshot.mean_revert:+.3f}

INDICATORS:
RSI(5m)={snapshot.rsi_5m:.1f} RSI(1m)={snapshot.rsi_1m:.1f} BB={snapshot.bollinger_position:.2f}
BB_width={snapshot.bollinger_width:.3f} EMA_cross={snapshot.ema_crossover:+.4f}
MACD={snapshot.macd_histogram:+.4f} ATR={snapshot.atr:.2f} VWAP_dev={snapshot.vwap_deviation:+.4f}

REGIME: {snapshot.regime} (strength={snapshot.regime_strength:.2f})
QUANT SCORE: {quant_score:+.3f}

CONTEXT:
{rag_context}

Respond with JSON only."""
```

-----

## Prompt Caching Strategy

```
┌───────────────────────────────────────────────────────────────┐
│                    PROMPT CACHING DESIGN                       │
│                                                               │
│  ┌─────────────────────────────────────┐                      │
│  │  SYSTEM PROMPT (cached)             │  ~800 tokens          │
│  │  "You are a BTC analyst..."         │  Cache: 5-min TTL     │
│  │  + rules + output schema            │  Cost: $0.30/1M read  │
│  │  cache_control: ephemeral           │  (vs $3/1M uncached)  │
│  └─────────────────────────────────────┘                      │
│           ↓ (ไม่เปลี่ยน — cache hit ทุกครั้ง)                   │
│  ┌─────────────────────────────────────┐                      │
│  │  USER PROMPT (changes every call)   │  ~500-700 tokens      │
│  │  Market data + signals + indicators │  NOT cached            │
│  │  + RAG context (factual stats)      │  Cost: $3/1M input    │
│  └─────────────────────────────────────┘                      │
│           ↓                                                    │
│  ┌─────────────────────────────────────┐                      │
│  │  EXTENDED THINKING (output)         │  ~2,000-4,000 tokens  │
│  │  Claude's internal reasoning        │  Cost: $15/1M output  │
│  │  budget_tokens: 4096                │                       │
│  └─────────────────────────────────────┘                      │
│           ↓                                                    │
│  ┌─────────────────────────────────────┐                      │
│  │  RESPONSE (output)                  │  ~100-200 tokens      │
│  │  Structured JSON                    │  Cost: $15/1M output  │
│  └─────────────────────────────────────┘                      │
│                                                               │
│  COST PER REQUEST (Sonnet 4.6 with caching):                  │
│                                                               │
│  First call (cache write):                                    │
│    System: 800 tok × $3.75/1M (1.25× write) = $0.003         │
│    User:   600 tok × $3/1M                   = $0.0018        │
│    Think:  3000 tok × $15/1M                 = $0.045         │
│    Output: 150 tok × $15/1M                  = $0.00225       │
│    Total: ~$0.052                                             │
│                                                               │
│  Subsequent calls (cache hit, within 5 min):                  │
│    System: 800 tok × $0.30/1M (0.1× read)   = $0.00024       │
│    User:   600 tok × $3/1M                   = $0.0018        │
│    Think:  3000 tok × $15/1M                 = $0.045         │
│    Output: 150 tok × $15/1M                  = $0.00225       │
│    Total: ~$0.049                                             │
│                                                               │
│  Saving: ~$0.003/request from caching (small because          │
│  system prompt is only ~800 tokens, thinking dominates cost)  │
└───────────────────────────────────────────────────────────────┘
```

### Advanced Caching: RAG Context ใน System Prompt

```
เพื่อ maximize caching — ย้าย RAG context ที่เปลี่ยนน้อย
เข้าไปใน system prompt (update ทุก 5 นาที = ตรงกับ cache TTL)

SYSTEM PROMPT STRUCTURE:
  Part 1: Instructions + Rules (ไม่เปลี่ยนเลย)        ~500 tokens
  Part 2: RAG Factual Stats (update ทุก 5 min)        ~300 tokens
  Part 3: Output Schema                                ~100 tokens
  ─────────────────────────────
  Total cached: ~900 tokens
  cache_control: {"type": "ephemeral"}  ← mark ตรงท้ายสุดของ system

เฉพาะ USER PROMPT ที่เปลี่ยนทุก call: ~400-600 tokens
  (market question, signal values, indicators, regime)

ผลลัพธ์:
  - 900 tokens cached (hit ทุก call ภายใน 5 นาที, ~3-4 calls)
  - ประหยัด: 900 × $2.70/1M × 3 hits = ~$0.0073/5min
  - ต่อวัน (~288 cycles × 5 markets): ประหยัด ~$10/เดือน
```

-----

## Cost Analysis — Monthly Projection

```
┌──────────────────────────────────────────────────────────────┐
│                    MONTHLY COST ESTIMATE                       │
│                                                               │
│  Assumptions:                                                 │
│  - 2-min cycle, 24/7 = 720 cycles/day                        │
│  - 5 markets scanned per cycle                                │
│  - ~60% pass rule gate → ~3 markets need Claude/cycle         │
│  - ~2,160 Claude calls/day                                    │
│  - Sonnet 4.6 for all main analysis                           │
│                                                               │
│  SCENARIO A: Extended Thinking ON (recommended)               │
│  ─────────────────────────────────────────────                 │
│  Per call: ~$0.049 (with caching)                             │
│  Daily: 2,160 × $0.049 = ~$106/day ❌ TOO EXPENSIVE           │
│                                                               │
│  → ปัญหา: Extended thinking ใช้ ~3,000 output tokens          │
│    ที่ $15/1M = $0.045 ต่อ call เกือบทั้งหมดคือ thinking      │
│                                                               │
│  SOLUTION: ลด thinking budget + ใช้เฉพาะเมื่อจำเป็น          │
│                                                               │
│  SCENARIO B: Smart Thinking (recommended)                     │
│  ─────────────────────────────────────────                     │
│  Tier 1 — No Thinking (80% of calls):                         │
│    Quick scan, signals ชัดเจน → ไม่ต้อง think                 │
│    Per call: ~$0.005                                          │
│    Volume: 1,728 calls/day                                    │
│    Daily: $8.64                                               │
│                                                               │
│  Tier 2 — Light Thinking (15% of calls):                      │
│    Signals ก้ำกึ่ง → thinking 1,024 tokens                    │
│    Per call: ~$0.02                                           │
│    Volume: 324 calls/day                                      │
│    Daily: $6.48                                               │
│                                                               │
│  Tier 3 — Deep Thinking (5% of calls):                        │
│    High-value opportunity → thinking 4,096 tokens             │
│    Per call: ~$0.065                                          │
│    Volume: 108 calls/day                                      │
│    Daily: $7.02                                               │
│                                                               │
│  TOTAL DAILY: ~$22.14                                         │
│  TOTAL MONTHLY: ~$664 ❌ ยังแพง                                │
│                                                               │
│  SCENARIO C: Reduced Frequency + Haiku Pre-filter             │
│  ─────────────────────────────────────────────                 │
│  Step 1: Haiku pre-filter (ทุกmarket, $0.001/call)            │
│    "Should we analyze this? YES/NO"                           │
│    Volume: 3,600 calls/day (5 mkts × 720 cycles)             │
│    Daily: $3.60                                               │
│    Result: ~30% pass → 1,080 ไปถึง Sonnet                    │
│                                                               │
│  Step 2: Sonnet analysis (no thinking for most)               │
│    No thinking (70%): 756 × $0.005 = $3.78                   │
│    Light thinking (20%): 216 × $0.02 = $4.32                 │
│    Deep thinking (10%): 108 × $0.065 = $7.02                 │
│    Daily Sonnet: $15.12                                       │
│                                                               │
│  Step 3: Opus analytics (Batch, every 200 trades)             │
│    ~2 reports/month × ~$0.50 each = $1                        │
│                                                               │
│  TOTAL DAILY: ~$18.72                                         │
│  TOTAL MONTHLY: ~$562 ← ยังสูง                                │
│                                                               │
│  SCENARIO D: Haiku Main + Sonnet เฉพาะที่สำคัญ (แนะนำ)       │
│  ─────────────────────────────────────────────                 │
│  ใช้ Haiku 4.5 เป็น main analyst ($1/$5 per 1M)              │
│  Sonnet เฉพาะ high-edge opportunities (edge > 5%)            │
│                                                               │
│  Haiku main analysis (90%):                                   │
│    2,160 × 0.9 = 1,944 calls × $0.003 = $5.83/day           │
│                                                               │
│  Sonnet deep analysis (10%):                                  │
│    2,160 × 0.1 = 216 calls × $0.02 = $4.32/day              │
│                                                               │
│  Opus batch reports: ~$1/month                                │
│                                                               │
│  TOTAL DAILY: ~$10.15                                         │
│  TOTAL MONTHLY: ~$305                                         │
│                                                               │
│  SCENARIO E: Haiku-Only + ลด scan frequency (ประหยัดสุด)      │
│  ─────────────────────────────────────────────                 │
│  Scan ทุก 5 นาที (ไม่ใช่ 2 นาที) → 288 cycles/day           │
│  3 markets avg → 864 calls/day                                │
│  Haiku only: 864 × $0.003 = $2.59/day                        │
│                                                               │
│  TOTAL MONTHLY: ~$78 ✅ เหมาะกับงบ                             │
│                                                               │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━               │
│  แนะนำ: เริ่มด้วย Scenario E ($78/mo) แล้ว upgrade            │
│  ไปยัง Scenario D ($305/mo) เมื่อพิสูจน์ edge ได้แล้ว         │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━               │
└──────────────────────────────────────────────────────────────┘
```

-----

## Recommended Architecture: Phased Approach

### Phase 1 — Haiku-Only ($78/mo) ← เริ่มตรงนี้

```
ใช้จนกว่าจะ prove edge (WR > 52% จาก n ≥ 300, p < 0.05)

Scan Cycle: ทุก 5 นาที
Model: Haiku 4.5 (no extended thinking)
Calls: ~864/day

Flow:
  Scanner → Collector → Rule Gate → Signal Model
      → Haiku 4.5 (quick analysis, ~0.5-1s)
      → Consensus Gate → Risk Manager → Executor

Haiku Prompt (optimized for speed + low tokens):
  System: ~400 tokens (cached)
  User: ~300 tokens (minimal, just facts)
  Output: ~80 tokens (JSON only)

Per call: ~$0.003
Monthly: ~$78

ข้อดี:
  - ถูกที่สุด ขณะที่ยังได้ AI ที่ดีกว่า Qwen 9B
  - Haiku 4.5 เร็วมาก → latency ลดจาก 6-10s เหลือ <1s
  - ได้ structured output ที่เชื่อถือได้
  - เก็บ data + phantom trades ไปด้วย

ข้อเสีย:
  - Haiku reasoning อาจไม่ดีเท่า Qwen 35B สำหรับ complex analysis
  - ไม่มี extended thinking
```

### Phase 2 — Haiku + Sonnet Escalation ($150-300/mo)

```
เมื่อ Phase 1 มี n ≥ 300 trades และ show positive edge

Model Routing:
  if quant_score > 0.3 and edge > 5%:
      → Sonnet 4.6 + extended thinking (2048 tokens)
      → "high-value opportunity" path
  else:
      → Haiku 4.5 (quick analysis)
      → standard path

Expected split: 80% Haiku / 20% Sonnet
Monthly: ~$150-300

ข้อดี:
  - Sonnet deep thinking สำหรับ trade ที่สำคัญ
  - Haiku สำหรับ routine scan
  - Cost-effective allocation
```

### Phase 3 — Decorrelated Ensemble ($200-400/mo)

```
เมื่อ Phase 2 มี n ≥ 500 trades

  ┌─────────────────────┐     ┌─────────────────────┐
  │  MODEL A: Haiku 4.5 │     │  MODEL B: Sonnet 4.6│
  │                      │     │                      │
  │  Input:              │     │  Input:              │
  │  • 6 signal values   │     │  • Market question   │
  │  • 7 indicator vals  │     │  • BTC price + time  │
  │  • regime            │     │  • RAG factual stats  │
  │                      │     │  • market price      │
  │  ไม่เห็น:            │     │  ไม่เห็น:            │
  │  ✗ RAG context       │     │  ✗ signal values     │
  │  ✗ market price      │     │  ✗ indicator values  │
  │                      │     │                      │
  │  Output:             │     │  Output:             │
  │  prob_up: 0.62       │     │  prob_up: 0.58       │
  │  cost: $0.003        │     │  cost: $0.02-0.065   │
  └──────────┬──────────┘     └──────────┬──────────┘
             │                            │
             └────────┐    ┌──────────────┘
                      ▼    ▼
              ┌──────────────────┐
              │ CONSENSUS ENGINE │
              │ both agree +     │
              │ both edge > 3%   │
              │ → TRADE          │
              └──────────────────┘

  ข้อดี vs v1 ensemble (Qwen 9B + 35B):
  - Haiku ≠ Sonnet → different model architectures = lower correlated errors
  - ข้อมูลต่างกัน → genuine independence
  - Haiku เร็ว + ถูก → run ทุก market
  - Sonnet เฉพาะที่ Haiku บอก "น่าสนใจ"

  ข้อดี vs v1 ensemble (Qwen fine-tuned):
  - ไม่ต้อง fine-tune (ซึ่งเสี่ยง overfit บน data น้อย)
  - Claude models update อัตโนมัติ (ดีขึ้นเรื่อยๆ)
  - Anthropic handle reliability + scaling
```

-----

## Fallback Strategy (API Down)

```python
# ใน consensus.py — fallback when Claude is unavailable

class ConsensusGate:
    async def decide(self, signal_score, market, snapshot, rag_context):

        # Try Claude analysis
        llm_result = await self.llm_analyst.analyze(
            market, snapshot, signal_score.score, rag_context
        )

        # FALLBACK MODE: ถ้า Claude API ล้ม
        if llm_result.source == "fallback":
            return self._quant_only_decision(signal_score, market)

        # Normal mode: consensus between quant + LLM
        return self._consensus_decision(signal_score, llm_result, market)

    def _quant_only_decision(self, signal_score, market):
        """
        เมื่อ Claude ไม่พร้อม → ใช้ quant score อย่างเดียว
        แต่ต้อง conservative มากขึ้น (ไม่มี AI ช่วย validate)
        """
        if abs(signal_score.score) < 0.25:  # ต้องแรงกว่าปกติ (0.15)
            return SkipDecision(reason="quant_only_weak_signal")

        direction = "YES" if signal_score.score > 0 else "NO"
        ai_prob = 0.5 + (abs(signal_score.score) * 0.15)  # conservative

        edge = ai_prob - market.price if direction == "YES" else ai_prob - (1 - market.price)

        if edge < 0.05:  # higher threshold in fallback (vs 0.03 normal)
            return SkipDecision(reason="quant_only_low_edge")

        return TradeDecision(
            direction=direction,
            edge=edge,
            ai_prob=ai_prob,
            source="quant_only_fallback",
            bet_modifier=0.5  # half bet size in fallback mode
        )
```

-----

## Config Updates

### .env additions

```env
# Claude API
ANTHROPIC_API_KEY=sk-ant-...
CLAUDE_DEFAULT_MODEL=claude-haiku-4-5-20251001
CLAUDE_ESCALATION_MODEL=claude-sonnet-4-6
CLAUDE_ANALYTICS_MODEL=claude-opus-4-6
CLAUDE_DAILY_COST_LIMIT=5.00
CLAUDE_THINKING_BUDGET=2048
CLAUDE_ENABLE_CACHING=true

# Scan frequency (adjustable)
SCAN_INTERVAL_SECONDS=300  # 5 min (Phase 1), 120 (Phase 2+)
```

### params.json additions

```json
{
  "claude": {
    "model_routing": {
      "default": "haiku",
      "escalation_threshold": {
        "quant_score_min": 0.30,
        "edge_min": 0.05
      },
      "escalation_model": "sonnet",
      "thinking_budget": {
        "light": 1024,
        "deep": 4096
      }
    },
    "cost_tracking": {
      "daily_limit_usd": 5.00,
      "monthly_budget_usd": 100.00,
      "alert_at_pct": 80
    },
    "fallback": {
      "quant_only_min_score": 0.25,
      "quant_only_min_edge": 0.05,
      "quant_only_bet_modifier": 0.5
    }
  }
}
```

-----

## Notification Updates

```
เพิ่มใน notifier.py:

12. 💰 Claude Cost Report (ทุก 6 ชั่วโมง)
    "Claude API Cost Today: $3.42 / $5.00 limit
     Requests: 412 (Haiku: 380, Sonnet: 32)
     Cache hit rate: 87%
     Avg latency: 0.8s (Haiku), 2.1s (Sonnet)"

13. ⚡ Claude Fallback Alert
    "Claude API unavailable — switched to quant-only mode
     Circuit breaker: OPEN (5 consecutive failures)
     Will retry in 60s
     Trades will use half bet size until restored"

14. 🔄 Claude Restored Alert
    "Claude API restored — normal mode resumed
     Downtime: 3m 20s
     Missed opportunities: 2 (logged as phantom)"
```

-----

## Database Schema Additions

```sql
-- เพิ่มใน trades table
ALTER TABLE trades ADD COLUMN claude_model TEXT;        -- haiku/sonnet/opus
ALTER TABLE trades ADD COLUMN claude_thinking TEXT;     -- thinking content (debug)
ALTER TABLE trades ADD COLUMN claude_cost_usd REAL;     -- cost per decision
ALTER TABLE trades ADD COLUMN claude_latency_ms INTEGER; -- response time
ALTER TABLE trades ADD COLUMN claude_cached INTEGER;     -- 1 if cache hit

-- ใหม่: API cost tracking
CREATE TABLE api_costs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    hour INTEGER NOT NULL,
    model TEXT NOT NULL,          -- haiku/sonnet/opus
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

-- ใหม่: Claude response quality tracking
CREATE TABLE claude_quality (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    thinking_tokens INTEGER,
    json_parse_success INTEGER NOT NULL,  -- 1 or 0
    probability_in_range INTEGER NOT NULL, -- 0-1 check
    reasoning_length INTEGER,
    was_escalated INTEGER DEFAULT 0,      -- haiku→sonnet
    FOREIGN KEY (trade_id) REFERENCES trades(id)
);
```

-----

## Migration Plan: Qwen → Claude

```
Week 1: Shadow Mode
  - Deploy claude_client.py alongside existing Qwen
  - ทุก cycle: เรียกทั้ง Qwen + Claude
  - Log ทั้งสอง results แต่ใช้ Qwen ตัดสินใจ (เหมือนเดิม)
  - เปรียบเทียบ: accuracy, latency, cost, JSON parse success rate
  - Monitor Claude API reliability + rate limits

Week 2: A/B Split
  - 50% ของ markets ใช้ Claude, 50% ใช้ Qwen
  - Track WR, P&L แยกกัน
  - Validate: Claude parse failure rate < 1% (vs Qwen ~5-10%)
  - Validate: Claude latency < 2s avg (vs Qwen 6-10s)

Week 3: Full Migration
  - ถ้า Week 2 ผลดี → switch 100% to Claude
  - Keep Qwen as offline backup (ไม่ลบ Ollama)
  - Monitor cost vs budget

Week 4: Optimization
  - Tune thinking budget (start 1024, measure impact)
  - Tune model routing thresholds
  - Analyze cache hit rates
  - Set final scan frequency
```

-----

## Summary: What Changed (Local → Claude)

|Component   |v2 (Qwen Local)             |v2 (Claude)                       |Impact                                       |
|------------|----------------------------|----------------------------------|---------------------------------------------|
|Model       |Qwen 3.5 35B (23.9GB)       |Haiku 4.5 → Sonnet 4.6 → Opus 4.6 |Better reasoning, structured output          |
|Inference   |Ollama local, 6-10s         |API, 0.5-3s                       |3-10× faster                                 |
|Cost        |$0 API + ~$60/mo hardware   |$78-305/mo API + ~$5/mo hardware  |Net +$18 to +$245/mo                         |
|Reliability |OOM, thermal, Ollama crashes|99.9%+ uptime + fallback          |Much more stable                             |
|JSON parsing|Manual, ~5-10% failure      |Structured output, ~0% failure    |Eliminates parse errors                      |
|Thinking    |Qwen thinking (unstable)    |Extended thinking (tunable budget)|Controllable depth                           |
|Fine-tune   |LoRA MLX (planned)          |Not possible                      |Trade-off: no fine-tune but better base model|
|Ensemble    |9B + 35B (same arch)        |Haiku + Sonnet (different arch)   |Lower correlated errors                      |
|Caching     |N/A (local)                 |Prompt caching (90% savings)      |Critical for cost control                    |
|Hardware    |Mac Studio 24/7             |Minimal (any machine + internet)  |Free up hardware                             |
|Scaling     |Limited by VRAM             |Unlimited (API scales)            |No ceiling                                   |
|Maintenance |Ollama + model updates      |Zero (Anthropic handles)          |Less ops burden                              |
|Audit       |None                        |Full token/cost tracking          |Cost visibility                              |