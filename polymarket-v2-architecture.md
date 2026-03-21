# Polymarket AI Trading Bot v2 — System Redesign

## Design Philosophy

ระบบเดิมมี idea ที่ดีหลายจุด แต่มีปัญหาหลัก 3 อย่าง: (1) auto-adjust เร็วเกินไปบน sample น้อย (2) AI วิเคราะห์ตัวเอง = circular reasoning (3) confidence filter ตัด profitable trades ออก

ระบบ v2 ออกแบบใหม่บนหลักการ:

- **Evidence before action** — ไม่ปรับอะไรจนกว่าจะมี statistical significance
- **Measure, don't guess** — signal evaluation เป็น rule-based ไม่ใช่ AI opinion
- **Decorrelated ensemble** — model แต่ละตัวเห็นข้อมูลคนละชุด
- **Track everything** — รวม phantom trades ที่ถูก skip ด้วย
- **Fail safe** — default = don't trade, ต้องผ่านทุก gate ถึงจะเทรด

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        MAIN LOOP (every 2 min)                      │
│                           main.py (~400 lines)                      │
└────┬────────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────┐    ┌──────────────┐    ┌───────────────────────┐
│   SCANNER   │───▶│  COLLECTOR   │───▶│   DECISION ENGINE    │
│  (Step 1)   │    │  (Step 2)    │    │   (Step 3)            │
│  market_    │    │  data_       │    │  ┌─────────────────┐  │
│  scanner.py │    │  collector.py│    │  │ Rule Gate       │  │
│  ~200 lines │    │  ~600 lines  │    │  │ (hard filters)  │  │
│             │    │              │    │  └───────┬─────────┘  │
│ • Polymarket│    │ • Binance    │    │          │ pass       │
│   API scan  │    │   Futures    │    │  ┌───────▼─────────┐  │
│ • BTC focus │    │ • 6 signals  │    │  │ Signal Model    │  │
│ • 4-6 mkts  │    │ • 7 indics   │    │  │ (quant score)   │  │
│             │    │ • regime     │    │  └───────┬─────────┘  │
└─────────────┘    └──────────────┘    │          │            │
                                       │  ┌───────▼─────────┐  │
                                       │  │ LLM Analyst     │  │
                                       │  │ (Qwen 35B)      │  │
                                       │  └───────┬─────────┘  │
                                       │          │            │
                                       │  ┌───────▼─────────┐  │
                                       │  │ Consensus Gate  │  │
                                       │  │ (agreement req) │  │
                                       │  └───────┬─────────┘  │
                                       └──────────┼───────────┘
                                                  │
                          ┌───────────────────────┼───────────────────┐
                          ▼                       ▼                   ▼
                   ┌────────────┐          ┌─────────────┐     ┌────────────┐
                   │  EXECUTOR  │          │  PHANTOM    │     │  SKIP LOG  │
                   │ (real bet) │          │  TRACKER    │     │ (reason)   │
                   │executor.py │          │ phantom.py  │     │            │
                   └─────┬──────┘          └──────┬──────┘     └────────────┘
                         │                        │
                         ▼                        ▼
                   ┌────────────┐          ┌─────────────┐
                   │  RESOLVER  │          │  PHANTOM    │
                   │resolver.py │          │  RESOLVER   │
                   └─────┬──────┘          └──────┬──────┘
                         │                        │
                         ▼                        ▼
                   ┌──────────────────────────────────────┐
                   │          ANALYTICS ENGINE            │
                   │         analytics.py (~500 lines)    │
                   │                                      │
                   │  • Rule-based signal scoring         │
                   │  • Statistical significance tests    │
                   │  • Phantom vs actual comparison      │
                   │  • Temporal validation split         │
                   └─────────────┬────────────────────────┘
                                 │
                          ┌──────▼──────┐
                          │  ADJUSTER   │
                          │adjuster.py  │
                          │(gated edits)│
                          └─────────────┘
```

---

## Module Design (18 files → 16 files)

| # | File | Lines (est.) | Responsibility |
|---|------|-------------|----------------|
| 1 | `main.py` | ~400 | Loop orchestrator, scheduling, health checks |
| 2 | `config.py` | ~80 | `.env` loader, constants, parameter schema |
| 3 | `market_scanner.py` | ~200 | Polymarket API → filtered BTC markets |
| 4 | `data_collector.py` | ~600 | Binance signals + indicators + regime (renamed from crypto_arb) |
| 5 | `rule_gate.py` | ~150 | Hard pre-filters (time, regime, exposure, etc.) |
| 6 | `signal_model.py` | ~250 | Weighted quant score, no AI involved |
| 7 | `llm_analyst.py` | ~350 | Qwen 35B decision with curated context |
| 8 | `consensus.py` | ~100 | Agreement check between signal model + LLM |
| 9 | `risk_manager.py` | ~200 | Kelly sizing, exposure limits, circuit breaker |
| 10 | `executor.py` | ~250 | Polymarket CLOB execution + order tracking |
| 11 | `resolver.py` | ~200 | Outcome matching + P&L calculation |
| 12 | `phantom_tracker.py` | ~150 | Track skipped trades + resolve outcomes |
| 13 | `analytics.py` | ~500 | Rule-based signal scoring + statistical tests |
| 14 | `adjuster.py` | ~300 | Gated parameter adjustment (requires significance) |
| 15 | `rag_builder.py` | ~250 | Build LLM context from DB (facts only, no AI opinions) |
| 16 | `notifier.py` | ~120 | Telegram alerts |

Total: ~4,100 lines (ลดจาก 5,614 — ตัด circular components ออก)

---

## Step 1 — Market Scanner (เหมือนเดิม, minor cleanup)

```
market_scanner.py (~200 lines)

Input:  Polymarket API
Output: List[Market] — 4-6 BTC markets

Logic:
  1. Fetch active markets (~300)
  2. Filter: active + has_volume + time_remaining > 5min
  3. BTC keyword filter (BTC, Bitcoin)
  4. Categorize: "up_down_15m" | "price_level"
  5. Deduplicate against active_bets in DB
  6. Return sorted by end_time (soonest first)
```

**เปลี่ยนจากเดิม:** ไม่มี — module นี้ทำงานดีอยู่แล้ว

---

## Step 2 — Data Collector (refactored จาก crypto_arb.py)

```
data_collector.py (~600 lines)

Input:  Binance Futures API
Output: MarketSnapshot dataclass

@dataclass
class MarketSnapshot:
    timestamp: datetime
    btc_price: float

    # 6 Signals (each -1.0 to +1.0)
    momentum: float        # multi-timeframe price momentum
    taker_buy: float       # buyer/seller ratio
    orderbook: float       # bid/ask imbalance
    funding: float         # funding rate direction
    volume: float          # volume spike × direction
    mean_revert: float     # RSI extremes

    # 7 Indicators (raw values)
    rsi_5m: float
    rsi_1m: float
    bollinger_position: float
    bollinger_width: float
    ema_crossover: float   # EMA9 - EMA21 normalized
    macd_histogram: float
    atr: float
    vwap_deviation: float

    # Derived
    regime: Literal["trending", "ranging", "volatile"]
    regime_strength: float  # 0.0 to 1.0
```

**เปลี่ยนจากเดิม:**

- แยก data collection ออกจาก scoring logic (เดิมรวมอยู่ใน crypto_arb.py 917 lines)
- เพิ่ม `regime_strength` — ไม่ใช่แค่ label แต่บอกด้วยว่า regime ชัดแค่ไหน
- เพิ่ม `vwap_deviation` — ขาดไปจาก signal list แต่มีใน indicator list

---

## Step 3 — Decision Engine (ออกแบบใหม่ทั้งหมด)

### 3A. Rule Gate — Hard Filters (ไม่ต้องให้ AI ตัดสินใจ)

```
rule_gate.py (~150 lines)

Input:  MarketSnapshot + PortfolioState + TimeContext
Output: GateResult(passed: bool, reason: str)

Gates (ทุกอันต้องผ่าน):

1. TIME BLOCK
   - Block hours ที่ WR < 35% จาก n ≥ 30 historical trades
   - Initial block: 15:00-17:00 ET (จากข้อมูลเดิม 25% WR)
   - Re-evaluate ทุก 200 resolved trades

2. REGIME BLOCK
   - regime == "volatile" AND regime_strength > 0.7 → SKIP
   - regime == "ranging" AND no signal > |0.3| → SKIP

3. EXPOSURE LIMIT (ใหม่ — แก้ correlation risk)
   - max_concurrent_bets: 15 (ลดจาก 50)
   - max_total_exposure_usd: $30 (ใหม่ — ไม่ใช่แค่นับ bets)
   - max_same_direction: 10 (ไม่เกิน 10 YES หรือ 10 NO พร้อมกัน)

4. DUPLICATE CHECK
   - ไม่ซ้ำ market ที่มี active bet

5. DAILY CIRCUIT BREAKER
   - daily_loss >= $15 → STOP (ลดจาก $20 เพราะ max bet ลดลง)

6. MARKET TYPE GATE
   - ถ้า market type ถูก block โดย adjuster → SKIP
   - Block criteria: WR < 40% จาก n ≥ 100 trades (เพิ่มจาก 20)
```

**สิ่งที่ต่างจากเดิม:**

- Time block เป็น hard rule ไม่ใช่แค่ "ข้อมูลให้ AI เห็น"
- Exposure limit เป็น USD ไม่ใช่แค่จำนวน bets (แก้ correlation risk)
- Market type block ต้องการ n ≥ 100 (ไม่ใช่ 20)
- ทุก skip ถูกส่งไป Phantom Tracker

### 3B. Signal Model — Quant Score (ไม่มี AI)

```
signal_model.py (~250 lines)

Input:  MarketSnapshot + Market metadata
Output: SignalScore(score: float, direction: str, individual_scores: dict)

Logic:
  1. แต่ละ signal (-1.0 to +1.0) × weight → weighted sum
  2. Direction: sum > 0 = UP/YES, sum < 0 = DOWN/NO
  3. Magnitude = abs(sum) = "quant confidence"

Initial Weights (จากเดิม, adjusted เฉพาะเมื่อมี evidence):
  momentum:    0.40
  taker_buy:   0.20
  orderbook:   0.15
  funding:     0.10
  volume:      0.10
  mean_revert: 0.05

Weight Adjustment:
  ไม่ใช่ AI วิเคราะห์แล้วบอก — ใช้ rule-based measurement:

  สำหรับทุก resolved trade:
    for each signal in [momentum, taker, orderbook, ...]:
      if signal_direction == actual_outcome_direction:
        signal_correct += 1
      else:
        signal_wrong += 1

  accuracy[signal] = correct / (correct + wrong)

  *** ปรับ weight เฉพาะเมื่อ: ***
  - n ≥ 200 resolved trades
  - accuracy differs from baseline by ≥ 5%
  - chi-squared test p < 0.05

  new_weight = normalize(accuracy_scores)
```

**สิ่งที่ต่างจากเดิม:**

- Signal evaluation เป็น **rule-based** ไม่ใช่ AI opinion
- "Correct" = signal direction ตรงกับ outcome direction (วัดได้ตรงๆ)
- ต้องผ่าน statistical significance test ก่อนปรับ
- n ≥ 200 ไม่ใช่ 50

### 3C. LLM Analyst — Qwen 35B (ปรับ scope)

```
llm_analyst.py (~350 lines)

Model: Qwen 3.5 35B (Ollama, thinking mode ON)
Role:  "คิดเห็นอย่างไร" ไม่ใช่ "ตัดสินใจเด็ดขาด"

Input (curated — ลด garbage in):
  System Prompt:
    "You are a BTC short-term price analyst.
     Analyze the data and give your probability estimate.
     DO NOT reference your past performance.
     DO NOT assume you know which signals are reliable.
     Focus ONLY on what the current data tells you."

  User Prompt:
    ├─ BTC price, market question, time remaining, market price
    ├─ 6 signal values + directions
    ├─ 7 indicator values
    ├─ Market regime + strength
    ├─ Quant score from signal model
    └─ Factual context (see RAG Builder below)

  ** สิ่งที่ไม่ส่งให้ AI อีกต่อไป: **
    ✗ Confidence calibration data (สร้าง bias)
    ✗ "Lessons" จาก AI วิเคราะห์ตัวเอง (circular)
    ✗ Streak analysis ("4 wins in a row" → gambler's fallacy)
    ✗ Signal reliability opinions (ใช้ rule-based แทน)

Output:
  {
    "probability_up": 0.58,
    "confidence": 0.72,      // ไม่ใช้เป็น filter อีกต่อไป (ดูด้านล่าง)
    "reasoning": "...",
    "market_type_note": "..."  // เฉพาะ observation, ไม่มี self-reference
  }
```

### 3D. RAG Builder — Facts Only (ออกแบบใหม่)

```
rag_builder.py (~250 lines)

สร้าง context ~2,000 chars (ลดจาก 4,000 — less noise)

Sections ที่ยังคง (facts):
  1. Market Statistics
     - Total trades, overall WR, P&L (ตัวเลขเฉยๆ)
  2. Market Type Stats
     - Up/Down vs Price Level: trades, WR, P&L
  3. Time-of-Day Stats
     - WR by hour bucket (ตัวเลขเฉยๆ ไม่มี emoji rating)
  4. Current Regime Stats
     - WR ของ regime ปัจจุบัน

Sections ที่ตัดออก:
  ✗ Confidence Calibration → สร้าง paradox (ดูรีวิว)
  ✗ Lessons from Losses → circular (AI สอนตัวเอง)
  ✗ Signal Reliability → ใช้ rule-based weight แทน
  ✗ Streak Analysis → gambler's fallacy
  ✗ Last 20 trades detail → too noisy, AI จำ pattern ผิด

เหตุผล:
  AI ควรตัดสินใจจาก current data เป็นหลัก
  Historical facts ให้เพื่อ calibrate ไม่ใช่เพื่อ bias
  ถ้า AI เห็นว่า "high confidence = low WR" มันจะ game ตัวเอง
  (output low confidence เพื่อผ่าน filter → ไม่ใช่ real signal)
```

### 3E. Consensus Gate (ใหม่ทั้งหมด)

```
consensus.py (~100 lines)

Input:  SignalScore + LLMAnalysis
Output: TradeDecision | SkipDecision

Logic:
  signal_direction = signal_model.direction  # UP or DOWN
  llm_direction    = "UP" if llm.probability_up > 0.5 else "DOWN"

  # ทั้งคู่ต้องเห็นตรงกัน
  if signal_direction != llm_direction:
      → SKIP (reason: "disagreement")
      → log to phantom tracker

  # Edge calculation (ใช้ signal model score, ไม่ใช่ AI confidence)
  if llm_direction == "UP":
      ai_prob = llm.probability_up
  else:
      ai_prob = 1 - llm.probability_up

  market_prob = market.price  # market's implied probability
  edge = ai_prob - market_prob

  # Edge ต้องเพียงพอ
  if edge < 0.03:   # minimum 3% edge (เพิ่มจาก 1%)
      → SKIP (reason: "insufficient edge")

  if edge > 0.25:   # too good to be true
      → SKIP (reason: "suspicious edge")

  # Quant score ต้องเพียงพอ
  if abs(signal_model.score) < 0.15:
      → SKIP (reason: "weak quant signal")

  → TRADE(direction, edge, ai_prob)
```

**สิ่งที่ต่างจากเดิม:**

- **ไม่ใช้ AI confidence เป็น filter** — เพราะข้อมูลบอกว่า inverted (high conf = low WR)
- **ใช้ agreement** ระหว่าง 2 systems ที่ต่างกัน (quant vs LLM) แทน
- **Edge minimum 3%** ไม่ใช่ 1% (ต้องการ margin of safety มากขึ้น)
- **Quant score minimum** — ถ้า signals อ่อนหมด ไม่เทรดแม้ AI จะมั่นใจ

---

## Step 4 — Risk Manager + Executor

### 4A. Risk Manager

```
risk_manager.py (~200 lines)

Kelly Criterion (เหมือนเดิม แต่ conservative มากขึ้น):
  kelly = (b × p - q) / b
  bet = kelly × KELLY_FRACTION × balance

  KELLY_FRACTION: 0.05 (ลดจาก 0.08)
  — เหตุผล: edge ยังไม่ proven, ต้อง survive long enough

Hard Limits:
  max_bet:          $2.50 (ลดจาก $3.00)
  min_bet:          $0.25
  max_daily_loss:   $15
  max_exposure_usd: $30 (ใหม่)

Position Sizing Modifiers:
  if regime == "ranging":    bet *= 0.7
  if market_type == "up_down_15m":  bet *= 0.8  # historically weaker
  if time_in_block_hours:    bet *= 0.0  # shouldn't reach here (rule gate)
```

### 4B. Executor

```
executor.py (~250 lines)

เหมือนเดิมเป็นหลัก:
  • Polymarket CLOB API
  • Proxy for geo-restriction
  • MarketOrderArgs: token_id, amount, side
  • Order tracking → SQLite
  • Stale order cleanup

เพิ่ม:
  • Execution timestamp with microseconds
  • Slippage tracking: expected_price vs fill_price
  • Retry logic: max 2 retries with 3s delay
```

---

## Step 5 — Resolution (แยก real + phantom)

### 5A. Trade Resolver

```
resolver.py (~200 lines)

ทุก cycle:
  1. Fetch resolved markets from Polymarket API
  2. Match outcome → trade
  3. Calculate P&L: win = shares - bet, loss = -bet

Post-Resolve (RULE-BASED, ไม่ใช่ AI):
  for each signal in trade.signals:
      signal_value = signals_json[signal]
      signal_direction = "UP" if signal_value > 0 else "DOWN"
      actual_direction = outcome

      if signal_direction == actual_direction:
          → record: signal_name, "correct", signal_value, market_type, regime
      else:
          → record: signal_name, "wrong", signal_value, market_type, regime

  บันทึกใน signal_performance table (ไม่ใช่ AI opinion)
```

**สิ่งที่ตัดออก:**

- ~~Post-Resolve AI Analysis~~ — ไม่ให้ AI วิเคราะห์ตัวเองอีกต่อไป
- ~~resolve_analysis column~~ — แทนที่ด้วย rule-based signal_performance records
- ~~"correct_signals", "wrong_signals" from AI~~ — ใช้ direction matching แทน

### 5B. Phantom Resolver (ใหม่ทั้งหมด)

```
phantom_tracker.py (~150 lines)

ทุกครั้งที่ Decision Engine SKIP:
  phantom_trade = {
      timestamp, market_id, question,
      skip_reason,           # "disagreement", "insufficient edge", etc.
      would_be_direction,    # AI would have bet this way
      would_be_ai_prob,
      would_be_edge,
      would_be_bet_usd,     # calculated but not executed
      signal_snapshot,       # all 6 signals
      indicator_snapshot,    # all 7 indicators
      regime,
      gate_that_blocked,     # which specific gate
  }
  → save to phantom_trades table

Resolution:
  ทุก cycle ตรวจ phantom trades ที่ market resolved แล้ว
  → คำนวณ "would have been" P&L
  → บันทึก phantom_outcome, phantom_pnl

Analytics Query:
  "ถ้าเทรดทุก trade ที่ถูก skip → WR เท่าไหร่? P&L เท่าไหร่?"
  "Gate ไหน block profitable trades มากที่สุด?"
  "Gate ไหน save loss มากที่สุด?"
```

---

## Step 6 — Analytics Engine (ออกแบบใหม่ทั้งหมด)

```
analytics.py (~500 lines)

แทนที่: research_loop.py, learner.py, calibrator.py, ml_classifier.py
เหตุผล: รวม analytics ไว้ที่เดียว, rule-based ทั้งหมด

Trigger: ทุก 200 resolved trades (ไม่ใช่ 50)
```

### 6A. Signal Performance Analysis

```python
def analyze_signal_accuracy(trades: list, min_sample: int = 200) -> dict:
    """
    Rule-based: signal direction ตรง outcome = correct
    ไม่มี AI opinion involved
    """
    for signal_name in SIGNALS:
        correct = count where signal_direction == outcome_direction
        wrong = count where signal_direction != outcome_direction
        total = correct + wrong

        if total < min_sample:
            result[signal_name] = {
                "status": "insufficient_data",
                "accuracy": correct / total,
                "n": total,
                "note": f"Need {min_sample - total} more trades"
            }
            continue

        accuracy = correct / total
        # Binomial test: is this signal better than random (50%)?
        p_value = scipy.stats.binom_test(correct, total, 0.5)

        result[signal_name] = {
            "accuracy": accuracy,
            "n": total,
            "p_value": p_value,
            "significant": p_value < 0.05,
            "ci_95": proportion_confint(correct, total, method='wilson')
        }

    return result
```

### 6B. Confidence Calibration Analysis

```python
def analyze_calibration(trades: list) -> dict:
    """
    วัดว่า AI probability ตรงกับ actual outcome แค่ไหน
    ใช้ Brier Score + calibration curve
    ไม่ feed กลับให้ AI (แก้ circular reasoning)
    ใช้เฉพาะสำหรับ adjuster ตัดสินใจ
    """
    buckets = defaultdict(list)
    for trade in trades:
        bucket = round(trade.ai_probability, 1)  # 0.5, 0.6, 0.7, ...
        buckets[bucket].append(1 if trade.won else 0)

    calibration = {}
    for predicted_prob, outcomes in buckets.items():
        if len(outcomes) < 20:  # minimum per bucket
            continue
        actual_wr = mean(outcomes)
        calibration[predicted_prob] = {
            "predicted": predicted_prob,
            "actual": actual_wr,
            "gap": abs(predicted_prob - actual_wr),
            "n": len(outcomes)
        }

    brier_score = mean((trade.ai_probability - trade.won)**2 for trade in trades)

    return {"calibration": calibration, "brier_score": brier_score}
```

### 6C. Phantom vs Actual Comparison

```python
def compare_phantom_vs_actual(
    actual_trades: list,
    phantom_trades: list,
    by_gate: bool = True
) -> dict:
    """
    ตอบคำถาม:
    1. Overall: phantom WR vs actual WR
    2. Per gate: gate ไหนช่วย vs gate ไหนทำเสีย
    3. Net value: ถ้าไม่มี gate นี้ → P&L เปลี่ยนเท่าไหร่
    """
    actual_wr = win_count(actual_trades) / len(actual_trades)
    phantom_wr = win_count(phantom_trades) / len(phantom_trades)

    if by_gate:
        for gate_name in GATE_NAMES:
            gate_phantoms = [t for t in phantom_trades if t.gate == gate_name]
            if len(gate_phantoms) < 30:
                continue
            gate_wr = win_count(gate_phantoms) / len(gate_phantoms)
            gate_pnl = sum(t.phantom_pnl for t in gate_phantoms)
            # ถ้า gate_wr > actual_wr → gate กำลังบล็อก profitable trades
            # ถ้า gate_pnl < 0 → gate ทำหน้าที่ดี (บล็อก losses)

    return results
```

### 6D. Temporal Validation

```python
def validate_adjustment(
    proposed_change: dict,
    trades: list,
    split_ratio: float = 0.7
) -> dict:
    """
    ก่อนปรับอะไร ต้อง validate บน temporal split

    trades ถูกเรียงตาม timestamp
    70% แรก = training set (ใช้คำนวณ adjustment)
    30% หลัง = validation set (ใช้ตรวจว่า adjustment ช่วยจริงไหม)
    """
    split_idx = int(len(trades) * split_ratio)
    train = trades[:split_idx]
    validate = trades[split_idx:]

    # Simulate: ถ้าใช้ proposed_change บน validation set → WR/P&L เป็นอย่างไร
    simulated_results = backtest(validate, proposed_change)
    current_results = backtest(validate, current_params)

    improvement = simulated_results.pnl - current_results.pnl

    return {
        "approved": improvement > 0 and simulated_results.wr > current_results.wr,
        "train_wr": ...,
        "validate_wr": ...,
        "improvement_pnl": improvement
    }
```

---

## Step 7 — Adjuster (Gated Changes)

```
adjuster.py (~300 lines)

แทนที่: research_loop.py (auto-adjust ทุก 50 trades)
หลักการ: ปรับน้อย ปรับช้า ปรับเมื่อมี evidence

Trigger: ทุก 200 resolved trades
```

### Adjustment Protocol

```
สำหรับทุก proposed adjustment:

1. EVIDENCE CHECK
   - ข้อมูลที่ใช้ต้องมี n ≥ 200
   - Statistical test ต้อง p < 0.05
   - Effect size ต้อง meaningful (> 5% difference)

2. TEMPORAL VALIDATION
   - Split 70/30 temporal
   - Proposed change ต้อง improve validation set
   - ถ้าไม่ improve → REJECT (keep current)

3. MAGNITUDE LIMIT
   - Signal weight เปลี่ยนได้ไม่เกิน ±0.05 ต่อ cycle
   - Parameter เปลี่ยนได้ไม่เกิน ±20% ต่อ cycle
   - ป้องกัน overcorrection

4. REVERT MECHANISM
   - หลัง adjust → ติดตาม 100 trades ถัดไป
   - ถ้า WR drop > 5% → auto-revert
   - Revert log บันทึกว่า adjustment ไหน fail

5. CHANGELOG
   - ทุก adjustment มี timestamp, reason, evidence, before/after
   - ทำให้ audit ได้ว่าทำไมระบบ behave แบบนี้
```

### What Gets Adjusted

```
1. Signal Weights (rule-based accuracy → new weights)
   Guard: chi-squared p < 0.05, n ≥ 200
   Max change: ±0.05 per weight per cycle
   Normalize: sum = 1.0

2. Time Blocks (add/remove blocked hours)
   Guard: WR < 35% from n ≥ 30 trades in that hour
   Unblock: WR > 45% from n ≥ 30 trades after unblocking

3. Market Type Blocks
   Guard: WR < 40% from n ≥ 100 trades
   Unblock: phantom tracker shows WR > 50% from n ≥ 50

4. Edge Threshold
   Guard: ถ้า trades with edge 3-5% consistently lose, raise to 5%
   Guard: ถ้า phantom trades with edge 2-3% consistently win, lower to 2%
   Min: 2%, Max: 8%

5. Kelly Fraction
   Guard: ถ้า drawdown > 30% of bankroll → reduce by 25%
   Guard: ถ้า Sharpe > 1.0 sustained 200 trades → increase by 10%
   Min: 0.03, Max: 0.10
```

### What Does NOT Get Adjusted Anymore

```
✗ AI prompt injection ("lessons learned")
  — เหตุผล: circular reasoning
  — แทนที่: AI เห็นแค่ factual stats

✗ AI-recommended parameter changes
  — เหตุผล: AI optimize ตัวเองไม่ได้ดี
  — แทนที่: rule-based + temporal validation

✗ Per-trade resolve_analysis
  — เหตุผล: AI opinion ≠ ground truth
  — แทนที่: direction matching (rule-based)
```

---

## Database Schema (SQLite)

### Table: trades (เพิ่ม columns)

```sql
CREATE TABLE trades (
    -- Identity
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    market_id TEXT NOT NULL,
    question TEXT NOT NULL,

    -- Trade
    side TEXT NOT NULL,            -- YES/NO
    shares REAL,
    price REAL,
    bet_usd REAL NOT NULL,
    order_id TEXT,
    end_date TEXT,
    fill_price REAL,              -- NEW: actual fill price
    slippage REAL,                -- NEW: fill_price - expected_price

    -- AI Decision
    ai_probability REAL NOT NULL,
    ai_reasoning TEXT,
    quant_score REAL NOT NULL,    -- NEW: separated from AI

    -- Signals (snapshot at decision time)
    signals_json TEXT NOT NULL,    -- {momentum: 0.3, taker: 0.5, ...}
    indicators_json TEXT NOT NULL, -- {rsi_5m: 65, bollinger: 0.7, ...}
    signal_weights_used TEXT,      -- weights snapshot

    -- Market Context
    market_price REAL NOT NULL,
    regime TEXT NOT NULL,
    regime_strength REAL,         -- NEW
    btc_price REAL NOT NULL,
    market_type TEXT NOT NULL,    -- up_down_15m / price_level
    entry_hour_et INTEGER,        -- NEW: hour in ET for time analysis

    -- Risk
    edge_pct REAL NOT NULL,
    kelly_raw REAL,               -- NEW: pre-adjusted kelly value
    kelly_bet REAL,               -- NEW: post-adjustment bet

    -- Decision Metadata
    decision_source TEXT NOT NULL, -- "consensus" (both agreed)
    signal_direction TEXT,         -- NEW: what quant model said
    llm_direction TEXT,            -- NEW: what LLM said

    -- Outcome
    resolved INTEGER DEFAULT 0,
    outcome TEXT,                  -- WIN/LOSS
    pnl REAL,
    resolved_at TEXT               -- NEW: when resolved
);
```

### Table: phantom_trades (ใหม่ทั้งหมด)

```sql
CREATE TABLE phantom_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    market_id TEXT NOT NULL,
    question TEXT NOT NULL,

    -- What would have happened
    would_direction TEXT NOT NULL,  -- YES/NO
    would_ai_prob REAL NOT NULL,
    would_edge REAL NOT NULL,
    would_bet_usd REAL NOT NULL,
    would_quant_score REAL,

    -- Why it was skipped
    skip_reason TEXT NOT NULL,
    gate_name TEXT NOT NULL,       -- which gate blocked

    -- Signal snapshot (same as trades)
    signals_json TEXT NOT NULL,
    indicators_json TEXT NOT NULL,
    regime TEXT NOT NULL,
    market_type TEXT NOT NULL,
    btc_price REAL NOT NULL,
    market_price REAL NOT NULL,

    -- Outcome (filled by phantom resolver)
    resolved INTEGER DEFAULT 0,
    actual_outcome TEXT,           -- what actually happened
    phantom_pnl REAL,             -- would-have-been P&L
    phantom_won INTEGER           -- 1 or 0
);
```

### Table: signal_performance (ใหม่ — แทน resolve_analysis)

```sql
CREATE TABLE signal_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id INTEGER NOT NULL,
    signal_name TEXT NOT NULL,     -- momentum, taker_buy, etc.
    signal_value REAL NOT NULL,   -- value at trade time
    signal_direction TEXT NOT NULL, -- UP or DOWN
    actual_direction TEXT NOT NULL, -- actual outcome direction
    correct INTEGER NOT NULL,      -- 1 or 0
    market_type TEXT NOT NULL,
    regime TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (trade_id) REFERENCES trades(id)
);
```

### Table: adjustments (ใหม่ — audit trail)

```sql
CREATE TABLE adjustments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    trigger_trade_count INTEGER NOT NULL,  -- e.g. 200, 400, 600
    adjustment_type TEXT NOT NULL,         -- signal_weight, time_block, etc.
    parameter_name TEXT NOT NULL,
    old_value TEXT NOT NULL,
    new_value TEXT NOT NULL,
    evidence_json TEXT NOT NULL,           -- p_value, n, accuracy, etc.
    validation_result TEXT NOT NULL,       -- approved/rejected
    applied INTEGER NOT NULL DEFAULT 0,   -- actually applied?
    reverted INTEGER DEFAULT 0,
    reverted_at TEXT,
    revert_reason TEXT
);
```

### Table: daily_stats (เดิม + เพิ่ม)

```sql
CREATE TABLE daily_stats (
    date TEXT PRIMARY KEY,
    trades INTEGER DEFAULT 0,
    wins INTEGER DEFAULT 0,
    losses INTEGER DEFAULT 0,
    pnl REAL DEFAULT 0,
    total_bet REAL DEFAULT 0,
    phantom_trades INTEGER DEFAULT 0,     -- NEW
    phantom_would_win INTEGER DEFAULT 0,  -- NEW
    phantom_would_pnl REAL DEFAULT 0,     -- NEW
    max_drawdown REAL DEFAULT 0,          -- NEW
    sharpe_ratio REAL                     -- NEW
);
```

---

## Ensemble Architecture (v2 — Future)

```
เดิมวางไว้:
  9B pre-filter → 35B decision → agree = trade
  ปัญหา: ทั้งคู่เห็นข้อมูลเดียวกัน = correlated errors

v2 Decorrelated Ensemble:

  ┌──────────────────────┐     ┌──────────────────────┐
  │  MODEL A: Qwen 9B    │     │  MODEL B: Qwen 35B   │
  │  (fine-tuned)        │     │  (general + RAG)     │
  │                      │     │                      │
  │  Input:              │     │  Input:              │
  │  • 6 signal values   │     │  • Market question   │
  │  • 7 indicator vals  │     │  • BTC price + time  │
  │  • regime            │     │  • RAG factual stats │
  │  • market metadata   │     │  • market price      │
  │                      │     │                      │
  │  ไม่เห็น:              │     │  ไม่เห็น:              │
  │  ✗ RAG context       │     │  ✗ signal values    │
  │  ✗ market price      │     │  ✗ indicator values │
  │  ✗ factual stats     │     │  ✗ regime label     │
  │                      │     │                      │
  │  Output:             │     │  Output:             │
  │  prob_up: 0.62       │     │  prob_up: 0.58       │
  └──────────┬───────────┘     └──────────┬───────────┘
             │                            │
             └────────┐    ┌──────────────┘
                      ▼    ▼
              ┌──────────────────┐
              │ CONSENSUS ENGINE │
              │                  │
              │ Agreement:       │
              │ same direction   │
              │ + both edge > 3% │
              │ → TRADE          │
              │                  │
              │ Disagree:        │
              │ → SKIP           │
              │ (phantom track)  │
              └──────────────────┘

  เหตุผลที่แยกข้อมูล:
  • Model A ตัดสินจาก quantitative signals เท่านั้น
  • Model B ตัดสินจาก "ภาพรวม" + context เท่านั้น
  • ถ้าทั้งคู่เห็นตรงกันจากมุมมองที่ต่างกัน → confidence สูงจริง
  • Correlated error ลดลงอย่างมาก
```

### Fine-tune Plan (Revised)

```
Level 1: Rule-based Analytics ✅ (v2 Day 1)
  → Signal weights from accuracy measurement
  → No AI self-analysis

Level 2: Decorrelated Ensemble ⏳ (500+ trades)
  → Qwen 9B trained on: signals → outcome
  → Qwen 35B stays general (no fine-tune)
  → Consensus gate

Level 3: LoRA Fine-tune ⏳ (1,000+ trades)
  → Only fine-tune 9B (keep 35B as anchor)
  → Training: signal features → direction + magnitude
  → MLX on Apple Silicon
  → Retrain every 200 new resolved trades
  → Validate: new model must beat old on held-out 30%

Level 4: Dynamic Feature Selection ⏳ (2,000+ trades)
  → Gradient boosting feature importance
  → Drop signals that consistently add noise
  → Add new data sources based on data_requests aggregation
```

---

## Configuration Files

### params.json (replaces best_params.json)

```json
{
  "version": 2,
  "updated_at": "2025-07-15T10:00:00Z",
  "updated_by": "adjuster_cycle_200",

  "signal_weights": {
    "momentum": 0.40,
    "taker_buy": 0.20,
    "orderbook": 0.15,
    "funding": 0.10,
    "volume": 0.10,
    "mean_revert": 0.05
  },

  "gates": {
    "min_edge_pct": 0.03,
    "max_edge_pct": 0.25,
    "min_quant_score": 0.15,
    "max_concurrent_bets": 15,
    "max_total_exposure_usd": 30,
    "max_same_direction": 10,
    "daily_loss_limit": 15,
    "blocked_hours_et": [15, 16, 17],
    "blocked_market_types": []
  },

  "sizing": {
    "kelly_fraction": 0.05,
    "max_bet_usd": 2.50,
    "min_bet_usd": 0.25,
    "regime_modifiers": {
      "trending": 1.0,
      "ranging": 0.7,
      "volatile": 0.5
    },
    "market_type_modifiers": {
      "up_down_15m": 0.8,
      "price_level": 1.0
    }
  },

  "analytics": {
    "adjustment_interval": 200,
    "min_sample_for_adjustment": 200,
    "significance_threshold": 0.05,
    "max_weight_change_per_cycle": 0.05,
    "max_param_change_pct": 0.20,
    "revert_watch_trades": 100,
    "revert_wr_drop_threshold": 0.05
  }
}
```

### runtime_state.json (replaces research_config.json)

```json
{
  "total_resolved": 115,
  "last_adjustment_at_trade": 0,
  "next_adjustment_at_trade": 200,
  "signal_accuracy": {},
  "adjustment_history": [],
  "active_reverts": [],
  "phantom_summary": {
    "total": 0,
    "resolved": 0,
    "would_have_won": 0,
    "would_have_pnl": 0
  }
}
```

---

## Notification Updates

```
notifier.py (~120 lines)

เพิ่ม notification types:

9.  📈 Phantom Report (ทุก 50 phantom resolves)
    "Phantom trades: 45 tracked, 28 resolved
     Would-be WR: 54% | Would-be P&L: +$8.20
     Gate saving most: REGIME_BLOCK (-$12 avoided)
     Gate costing most: EDGE_THRESHOLD (+$5 missed)"

10. 🔬 Analytics Report (ทุก 200 trades)
    "Signal accuracy update:
     momentum: 58% (n=200, p=0.02) ✅ significant
     orderbook: 47% (n=200, p=0.34) ➖ not significant
     Proposed adjustments: 2 approved, 1 rejected"

11. ⏪ Revert Alert
    "Adjustment reverted: momentum weight 0.45→0.40
     Reason: WR dropped 7% in 100 trades post-adjustment"
```

---

## Migration Plan (v1 → v2)

```
Phase 1: Data Collection (Week 1-2)
  - Deploy phantom_tracker alongside v1
  - Start collecting phantom trades without changing behavior
  - Add signal_performance table, populate on each resolve
  - No changes to trading logic

Phase 2: Gate Migration (Week 3)
  - Replace v1 safety gates with rule_gate.py
  - Add time blocks as hard rules
  - Reduce max_concurrent to 15, add exposure limit
  - Keep v1 AI decision temporarily

Phase 3: Decision Engine Swap (Week 4)
  - Deploy signal_model.py (quant score separated from AI)
  - Deploy llm_analyst.py (reduced context, no self-reference)
  - Deploy consensus.py (agreement gate)
  - Remove AI confidence as filter

Phase 4: Analytics Engine (Week 5-6)
  - Deploy analytics.py (rule-based)
  - Deploy adjuster.py (gated changes)
  - Remove research_loop.py, learner.py
  - First adjustment at trade #200 (from total history)

Phase 5: Ensemble (After 500 trades)
  - Train Qwen 9B on accumulated signal→outcome data
  - Deploy decorrelated ensemble
  - Monitor for 200 trades before enabling auto-adjustment
```

---

## Key Metrics Dashboard

```
ทุก cycle ควรเห็น:

REAL TRADES
  Total: 128 | Resolved: 115 | Active: 13
  WR: 48.7% | P&L: +$2.09 | ROI: 0.6%
  Sharpe: 0.12 | Max DD: -$18.50

PHANTOM TRADES
  Total: 340 | Resolved: 280
  Would-be WR: 52% | Would-be P&L: +$15.40
  Best gate: TIME_BLOCK (saved -$22)
  Worst gate: EDGE_THRESHOLD (missed +$8)

SIGNAL ACCURACY (n=200+)
  momentum:   58% ✅ (p=0.02)
  taker_buy:  54% ➖ (p=0.18)
  orderbook:  47% ❌ (p=0.34)
  funding:    52% ➖ (p=0.42)
  volume:     55% ✅ (p=0.04)
  mean_revert:49% ➖ (p=0.87)

CALIBRATION
  Brier Score: 0.26 (target: < 0.25)
  AI says 60% → actual 48% (gap: 12%)
  AI says 55% → actual 52% (gap: 3%)

NEXT ADJUSTMENT: at trade #200 (85 to go)
```

---

## Summary: What Changed and Why

| Component | v1 | v2 | Why |
|-----------|----|----|-----|
| Signal evaluation | AI opinion (resolve_analysis) | Rule-based direction matching | Eliminate circular reasoning |
| Confidence filter | AI conf ≥ 65% | Removed (inverted WR) | Data showed high conf = low WR |
| Trade filter | Single AI decision | Quant + LLM consensus | Decorrelated = real confidence |
| Adjustment trigger | Every 50 trades | Every 200 trades | Reduce overfitting |
| Adjustment validation | None | 70/30 temporal split | Prevent fitting noise |
| Weight changes | AI-recommended | Rule-based + significance test | Evidence-based only |
| AI prompt | 10 sections RAG + lessons | 4 sections factual only | Remove self-referential bias |
| Skipped trades | Lost forever | Phantom tracker | Know if filters help or hurt |
| Time patterns | "Info for AI" | Hard block rules | Don't rely on AI to self-regulate |
| Exposure limit | 50 concurrent bets | $30 max + 15 bets | Fix correlation risk |
| Post-resolve | AI analyzes why it lost | Record signal directions | Measurable, not opinionated |
| Max bet | $3.00, Kelly 0.08 | $2.50, Kelly 0.05 | Edge not yet proven |
| Ensemble | Same data, check agreement | Different data per model | Decorrelated errors |
| Audit trail | None | adjustments table | Know why params changed |
