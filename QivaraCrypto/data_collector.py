"""Data collector — Binance Futures signals + indicators + regime detection."""

import time
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Literal, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Binance endpoints
KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
TICKER_URL = "https://fapi.binance.com/fapi/v1/ticker/24hr"
DEPTH_URL = "https://fapi.binance.com/fapi/v1/depth"
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
TRADES_URL = "https://fapi.binance.com/fapi/v1/aggTrades"

SYMBOL = "BTCUSDT"


@dataclass
class MarketSnapshot:
    timestamp: datetime
    btc_price: float

    # 6 Signals (each -1.0 to +1.0)
    momentum: float
    taker_buy: float
    orderbook: float
    funding: float
    volume: float
    mean_revert: float

    # 7 Indicators (raw values)
    rsi_5m: float
    rsi_1m: float
    bollinger_position: float
    bollinger_width: float
    ema_crossover: float
    macd_histogram: float
    atr: float
    vwap_deviation: float

    # Derived
    regime: Literal["trending", "ranging", "volatile"]
    regime_strength: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

    def signals_dict(self) -> dict:
        return {
            "momentum": self.momentum,
            "taker_buy": self.taker_buy,
            "orderbook": self.orderbook,
            "funding": self.funding,
            "volume": self.volume,
            "mean_revert": self.mean_revert,
        }

    def indicators_dict(self) -> dict:
        return {
            "rsi_5m": self.rsi_5m,
            "rsi_1m": self.rsi_1m,
            "bollinger_position": self.bollinger_position,
            "bollinger_width": self.bollinger_width,
            "ema_crossover": self.ema_crossover,
            "macd_histogram": self.macd_histogram,
            "atr": self.atr,
            "vwap_deviation": self.vwap_deviation,
        }


def _clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _calc_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-(period + 1):])
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains) if len(gains) > 0 else 0
    avg_loss = np.mean(losses) if len(losses) > 0 else 0.0001
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _calc_ema(data: list[float], period: int) -> list[float]:
    if not data:
        return []
    ema = [data[0]]
    multiplier = 2.0 / (period + 1)
    for price in data[1:]:
        ema.append((price - ema[-1]) * multiplier + ema[-1])
    return ema


def _calc_bollinger(closes: list[float], period: int = 20) -> tuple[float, float, float]:
    if len(closes) < period:
        return 0.5, 0.0, closes[-1] if closes else 0
    window = closes[-period:]
    sma = np.mean(window)
    std = np.std(window)
    if std == 0:
        return 0.5, 0.0, sma
    upper = sma + 2 * std
    lower = sma - 2 * std
    width = (upper - lower) / sma if sma > 0 else 0
    position = (closes[-1] - lower) / (upper - lower) if (upper - lower) > 0 else 0.5
    return position, width, sma


def _calc_macd(closes: list[float]) -> float:
    if len(closes) < 26:
        return 0.0
    ema12 = _calc_ema(closes, 12)
    ema26 = _calc_ema(closes, 26)
    macd_line = [a - b for a, b in zip(ema12[-9:], ema26[-9:])]
    signal_line = _calc_ema(macd_line, 9)
    if not signal_line:
        return 0.0
    return macd_line[-1] - signal_line[-1]


def _calc_atr(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 0.0
    true_ranges = []
    for i in range(1, len(closes)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        true_ranges.append(tr)
    return float(np.mean(true_ranges[-period:]))


class DataCollector:
    """Collects market data from Binance Futures and computes signals/indicators."""

    def __init__(self, session=None):
        self.session = session

    async def _fetch_json(self, url: str, params: dict = None) -> Optional[dict | list]:
        try:
            if self.session is None:
                import aiohttp
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status == 200:
                            return await resp.json()
                        logger.warning(f"Binance API {resp.status}: {url}")
                        return None
            else:
                async with self.session.get(url, params=params, timeout=10) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    logger.warning(f"Binance API {resp.status}: {url}")
                    return None
        except Exception as e:
            logger.error(f"Binance fetch error: {e}")
            return None

    async def _fetch_klines(self, interval: str, limit: int = 100) -> Optional[list]:
        return await self._fetch_json(KLINES_URL, {
            "symbol": SYMBOL, "interval": interval, "limit": limit
        })

    async def _fetch_orderbook(self, limit: int = 20) -> Optional[dict]:
        return await self._fetch_json(DEPTH_URL, {"symbol": SYMBOL, "limit": limit})

    async def _fetch_funding_rate(self) -> Optional[list]:
        return await self._fetch_json(FUNDING_URL, {"symbol": SYMBOL, "limit": 1})

    async def _fetch_recent_trades(self, limit: int = 500) -> Optional[list]:
        return await self._fetch_json(TRADES_URL, {"symbol": SYMBOL, "limit": limit})

    def _compute_momentum(self, closes_5m: list[float], closes_1m: list[float]) -> float:
        """Multi-timeframe momentum signal."""
        if len(closes_5m) < 10 or len(closes_1m) < 10:
            return 0.0

        # 5m momentum (longer-term direction)
        pct_5m = (closes_5m[-1] - closes_5m[-5]) / closes_5m[-5] if closes_5m[-5] > 0 else 0
        # 1m momentum (short-term direction)
        pct_1m = (closes_1m[-1] - closes_1m[-3]) / closes_1m[-3] if closes_1m[-3] > 0 else 0

        # Weighted combination
        momentum = 0.6 * pct_5m * 100 + 0.4 * pct_1m * 100
        return _clamp(momentum / 0.5)  # normalize: ±0.5% = ±1.0

    def _compute_taker_buy(self, trades: list) -> float:
        """Buyer/seller ratio from recent aggregate trades."""
        if not trades:
            return 0.0
        buy_vol = sum(float(t["q"]) for t in trades if not t["m"])  # m=False means buyer is maker
        sell_vol = sum(float(t["q"]) for t in trades if t["m"])
        total = buy_vol + sell_vol
        if total == 0:
            return 0.0
        ratio = (buy_vol - sell_vol) / total
        return _clamp(ratio * 2)  # scale up

    def _compute_orderbook(self, depth: dict) -> float:
        """Bid/ask imbalance from orderbook."""
        if not depth:
            return 0.0
        bid_vol = sum(float(b[1]) for b in depth.get("bids", [])[:10])
        ask_vol = sum(float(a[1]) for a in depth.get("asks", [])[:10])
        total = bid_vol + ask_vol
        if total == 0:
            return 0.0
        imbalance = (bid_vol - ask_vol) / total
        return _clamp(imbalance * 3)  # amplify

    def _compute_funding(self, funding_data: list) -> float:
        """Funding rate direction signal."""
        if not funding_data:
            return 0.0
        rate = float(funding_data[-1].get("fundingRate", 0))
        # Positive funding = longs pay shorts = bearish pressure
        # Negative funding = shorts pay longs = bullish pressure
        return _clamp(-rate * 1000)  # invert and scale

    def _compute_volume_signal(self, volumes: list[float], closes: list[float]) -> float:
        """Volume spike × direction."""
        if len(volumes) < 20 or len(closes) < 2:
            return 0.0
        avg_vol = np.mean(volumes[-20:])
        if avg_vol == 0:
            return 0.0
        current_vol = volumes[-1]
        vol_ratio = current_vol / avg_vol
        direction = 1.0 if closes[-1] > closes[-2] else -1.0

        if vol_ratio < 1.5:
            return 0.0  # no significant volume spike
        spike_strength = min((vol_ratio - 1.0) / 3.0, 1.0)
        return _clamp(spike_strength * direction)

    def _compute_mean_revert(self, rsi: float) -> float:
        """Mean reversion signal from RSI extremes."""
        if rsi > 80:
            return _clamp(-(rsi - 70) / 30)  # overbought → bearish
        elif rsi < 20:
            return _clamp((30 - rsi) / 30)  # oversold → bullish
        return 0.0

    def _compute_vwap_deviation(self, closes: list[float], volumes: list[float]) -> float:
        """VWAP deviation as percentage."""
        if len(closes) < 5 or len(volumes) < 5:
            return 0.0
        price_vol = sum(c * v for c, v in zip(closes, volumes))
        total_vol = sum(volumes)
        if total_vol == 0:
            return 0.0
        vwap = price_vol / total_vol
        return (closes[-1] - vwap) / vwap * 100

    def _detect_regime(
        self, closes: list[float], atr: float, bollinger_width: float
    ) -> tuple[Literal["trending", "ranging", "volatile"], float]:
        """Detect market regime and confidence."""
        if len(closes) < 20:
            return "ranging", 0.5

        # Trend detection via EMA slope
        ema20 = _calc_ema(closes, 20)
        if len(ema20) < 5:
            return "ranging", 0.5

        ema_slope = (ema20[-1] - ema20[-5]) / ema20[-5] * 100 if ema20[-5] > 0 else 0

        # Volatility detection
        price = closes[-1]
        atr_pct = (atr / price * 100) if price > 0 else 0

        # Classification
        if atr_pct > 0.8:
            strength = min(atr_pct / 1.5, 1.0)
            return "volatile", strength
        elif abs(ema_slope) > 0.15:
            strength = min(abs(ema_slope) / 0.5, 1.0)
            return "trending", strength
        else:
            strength = 1.0 - min(abs(ema_slope) / 0.15, 1.0)
            return "ranging", strength

    async def collect(self) -> Optional[MarketSnapshot]:
        """Collect all data and return a MarketSnapshot."""
        try:
            # Fetch all data concurrently
            import asyncio
            klines_5m, klines_1m, orderbook, funding, recent_trades = await asyncio.gather(
                self._fetch_klines("5m", 100),
                self._fetch_klines("1m", 100),
                self._fetch_orderbook(20),
                self._fetch_funding_rate(),
                self._fetch_recent_trades(500),
            )

            if not klines_5m or not klines_1m:
                logger.error("Failed to fetch klines data")
                return None

            # Parse klines
            closes_5m = [float(k[4]) for k in klines_5m]
            highs_5m = [float(k[2]) for k in klines_5m]
            lows_5m = [float(k[3]) for k in klines_5m]
            volumes_5m = [float(k[5]) for k in klines_5m]

            closes_1m = [float(k[4]) for k in klines_1m]
            volumes_1m = [float(k[5]) for k in klines_1m]

            btc_price = closes_5m[-1]

            # Compute 6 signals
            momentum = self._compute_momentum(closes_5m, closes_1m)
            taker_buy = self._compute_taker_buy(recent_trades or [])
            orderbook_signal = self._compute_orderbook(orderbook or {})
            funding_signal = self._compute_funding(funding or [])
            volume_signal = self._compute_volume_signal(volumes_5m, closes_5m)

            rsi_5m = _calc_rsi(closes_5m, 14)
            rsi_1m = _calc_rsi(closes_1m, 14)
            mean_revert_signal = self._compute_mean_revert(rsi_5m)

            # Compute 7 indicators
            boll_pos, boll_width, _ = _calc_bollinger(closes_5m, 20)

            ema9 = _calc_ema(closes_5m, 9)
            ema21 = _calc_ema(closes_5m, 21)
            ema_cross = 0.0
            if ema9 and ema21 and btc_price > 0:
                ema_cross = (ema9[-1] - ema21[-1]) / btc_price * 100

            macd_hist = _calc_macd(closes_5m)
            atr = _calc_atr(highs_5m, lows_5m, closes_5m, 14)
            vwap_dev = self._compute_vwap_deviation(closes_5m, volumes_5m)

            # Detect regime
            regime, regime_strength = self._detect_regime(closes_5m, atr, boll_width)

            return MarketSnapshot(
                timestamp=datetime.utcnow(),
                btc_price=btc_price,
                momentum=momentum,
                taker_buy=taker_buy,
                orderbook=orderbook_signal,
                funding=funding_signal,
                volume=volume_signal,
                mean_revert=mean_revert_signal,
                rsi_5m=rsi_5m,
                rsi_1m=rsi_1m,
                bollinger_position=boll_pos,
                bollinger_width=boll_width,
                ema_crossover=ema_cross,
                macd_histogram=macd_hist,
                atr=atr,
                vwap_deviation=vwap_dev,
                regime=regime,
                regime_strength=regime_strength,
            )
        except Exception as e:
            logger.error(f"Data collection error: {e}", exc_info=True)
            return None
