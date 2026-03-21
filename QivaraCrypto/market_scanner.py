"""Market scanner — Polymarket API filtered BTC markets."""

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
BTC_KEYWORDS = re.compile(r"\b(BTC|Bitcoin)\b", re.IGNORECASE)


@dataclass
class Market:
    condition_id: str
    question: str
    market_slug: str
    tokens: list[dict]
    end_date: str
    active: bool
    volume: float
    market_type: str  # "up_down_15m" or "price_level"
    yes_price: float
    no_price: float

    @property
    def time_remaining_minutes(self) -> float:
        try:
            end = datetime.fromisoformat(self.end_date.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            return max(0, (end - now).total_seconds() / 60)
        except Exception:
            return 0.0


def _categorize_market(question: str) -> str:
    q_lower = question.lower()
    if any(kw in q_lower for kw in ["go up", "go down", "increase", "decrease", "above or below"]):
        return "up_down_15m"
    return "price_level"


def _parse_market(raw: dict) -> Optional[Market]:
    try:
        question = raw.get("question", "")
        if not BTC_KEYWORDS.search(question):
            return None

        active = raw.get("active", False)
        if not active:
            return None

        end_date = raw.get("endDate", raw.get("end_date_iso", ""))
        if not end_date:
            return None

        volume_str = raw.get("volume", raw.get("volumeNum", "0"))
        volume = float(volume_str) if volume_str else 0.0

        tokens = raw.get("clobTokenIds", [])
        if isinstance(tokens, str):
            import json
            try:
                tokens = json.loads(tokens)
            except Exception:
                tokens = []

        outcomes = raw.get("outcomePrices", raw.get("outcomes", ""))
        if isinstance(outcomes, str):
            import json
            try:
                prices = json.loads(outcomes)
            except Exception:
                prices = [0.5, 0.5]
        elif isinstance(outcomes, list):
            prices = outcomes
        else:
            prices = [0.5, 0.5]

        yes_price = float(prices[0]) if len(prices) > 0 else 0.5
        no_price = float(prices[1]) if len(prices) > 1 else 1.0 - yes_price

        token_list = []
        if tokens:
            outcome_labels = raw.get("outcomes", '["Yes","No"]')
            if isinstance(outcome_labels, str):
                import json
                try:
                    outcome_labels = json.loads(outcome_labels)
                except Exception:
                    outcome_labels = ["Yes", "No"]
            for i, token_id in enumerate(tokens):
                label = outcome_labels[i] if i < len(outcome_labels) else ("Yes" if i == 0 else "No")
                token_list.append({"token_id": str(token_id), "outcome": label})

        condition_id = raw.get("conditionId", raw.get("condition_id", ""))

        return Market(
            condition_id=condition_id,
            question=question,
            market_slug=raw.get("slug", raw.get("market_slug", "")),
            tokens=token_list,
            end_date=end_date,
            active=True,
            volume=volume,
            market_type=_categorize_market(question),
            yes_price=yes_price,
            no_price=no_price,
        )
    except Exception as e:
        logger.debug(f"Failed to parse market: {e}")
        return None


class MarketScanner:
    """Scans Polymarket for active BTC markets."""

    def __init__(self, session=None):
        self.session = session

    async def _fetch_markets(self) -> list[dict]:
        try:
            import aiohttp
            params = {"active": "true", "closed": "false", "limit": "300"}
            if self.session is None:
                async with aiohttp.ClientSession() as session:
                    async with session.get(GAMMA_MARKETS_URL, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                        if resp.status == 200:
                            return await resp.json()
                        logger.warning(f"Polymarket API status {resp.status}")
                        return []
            else:
                async with self.session.get(GAMMA_MARKETS_URL, params=params, timeout=15) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    return []
        except Exception as e:
            logger.error(f"Failed to fetch markets: {e}")
            return []

    async def scan(self, active_market_ids: set[str] = None) -> list[Market]:
        """Fetch and filter BTC markets from Polymarket.

        Args:
            active_market_ids: Set of market IDs with active bets (for dedup).

        Returns:
            List of Market objects sorted by end_time (soonest first), max 6.
        """
        if active_market_ids is None:
            active_market_ids = set()

        raw_markets = await self._fetch_markets()
        logger.info(f"Fetched {len(raw_markets)} raw markets from Polymarket")

        markets = []
        for raw in raw_markets:
            market = _parse_market(raw)
            if market is None:
                continue
            if market.time_remaining_minutes < 5:
                continue
            if market.condition_id in active_market_ids:
                continue
            markets.append(market)

        # Sort by end time (soonest first) and limit to 6
        markets.sort(key=lambda m: m.end_date)
        markets = markets[:6]

        logger.info(f"Found {len(markets)} eligible BTC markets")
        return markets
