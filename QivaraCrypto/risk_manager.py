"""Risk Manager — Kelly sizing, exposure limits, circuit breaker."""

import logging
import math
from dataclasses import dataclass
from typing import Optional

from config import load_params
from data_collector import MarketSnapshot

logger = logging.getLogger(__name__)


@dataclass
class BetSize:
    bet_usd: float
    kelly_raw: float
    kelly_adjusted: float
    reason: str = ""


def calculate_bet_size(
    edge: float,
    ai_probability: float,
    market_price: float,
    direction: str,
    snapshot: MarketSnapshot,
    market_type: str,
    balance: float = 100.0,
    params: Optional[dict] = None,
) -> BetSize:
    """Calculate bet size using Kelly Criterion with modifiers.

    Args:
        edge: Calculated edge (ai_prob - market_prob).
        ai_probability: AI's probability estimate.
        market_price: Market YES price.
        direction: "YES" or "NO".
        snapshot: Current market data.
        market_type: "up_down_15m" or "price_level".
        balance: Current account balance.
        params: Parameters dict.

    Returns:
        BetSize with calculated amounts.
    """
    if params is None:
        params = load_params()

    sizing = params["sizing"]
    kelly_fraction = sizing["kelly_fraction"]
    max_bet = sizing["max_bet_usd"]
    min_bet = sizing["min_bet_usd"]

    # Kelly Criterion: f = (bp - q) / b
    # p = probability of winning, q = 1 - p
    # b = odds (payout ratio)
    if direction == "YES":
        p = ai_probability
        price = market_price
    else:
        p = 1.0 - ai_probability
        price = 1.0 - market_price

    q = 1.0 - p
    if price <= 0 or price >= 1:
        return BetSize(0, 0, 0, "Invalid price")

    b = (1.0 - price) / price  # odds

    if b <= 0:
        return BetSize(0, 0, 0, "Non-positive odds")

    kelly_raw = (b * p - q) / b
    if kelly_raw <= 0:
        return BetSize(0, kelly_raw, 0, "Negative Kelly")

    # Apply Kelly fraction (conservative sizing)
    kelly_bet = kelly_raw * kelly_fraction * balance

    # Apply regime modifier
    regime_mod = sizing["regime_modifiers"].get(snapshot.regime, 1.0)
    kelly_bet *= regime_mod

    # Apply market type modifier
    type_mod = sizing["market_type_modifiers"].get(market_type, 1.0)
    kelly_bet *= type_mod

    # Clamp to limits
    kelly_bet = max(min_bet, min(max_bet, kelly_bet))

    # Round to 2 decimal places
    kelly_bet = math.floor(kelly_bet * 100) / 100

    if kelly_bet < min_bet:
        return BetSize(0, kelly_raw, kelly_bet, f"Below minimum bet ${min_bet}")

    logger.info(
        f"Bet size: ${kelly_bet:.2f} "
        f"(kelly_raw={kelly_raw:.4f}, regime_mod={regime_mod}, type_mod={type_mod})"
    )

    return BetSize(
        bet_usd=kelly_bet,
        kelly_raw=kelly_raw,
        kelly_adjusted=kelly_bet,
    )
