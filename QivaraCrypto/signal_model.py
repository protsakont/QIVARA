"""Signal Model — Weighted quant score with no AI involvement."""

import logging
from dataclasses import dataclass

from config import load_params, SIGNAL_NAMES
from data_collector import MarketSnapshot

logger = logging.getLogger(__name__)


@dataclass
class SignalScore:
    score: float  # weighted sum, positive = UP, negative = DOWN
    direction: str  # "UP" or "DOWN"
    magnitude: float  # abs(score)
    individual_scores: dict[str, float]  # signal_name → weighted contribution


def compute_signal_score(
    snapshot: MarketSnapshot,
    params: dict = None,
) -> SignalScore:
    """Compute weighted quant score from market signals.

    Each signal is in [-1.0, +1.0]. Multiply by weight, sum up.
    Direction is determined by sign of the sum.

    Args:
        snapshot: Current market data snapshot.
        params: Parameters dict (loads from file if None).

    Returns:
        SignalScore with overall score, direction, and per-signal breakdown.
    """
    if params is None:
        params = load_params()

    weights = params["signal_weights"]
    signals = snapshot.signals_dict()

    individual = {}
    total = 0.0

    for name in SIGNAL_NAMES:
        signal_val = signals.get(name, 0.0)
        weight = weights.get(name, 0.0)
        contribution = signal_val * weight
        individual[name] = contribution
        total += contribution

    direction = "UP" if total > 0 else "DOWN"
    magnitude = abs(total)

    logger.debug(
        f"Signal score: {total:.4f} ({direction}), "
        f"magnitude: {magnitude:.4f}, "
        f"components: {individual}"
    )

    return SignalScore(
        score=total,
        direction=direction,
        magnitude=magnitude,
        individual_scores=individual,
    )
