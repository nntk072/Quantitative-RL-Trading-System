"""Structural-level proximity and swing-deviation projection helpers."""

from __future__ import annotations

import numpy as np

DEVIATION_KS: tuple[float, ...] = (-1.0, 0.0, 1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 8.0)


def level_near_candles(
    price: float, candle_lo: float, candle_hi: float, pad_frac: float = 0.5
) -> bool:
    """Return whether a price level is within a padded candle range.

    The range is ``[candle_lo - pad, candle_hi + pad]`` (inclusive), where
    ``pad = pad_frac * max(candle_hi - candle_lo, 1e-6)``.

    Args:
        price: Price level being tested.
        candle_lo: Candle low.
        candle_hi: Candle high.
        pad_frac: Padding as a fraction of candle height.

    Returns:
        True when the level is inside the padded range; False for any
        non-finite input.
    """
    if not np.isfinite(price) or not np.isfinite(candle_lo) or not np.isfinite(candle_hi):
        return False
    span = max(float(candle_hi) - float(candle_lo), 1e-6)
    pad = pad_frac * span
    return float(candle_lo) - pad <= float(price) <= float(candle_hi) + pad


def deviation_levels(
    swing_low: float, swing_high: float, candle_lo: float, candle_hi: float
) -> list[tuple[float, float]]:
    """Project swing-range multiples that fall near the latest candle.

    Each level is ``swing_low + k * (swing_high - swing_low)`` for ``k`` in
    ``DEVIATION_KS``; it is kept when ``level_near_candles`` accepts it.

    Args:
        swing_low: Low endpoint of the measured swing.
        swing_high: High endpoint of the measured swing.
        candle_lo: Low of the candle used for proximity checks.
        candle_hi: High of the candle used for proximity checks.

    Returns:
        ``(k, price)`` pairs in ``DEVIATION_KS`` order; empty when either
        swing endpoint is non-finite or ``swing_high <= swing_low``.
    """
    if not np.isfinite(swing_low) or not np.isfinite(swing_high):
        return []
    span = float(swing_high) - float(swing_low)
    if span <= 0.0:
        return []
    out: list[tuple[float, float]] = []
    for k in DEVIATION_KS:
        price = float(swing_low) + float(k) * span
        if level_near_candles(price, candle_lo, candle_hi):
            out.append((float(k), price))
    return out
