"""Peak-to-trough drawdown of an equity path, shared by evaluation and trading baselines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def max_drawdown_fraction(equity: Sequence[float] | NDArray[np.float64]) -> float:
    """Return the largest peak-to-trough decline of an equity path as a positive fraction.

    Args:
        equity: Equity values ordered in time.

    Returns:
        Largest relative decline from a running peak, clipped to ``[0, 1]``. An empty path
        returns ``0.0``.
    """
    curve = np.asarray(equity, dtype=float)
    if curve.size == 0:
        return 0.0
    running_peak = np.maximum.accumulate(curve)
    drawdowns = 1.0 - curve / running_peak
    return float(np.clip(drawdowns.max(), 0.0, 1.0))
