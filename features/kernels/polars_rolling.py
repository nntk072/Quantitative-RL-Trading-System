"""Trailing rolling mean, standard deviation, minimum and maximum in Polars.

Semantics match ``pandas.Series.rolling(window, min_periods=...)``: the window covers the current row
and the ``window - 1`` rows before it, a value is null until ``min_periods`` observations are in the
window, and the standard deviation is the sample standard deviation (ddof = 1). Nothing reads a
future row, so the kernels are causal by construction.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import polars as pl


def _check(window: int, min_periods: int) -> None:
    """Reject window and min_periods values that the rolling kernel cannot use.

    Args:
        window: Rolling window length; must be at least 1.
        min_periods: Minimum observations required; must lie between 1 and window.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    if not 1 <= min_periods <= window:
        raise ValueError("min_periods must be between 1 and window")


def rolling_frame(
    values: Sequence[float] | npt.NDArray[np.float64],
    window: int,
    min_periods: int,
) -> pl.DataFrame:
    """Return the four rolling statistics of ``values`` as one frame.

    Args:
        values: Finite numeric series in row order.
        window: Trailing window length in rows.
        min_periods: Observations required in the window before a value is emitted.

    Returns:
        A frame with columns ``mean``, ``std``, ``min`` and ``max``, one row per input row.

    Raises:
        ValueError: If the window or ``min_periods`` is out of range, or a value is not finite.
    """
    _check(window, min_periods)
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("rolling kernels need finite values")
    series = pl.Series("x", array)
    return pl.DataFrame(
        {
            "mean": series.rolling_mean(window, min_samples=min_periods),
            "std": series.rolling_std(window, min_samples=min_periods, ddof=1),
            "min": series.rolling_min(window, min_samples=min_periods),
            "max": series.rolling_max(window, min_samples=min_periods),
        }
    )
