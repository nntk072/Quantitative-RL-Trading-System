"""Streaming ATR that reproduces :func:`features.technical.indicators.atr` bit for bit.

The batch ATR is ``true_range.ewm(alpha=1 / period, adjust=False).mean()``. Its true range is the
largest finite of ``high - low``, ``|high - previous close|`` and ``|low - previous close|``; a bar
with no finite term is NaN, and the first bar has no previous close. pandas runs the recursion with
the default ``ignore_na=False``, so a NaN bar keeps the average and decays the weight of the older
average by ``1 - alpha``. An observation then blends the average with weight ``alpha``.

:class:`StreamingAtrExact` evaluates that same recursion with the same floating-point operations in
the same order, so every row equals the batch column exactly, including NaN rows, flat candles and
short series. :class:`features.technical.streaming.StreamingAtr` is a different arithmetic form
(``value + alpha * (x - value)``) that agrees only to rounding; it is kept unchanged and is not used
by the swing path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

NAN = float("nan")


def _is_observation(x: float) -> bool:
    """Return True for a value that is not NaN.

    Args:
        x: Value to check.

    Returns:
        ``x == x``, the NaN test pandas uses.
    """
    return x == x


@dataclass(frozen=True, slots=True)
class EwmMeanState:
    """Exponentially weighted mean with ``adjust=False`` and ``ignore_na=False`` semantics.

    Attributes:
        alpha: Smoothing factor in (0, 1].
        value: Current weighted average, NaN until the first observation.
        old_wt: Weight carried by the current average, reset to 1 at each observation.
    """

    alpha: float
    value: float = NAN
    old_wt: float = 1.0

    @classmethod
    def start(cls, alpha: float) -> EwmMeanState:
        """Create an empty mean state.

        Args:
            alpha: Smoothing factor in (0, 1].

        Returns:
            A state with no observations.

        Raises:
            ValueError: If alpha is outside (0, 1].
        """
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        return cls(alpha)

    def update(self, x: float) -> EwmMeanState:
        """Return the state after one value; a NaN value keeps the average and decays its weight.

        Args:
            x: Next observation, or NaN for a missing one.

        Returns:
            A new snapshot. This snapshot is unchanged.
        """
        if self.value == self.value:
            old_wt = self.old_wt * (1.0 - self.alpha)
            if not _is_observation(x):
                return EwmMeanState(self.alpha, self.value, old_wt)
            value = self.value
            if value != x:
                new_wt = self.alpha
                value = ((old_wt * value) + (new_wt * x)) / (old_wt + new_wt)
            return EwmMeanState(self.alpha, value, 1.0)
        if _is_observation(x):
            return EwmMeanState(self.alpha, x, self.old_wt)
        return self


@dataclass(frozen=True, slots=True)
class StreamingAtrExact:
    """Streaming ATR equal to ``features.technical.indicators.atr`` row for row.

    Attributes:
        period: Smoothing period; alpha is ``1 / period``.
        prev_close: Close of the previous bar, NaN before the first bar.
        mean: Recursive mean of the true range.
    """

    period: int
    prev_close: float
    mean: EwmMeanState

    @classmethod
    def start(cls, period: int) -> StreamingAtrExact:
        """Create an empty ATR state.

        Args:
            period: Smoothing period, at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If period is below 1.
        """
        if period < 1:
            raise ValueError("period must be at least 1")
        return cls(period, NAN, EwmMeanState.start(1.0 / period))

    def update(self, high: float, low: float, close: float) -> StreamingAtrExact:
        """Return the state after one bar. NaN inputs are carried as the batch carries them.

        Args:
            high: Bar high, possibly NaN.
            low: Bar low, possibly NaN.
            close: Bar close, possibly NaN; it becomes the previous close of the next bar.

        Returns:
            A new snapshot.
        """
        terms = (high - low, abs(high - self.prev_close), abs(low - self.prev_close))
        finite = [term for term in terms if _is_observation(term)]
        true_range = max(finite) if finite else NAN
        return StreamingAtrExact(self.period, close, self.mean.update(true_range))

    @property
    def value(self) -> float:
        """Current ATR, NaN before the first bar with a usable true range.

        Returns:
            The ATR value.
        """
        return self.mean.value


def atr_streaming(bars: pd.DataFrame, period: int = 14) -> npt.NDArray[np.float64]:
    """Return the ATR of ``bars`` computed by streaming the kernel one bar at a time.

    Args:
        bars: OHLC frame with ``high``, ``low`` and ``close`` columns, in chronological order.
        period: Smoothing period, at least 1.

    Returns:
        One ATR value per bar, equal to ``features.technical.indicators.atr(bars, period)``.
    """
    state = StreamingAtrExact.start(period)
    out = np.empty(len(bars), dtype=float)
    highs = bars["high"].to_numpy(dtype=float)
    lows = bars["low"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    for t in range(len(bars)):
        state = state.update(highs[t], lows[t], closes[t])
        out[t] = state.value
    return out


__all__ = ["EwmMeanState", "StreamingAtrExact", "atr_streaming"]
