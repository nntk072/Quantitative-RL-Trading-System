"""Append-only streaming state for recursive technical indicators (CAUSAL-FEATURE-GRAPH slice 1).

Each state consumes one finite bar or value at a time and returns a new immutable snapshot, so a
caller can resume from any prefix. The recursions match the batch definitions in
:mod:`features.technical.indicators`: EMA is ``ewm(span, adjust=False)`` and ATR is the
``ewm(alpha=1/period, adjust=False)`` mean of the true range against the previous close.

Kernels cover EMA, ATR, RSI, MACD, Bollinger bands, stochastic, log returns, realized volatility,
time-of-day/day-of-week encoding, ATR-normalised price, volume spike and ADX. Each one equals its
batch definition in :mod:`features.technical.indicators` on finite inputs (see the equivalence
tests). They are refused, rather than carried forward, when an input is missing. Log returns also
refuse non-positive closes. The batch definition returns NaN there, and a streaming state cannot
hold a silent NaN. Session levels are streamed in :mod:`features.technical.streaming_levels`.

Not covered: swing and structure families and higher-timeframe blocks. Those remain batch-only.
:class:`StreamCheckpoints` records the state after each bar, keyed by bar time, so a source
correction invalidates only the snapshots at or after the corrected bar and replays from the last
unchanged one.

Value convention: a kernel returns ``None`` until it has consumed one bar, and a NaN for a value the
batch definition leaves undefined during warm-up (fewer than ``period`` observations) or on a zero
denominator. This mirrors ``pandas`` rolling ``min_periods`` and ``replace(0, nan)``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Generic, TypeVar

import numpy as np


def _require_finite(name: str, value: float) -> None:
    """Refuse a non-finite input so missing data is never carried into indicator state.

    Args:
        name: Field name used in the error message.
        value: Value to check.

    Raises:
        ValueError: If the value is NaN or infinite.
    """
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite for streaming indicator state, got {value!r}")


@dataclass(frozen=True, slots=True)
class RecursiveMeanState:
    """Snapshot of an exponentially weighted mean with ``adjust=False`` semantics.

    Attributes:
        alpha: Smoothing factor in (0, 1].
        value: Current mean, or None before the first observation.
        count: Number of observations consumed.
    """

    alpha: float
    value: float | None = None
    count: int = 0

    def __post_init__(self) -> None:
        """Validate the smoothing factor after construction."""
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if self.count < 0:
            raise ValueError("count must be non-negative")

    def update(self, x: float) -> RecursiveMeanState:
        """Return the state after consuming one finite observation.

        Args:
            x: Next observation.

        Returns:
            A new snapshot. This snapshot is unchanged.
        """
        _require_finite("observation", x)
        value = x if self.value is None else self.value + self.alpha * (x - self.value)
        return RecursiveMeanState(self.alpha, value, self.count + 1)


@dataclass(frozen=True, slots=True)
class StreamingEma:
    """Streaming EMA with the span convention of ``ewm(span=..., adjust=False)``.

    Attributes:
        span: Span in bars; alpha is ``2 / (span + 1)``.
        mean: Recursive mean snapshot.
    """

    span: int
    mean: RecursiveMeanState

    @classmethod
    def start(cls, span: int) -> StreamingEma:
        """Create an empty EMA state for a span.

        Args:
            span: Span in bars, at least 1.

        Returns:
            A state with no observations.

        Raises:
            ValueError: If span is below 1.
        """
        if span < 1:
            raise ValueError("span must be at least 1")
        return cls(span, RecursiveMeanState(alpha=2.0 / (span + 1)))

    def update(self, close: float) -> StreamingEma:
        """Return the state after one close.

        Args:
            close: Finite close price.

        Returns:
            A new snapshot.
        """
        return StreamingEma(self.span, self.mean.update(close))

    @property
    def value(self) -> float | None:
        """Current EMA after the consumed closes.

        Returns:
            The EMA value, or None before the first close.
        """
        return self.mean.value


@dataclass(frozen=True, slots=True)
class StreamingAtr:
    """Streaming ATR matching ``features.technical.indicators.atr``.

    Attributes:
        period: Smoothing period; alpha is ``1 / period``.
        prev_close: Close of the previous bar, or None before the first bar.
        mean: Recursive mean of the true range.
    """

    period: int
    prev_close: float | None
    mean: RecursiveMeanState

    @classmethod
    def start(cls, period: int) -> StreamingAtr:
        """Create an empty ATR state for a period.

        Args:
            period: Smoothing period, at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If period is below 1.
        """
        if period < 1:
            raise ValueError("period must be at least 1")
        return cls(period, None, RecursiveMeanState(alpha=1.0 / period))

    def update(self, high: float, low: float, close: float) -> StreamingAtr:
        """Return the state after one completed bar.

        The first bar's true range is ``high - low``, as in the batch definition, because there is
        no previous close.

        Args:
            high: Bar high, finite.
            low: Bar low, finite and not above high.
            close: Bar close, finite.

        Returns:
            A new snapshot.

        Raises:
            ValueError: If an input is non-finite or the bar has low above high.
        """
        _require_finite("high", high)
        _require_finite("low", low)
        _require_finite("close", close)
        if low > high:
            raise ValueError("bar low must not exceed bar high")
        if self.prev_close is None:
            true_range = high - low
        else:
            true_range = max(high - low, abs(high - self.prev_close), abs(low - self.prev_close))
        return StreamingAtr(self.period, close, self.mean.update(true_range))

    @property
    def value(self) -> float | None:
        """Current ATR after the consumed bars.

        Returns:
            The ATR value, or None before the first bar.
        """
        return self.mean.value


def _window_append(window: tuple[float, ...], value: float, size: int) -> tuple[float, ...]:
    """Append one value and keep the most recent ``size`` values, oldest first.

    Args:
        window: Current window, oldest first.
        value: Value to append.
        size: Maximum window length.

    Returns:
        The new window, holding at most ``size`` values.
    """
    return (*window, value)[-size:]


def _observed_value(state: StreamingEma) -> float:
    """Return the EMA value of a state that has just consumed a bar.

    Args:
        state: EMA state after an update.

    Returns:
        The current EMA value.

    Raises:
        ValueError: If the state has not consumed any observation.
    """
    value = state.value
    if value is None:
        raise ValueError("EMA state has no observation; update it before reading the value")
    return value


def _shifted_mean_and_std(window: tuple[float, ...]) -> tuple[float, float]:
    """Return the population mean and standard deviation of a window, shifted by its first value.

    Deviations are taken from the oldest value before averaging. A constant window therefore gives
    a standard deviation of exactly zero, as the batch rolling statistic does, instead of a rounding
    residue.

    Args:
        window: Non-empty window of finite values, oldest first.

    Returns:
        ``(mean, population standard deviation)``.
    """
    shift = window[0]
    deviations = np.asarray(window, dtype=float) - shift
    mean_deviation = float(deviations.mean())
    variance = float(((deviations - mean_deviation) ** 2).mean())
    return shift + mean_deviation, math.sqrt(variance)


def _require_positive(name: str, value: float) -> None:
    """Refuse a non-finite or non-positive price before a log return is taken.

    Args:
        name: Field name used in the error message.
        value: Price to check.

    Raises:
        ValueError: If the value is NaN, infinite or not greater than zero.
    """
    _require_finite(name, value)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive for a log return, got {value!r}")


@dataclass(frozen=True, slots=True)
class StreamingRsi:
    """Streaming RSI matching ``features.technical.indicators.rsi``.

    Gains and losses are smoothed with ``ewm(alpha=1/period, adjust=False)``. The first bar has no
    change, so the smoothed means start at bar 2, as in the batch definition. Zero-loss and
    zero-gain boundary cases match ``features.technical.indicators.rsi`` (100, 0, or 50).

    Attributes:
        period: Smoothing period; alpha is ``1 / period``.
        prev_close: Close of the previous bar, or None before the first bar.
        gain: Recursive mean of the positive changes.
        loss: Recursive mean of the magnitudes of the negative changes.
    """

    period: int
    prev_close: float | None
    gain: RecursiveMeanState
    loss: RecursiveMeanState

    @classmethod
    def start(cls, period: int) -> StreamingRsi:
        """Create an empty RSI state.

        Args:
            period: Smoothing period, at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If period is below 1.
        """
        if period < 1:
            raise ValueError("period must be at least 1")
        return cls(
            period,
            None,
            RecursiveMeanState(alpha=1.0 / period),
            RecursiveMeanState(alpha=1.0 / period),
        )

    def update(self, close: float) -> StreamingRsi:
        """Return the state after one close.

        Args:
            close: Finite close price.

        Returns:
            A new snapshot.
        """
        _require_finite("close", close)
        if self.prev_close is None:
            return StreamingRsi(self.period, close, self.gain, self.loss)
        delta = close - self.prev_close
        return StreamingRsi(
            self.period,
            close,
            self.gain.update(max(delta, 0.0)),
            self.loss.update(max(-delta, 0.0)),
        )

    @property
    def value(self) -> float | None:
        """Current RSI, None before the first bar, NaN while undefined.

        Returns:
            The RSI in [0, 100], NaN when the smoothed loss is zero or the mean is not started.
        """
        if self.prev_close is None:
            return None
        if self.gain.value is None or self.loss.value is None:
            return math.nan
        if self.loss.value == 0.0:
            if self.gain.value > 0.0:
                return 100.0
            return 50.0
        if self.gain.value == 0.0:
            return 0.0
        relative_strength = self.gain.value / self.loss.value
        return 100.0 - (100.0 / (1.0 + relative_strength))


@dataclass(frozen=True, slots=True)
class StreamingMacd:
    """Streaming MACD matching ``features.technical.indicators.macd``.

    Attributes:
        fast: EMA state for the fast span.
        slow: EMA state for the slow span.
        signal: EMA state of the MACD line.
    """

    fast: StreamingEma
    slow: StreamingEma
    signal: StreamingEma

    @classmethod
    def start(cls, fast: int, slow: int, signal: int) -> StreamingMacd:
        """Create an empty MACD state.

        Args:
            fast: Fast span in bars, at least 1.
            slow: Slow span in bars, at least 1.
            signal: Signal span in bars, at least 1.

        Returns:
            A state with no bars.
        """
        return cls(StreamingEma.start(fast), StreamingEma.start(slow), StreamingEma.start(signal))

    def update(self, close: float) -> StreamingMacd:
        """Return the state after one close.

        Args:
            close: Finite close price.

        Returns:
            A new snapshot.
        """
        fast = self.fast.update(close)
        slow = self.slow.update(close)
        macd_line = _observed_value(fast) - _observed_value(slow)
        return StreamingMacd(fast, slow, self.signal.update(macd_line))

    @property
    def value(self) -> tuple[float, float, float] | None:
        """Current ``(macd, macd_signal, macd_hist)``, None before the first close.

        Returns:
            The MACD line, its signal line and the histogram.
        """
        if self.fast.value is None or self.slow.value is None or self.signal.value is None:
            return None
        macd_line = self.fast.value - self.slow.value
        return (macd_line, self.signal.value, macd_line - self.signal.value)


@dataclass(frozen=True, slots=True)
class StreamingBollinger:
    """Streaming Bollinger bands matching ``features.technical.indicators.bollinger``.

    Attributes:
        period: Rolling window length.
        std_mult: Number of population standard deviations on each side of the midpoint.
        closes: The last ``period`` closes, oldest first.
        close: Most recent close, or None before the first bar.
    """

    period: int
    std_mult: float
    closes: tuple[float, ...]
    close: float | None

    @classmethod
    def start(cls, period: int, std_mult: float) -> StreamingBollinger:
        """Create an empty Bollinger state.

        Args:
            period: Rolling window length, at least 1.
            std_mult: Band width in standard deviations.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If period is below 1.
        """
        if period < 1:
            raise ValueError("period must be at least 1")
        return cls(period, std_mult, (), None)

    def update(self, close: float) -> StreamingBollinger:
        """Return the state after one close.

        Args:
            close: Finite close price.

        Returns:
            A new snapshot.
        """
        _require_finite("close", close)
        return StreamingBollinger(
            self.period, self.std_mult, _window_append(self.closes, close, self.period), close
        )

    @property
    def value(self) -> tuple[float, float, float] | None:
        """Current ``(bb_pct_b, bb_width, bb_mid)``.

        Returns:
            None before the first close. NaN values are returned until the window is full, and where
            the band or the midpoint is zero.
        """
        if self.close is None:
            return None
        if len(self.closes) < self.period:
            return (math.nan, math.nan, math.nan)
        mid, std = _shifted_mean_and_std(self.closes)
        upper = mid + self.std_mult * std
        lower = mid - self.std_mult * std
        band = upper - lower
        pct_b = (self.close - lower) / band if band != 0.0 else math.nan
        width = band / mid if mid != 0.0 else math.nan
        return (pct_b, width, mid)


@dataclass(frozen=True, slots=True)
class StreamingStochastic:
    """Streaming stochastic matching ``features.technical.indicators.stochastic``.

    Attributes:
        k_period: Window for the rolling high and low.
        d_period: Window for the smoothed D line.
        highs: The last ``k_period`` highs, oldest first.
        lows: The last ``k_period`` lows, oldest first.
        k_history: The last ``d_period`` K values, oldest first. NaN marks an undefined K.
        close: Most recent close, or None before the first bar.
    """

    k_period: int
    d_period: int
    highs: tuple[float, ...]
    lows: tuple[float, ...]
    k_history: tuple[float, ...]
    close: float | None

    @classmethod
    def start(cls, k_period: int, d_period: int) -> StreamingStochastic:
        """Create an empty stochastic state.

        Args:
            k_period: Window for the rolling high and low, at least 1.
            d_period: Window for the D line, at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If either period is below 1.
        """
        if k_period < 1 or d_period < 1:
            raise ValueError("stochastic periods must be at least 1")
        return cls(k_period, d_period, (), (), (), None)

    def update(self, high: float, low: float, close: float) -> StreamingStochastic:
        """Return the state after one bar.

        Args:
            high: Finite bar high.
            low: Finite bar low, not above high.
            close: Finite bar close.

        Returns:
            A new snapshot.

        Raises:
            ValueError: If an input is non-finite or the bar has low above high.
        """
        _require_finite("high", high)
        _require_finite("low", low)
        _require_finite("close", close)
        if low > high:
            raise ValueError("bar low must not exceed bar high")
        highs = _window_append(self.highs, high, self.k_period)
        lows = _window_append(self.lows, low, self.k_period)
        if len(lows) < self.k_period:
            k_value = math.nan
        else:
            span = max(highs) - min(lows)
            k_value = math.nan if span == 0.0 else 100.0 * (close - min(lows)) / span
        return StreamingStochastic(
            self.k_period,
            self.d_period,
            highs,
            lows,
            _window_append(self.k_history, k_value, self.d_period),
            close,
        )

    @property
    def value(self) -> tuple[float, float] | None:
        """Current ``(stoch_k, stoch_d)``.

        Returns:
            None before the first bar. D is the mean of the defined K values in its window, and NaN
            until at least ``d_period`` of them are defined, as ``pandas`` ``min_periods`` requires.
        """
        if self.close is None:
            return None
        defined = [value for value in self.k_history if not math.isnan(value)]
        k_now = self.k_history[-1]
        d_value = sum(defined) / len(defined) if len(defined) >= self.d_period else math.nan
        return (k_now, d_value)


@dataclass(frozen=True, slots=True)
class StreamingLogReturns:
    """Streaming log returns at several horizons, matching ``indicators.returns``.

    Attributes:
        horizons: Horizons in bars, each at least 1, in output order.
        log_closes: The last ``max(horizons) + 1`` natural logs of the closes, oldest first.
    """

    horizons: tuple[int, ...]
    log_closes: tuple[float, ...]

    @classmethod
    def start(cls, horizons: Iterable[int]) -> StreamingLogReturns:
        """Create an empty return state.

        Args:
            horizons: Horizons in bars. Must be non-empty, each at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If there are no horizons or a horizon is below 1.
        """
        values = tuple(int(h) for h in horizons)
        if not values or min(values) < 1:
            raise ValueError("horizons must be a non-empty set of integers of at least 1")
        return cls(values, ())

    def update(self, close: float) -> StreamingLogReturns:
        """Return the state after one close.

        Args:
            close: Finite, strictly positive close.

        Returns:
            A new snapshot.
        """
        _require_positive("close", close)
        return StreamingLogReturns(
            self.horizons,
            _window_append(self.log_closes, math.log(close), max(self.horizons) + 1),
        )

    @property
    def value(self) -> tuple[float, ...] | None:
        """Current ``ret_h`` for each horizon, in ``horizons`` order.

        Returns:
            None before the first close. NaN for a horizon with fewer than ``h + 1`` closes.
        """
        if not self.log_closes:
            return None
        latest = self.log_closes[-1]
        return tuple(
            latest - self.log_closes[-1 - h] if len(self.log_closes) > h else math.nan
            for h in self.horizons
        )


@dataclass(frozen=True, slots=True)
class StreamingRealizedVol:
    """Streaming population volatility of log returns, matching ``indicators.realized_vol``.

    Attributes:
        period: Number of log returns in the rolling window.
        prev_log_close: Natural log of the previous close, or None before the first bar.
        log_returns: The last ``period`` one-bar log returns, oldest first.
    """

    period: int
    prev_log_close: float | None
    log_returns: tuple[float, ...]

    @classmethod
    def start(cls, period: int) -> StreamingRealizedVol:
        """Create an empty realized-volatility state.

        Args:
            period: Window length in log returns, at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If period is below 1.
        """
        if period < 1:
            raise ValueError("period must be at least 1")
        return cls(period, None, ())

    def update(self, close: float) -> StreamingRealizedVol:
        """Return the state after one close.

        Args:
            close: Finite, strictly positive close.

        Returns:
            A new snapshot.
        """
        _require_positive("close", close)
        log_close = math.log(close)
        if self.prev_log_close is None:
            return StreamingRealizedVol(self.period, log_close, ())
        return StreamingRealizedVol(
            self.period,
            log_close,
            _window_append(self.log_returns, log_close - self.prev_log_close, self.period),
        )

    @property
    def value(self) -> float | None:
        """Current realized volatility.

        Returns:
            None before the first close, NaN until ``period`` log returns are held.
        """
        if self.prev_log_close is None:
            return None
        if len(self.log_returns) < self.period:
            return math.nan
        return float(np.asarray(self.log_returns, dtype=float).std(ddof=0))


@dataclass(frozen=True, slots=True)
class StreamingAtrNormalizedPrice:
    """Streaming close change in ATR units, matching ``indicators.atr_normalized_price``.

    Attributes:
        atr: Streaming ATR state of the same period.
        last_change: Close minus the previous close for the latest bar, or None on the first bar.
    """

    atr: StreamingAtr
    last_change: float | None

    @classmethod
    def start(cls, period: int) -> StreamingAtrNormalizedPrice:
        """Create an empty state.

        Args:
            period: ATR smoothing period, at least 1.

        Returns:
            A state with no bars.
        """
        return cls(StreamingAtr.start(period), None)

    def update(self, high: float, low: float, close: float) -> StreamingAtrNormalizedPrice:
        """Return the state after one completed bar.

        Args:
            high: Finite bar high.
            low: Finite bar low, not above high.
            close: Finite bar close.

        Returns:
            A new snapshot.
        """
        previous = self.atr.prev_close
        change = None if previous is None else close - previous
        return StreamingAtrNormalizedPrice(self.atr.update(high, low, close), change)

    @property
    def value(self) -> float | None:
        """Current close change divided by the current ATR.

        Returns:
            None before the first bar, NaN on the first bar or where the ATR is zero.
        """
        atr_value = self.atr.value
        if atr_value is None:
            return None
        if self.last_change is None or atr_value == 0.0:
            return math.nan
        return self.last_change / atr_value


@dataclass(frozen=True, slots=True)
class StreamingVolumeSpike:
    """Streaming volume spike matching ``indicators.volume_spike``.

    Attributes:
        window: Rolling median length in bars.
        volumes: The last ``window`` volumes, oldest first.
    """

    window: int
    volumes: tuple[float, ...]

    @classmethod
    def start(cls, window: int) -> StreamingVolumeSpike:
        """Create an empty state.

        Args:
            window: Rolling median length, at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If window is below 1.
        """
        if window < 1:
            raise ValueError("window must be at least 1")
        return cls(window, ())

    def update(self, volume: float) -> StreamingVolumeSpike:
        """Return the state after one volume observation.

        Args:
            volume: Finite volume.

        Returns:
            A new snapshot.
        """
        _require_finite("volume", volume)
        return StreamingVolumeSpike(self.window, _window_append(self.volumes, volume, self.window))

    @property
    def value(self) -> float | None:
        """Current volume divided by its rolling median.

        Returns:
            None before the first volume, NaN where the rolling median is zero.
        """
        if not self.volumes:
            return None
        median = float(np.median(np.asarray(self.volumes, dtype=float)))
        if median == 0.0:
            return math.nan
        return self.volumes[-1] / median


@dataclass(frozen=True, slots=True)
class AdxValues:
    """Wilder ADX and directional indicators after one bar, NaN where the batch leaves them undefined.

    Attributes:
        adx: Average directional index.
        plus_di: Positive directional indicator, in percent.
        minus_di: Negative directional indicator, in percent.
    """

    adx: float
    plus_di: float
    minus_di: float


@dataclass(frozen=True, slots=True)
class StreamingAdx:
    """Streaming Wilder ADX matching ``features.technical.indicators.adx``.

    The batch seeds each Wilder average with the sum of the first ``period - 1`` raw values after
    the first bar, then smooths recursively from bar ``period``. ADX is seeded with the mean of the
    first ``period`` directional indices, at bar ``2 * period - 1``. Every quantity at bar ``i``
    depends only on bars ``0..i``, so a snapshot equals the batch frame's row at that bar.

    Attributes:
        period: Wilder smoothing period, at least 1; alpha is ``1 / period``.
        count: Number of bars consumed.
        prev_high: High of the previous bar, or None before the first bar.
        prev_low: Low of the previous bar, or None before the first bar.
        prev_close: Close of the previous bar, or None before the first bar.
        seed_true_range: Sum of true ranges of bars 1 to ``period - 1``.
        seed_plus: Sum of positive directional movement of bars 1 to ``period - 1``.
        seed_minus: Sum of negative directional movement of bars 1 to ``period - 1``.
        smooth_true_range: Wilder-smoothed true range, or None before bar ``period``.
        smooth_plus: Wilder-smoothed positive directional movement, or None before bar ``period``.
        smooth_minus: Wilder-smoothed negative directional movement, or None before bar ``period``.
        dx_seed: Sum of directional indices of bars ``period`` to ``2 * period - 1``.
        adx: Current ADX, or None before bar ``2 * period - 1``.
        plus_di: Current positive directional indicator, or None before bar ``period``.
        minus_di: Current negative directional indicator, or None before bar ``period``.
    """

    period: int
    count: int
    prev_high: float | None
    prev_low: float | None
    prev_close: float | None
    seed_true_range: float
    seed_plus: float
    seed_minus: float
    smooth_true_range: float | None
    smooth_plus: float | None
    smooth_minus: float | None
    dx_seed: float
    adx: float | None
    plus_di: float | None
    minus_di: float | None

    @classmethod
    def start(cls, period: int) -> StreamingAdx:
        """Create an empty ADX state for a period.

        Args:
            period: Wilder smoothing period, at least 1.

        Returns:
            A state with no bars.

        Raises:
            ValueError: If period is below 1.
        """
        if period < 1:
            raise ValueError("period must be at least 1")
        return cls(
            period, 0, None, None, None, 0.0, 0.0, 0.0, None, None, None, 0.0, None, None, None
        )

    def update(self, high: float, low: float, close: float) -> StreamingAdx:
        """Return the state after one completed bar.

        Args:
            high: Bar high, finite.
            low: Bar low, finite and not above high.
            close: Bar close, finite.

        Returns:
            A new snapshot.

        Raises:
            ValueError: If an input is non-finite or the bar has low above high.
        """
        _require_finite("high", high)
        _require_finite("low", low)
        _require_finite("close", close)
        if low > high:
            raise ValueError("bar low must not exceed bar high")
        period = self.period
        index = self.count
        if self.prev_high is None or self.prev_low is None or self.prev_close is None:
            return replace(
                self,
                count=index + 1,
                prev_high=high,
                prev_low=low,
                prev_close=close,
            )
        true_range = max(high - low, abs(high - self.prev_close), abs(low - self.prev_close))
        up = high - self.prev_high
        down = self.prev_low - low
        plus = up if (up > down and up > 0.0) else 0.0
        minus = down if (down > up and down > 0.0) else 0.0
        seed_tr, seed_plus, seed_minus = self.seed_true_range, self.seed_plus, self.seed_minus
        smooth_tr, smooth_plus, smooth_minus = (
            self.smooth_true_range,
            self.smooth_plus,
            self.smooth_minus,
        )
        if index < period:
            # Bars 1 to period - 1 form the seed sums; bar 0 has no true range or movement.
            seed_tr += true_range
            seed_plus += plus
            seed_minus += minus
        alpha = 1.0 / period
        if index == period:
            smooth_tr = (seed_tr - seed_tr / period + true_range) / period
            smooth_plus = (seed_plus - seed_plus / period + plus) / period
            smooth_minus = (seed_minus - seed_minus / period + minus) / period
        elif (
            index > period
            and smooth_tr is not None
            and smooth_plus is not None
            and smooth_minus is not None
        ):
            smooth_tr = smooth_tr + alpha * (true_range - smooth_tr)
            smooth_plus = smooth_plus + alpha * (plus - smooth_plus)
            smooth_minus = smooth_minus + alpha * (minus - smooth_minus)
        plus_di: float | None = None
        minus_di: float | None = None
        dx_seed = self.dx_seed
        adx = self.adx
        if smooth_tr is not None and smooth_plus is not None and smooth_minus is not None:
            plus_di = 100.0 * smooth_plus / smooth_tr if smooth_tr != 0.0 else 0.0
            minus_di = 100.0 * smooth_minus / smooth_tr if smooth_tr != 0.0 else 0.0
            directional_sum = plus_di + minus_di
            dx = (
                100.0 * abs(plus_di - minus_di) / directional_sum if directional_sum != 0.0 else 0.0
            )
            first_adx = 2 * period - 1
            if period <= index <= first_adx:
                dx_seed += dx
            if index == first_adx:
                adx = dx_seed / period
            elif index > first_adx and adx is not None:
                adx = adx + alpha * (dx - adx)
        return StreamingAdx(
            period,
            index + 1,
            high,
            low,
            close,
            seed_tr,
            seed_plus,
            seed_minus,
            smooth_tr,
            smooth_plus,
            smooth_minus,
            dx_seed,
            adx,
            plus_di,
            minus_di,
        )

    @property
    def value(self) -> AdxValues | None:
        """Current ADX, +DI and -DI after the consumed bars.

        Returns:
            None before the first bar; otherwise the three values, NaN where the batch is undefined.
        """
        if self.count == 0:
            return None
        return AdxValues(
            adx=math.nan if self.adx is None else self.adx,
            plus_di=math.nan if self.plus_di is None else self.plus_di,
            minus_di=math.nan if self.minus_di is None else self.minus_di,
        )


def time_features_at(moment: datetime) -> tuple[float, float, float, float]:
    """Cyclical time-of-day and day-of-week encoding of one bar, matching ``time_features``.

    This kernel has no state. Only the hour, minute and weekday are used, as in the batch
    definition, so seconds do not affect the result.

    Args:
        moment: Bar timestamp. Its wall-clock hour, minute and weekday (Monday is 0) are used.

    Returns:
        ``(tod_sin, tod_cos, dow_sin, dow_cos)``.
    """
    hour_min = moment.hour + moment.minute / 60.0
    day = moment.weekday()
    return (
        math.sin(2 * math.pi * hour_min / 24.0),
        math.cos(2 * math.pi * hour_min / 24.0),
        math.sin(2 * math.pi * day / 7.0),
        math.cos(2 * math.pi * day / 7.0),
    )


StateT = TypeVar("StateT")
PayloadT = TypeVar("PayloadT")


class StreamCheckpoints(Generic[StateT]):
    """Append-only snapshots of a streaming state, keyed by strictly increasing bar time.

    The snapshots are the states after each bar. ``invalidate_from`` discards the snapshots at or
    after a corrected bar, so a later replay starts from the last snapshot that the correction did
    not touch.
    """

    __slots__ = ("_keys", "_start", "_states")

    def __init__(self, start: StateT) -> None:
        """Create an empty checkpoint log whose initial state is ``start``.

        Args:
            start: State before the first bar.
        """
        self._start = start
        self._keys: list[int] = []
        self._states: list[StateT] = []

    def __len__(self) -> int:
        """Return the number of recorded snapshots.

        Returns:
            Count of snapshots currently held.
        """
        return len(self._keys)

    @property
    def latest(self) -> StateT:
        """Return the most recent snapshot, or the start state when none is held.

        Returns:
            The state after the last recorded bar.
        """
        return self._states[-1] if self._states else self._start

    def record(self, key: int, state: StateT) -> None:
        """Append the state after the bar at ``key``.

        Args:
            key: Bar time in integer units. Must be greater than every recorded key.
            state: State after consuming that bar.

        Raises:
            ValueError: If ``key`` does not follow the last recorded key (append-only).
        """
        if self._keys and key <= self._keys[-1]:
            raise ValueError(f"checkpoints are append-only: key {key} follows {self._keys[-1]}")
        self._keys.append(key)
        self._states.append(state)

    def state_before(self, key: int) -> StateT:
        """Return the state after the last bar strictly before ``key``.

        Args:
            key: Bar time of the first bar whose state is needed again.

        Returns:
            The last snapshot with a smaller key, or the start state.
        """
        index = bisect.bisect_left(self._keys, key)
        return self._states[index - 1] if index > 0 else self._start

    def invalidate_from(self, key: int) -> None:
        """Discard every snapshot at or after ``key``.

        Args:
            key: Bar time of the corrected bar.
        """
        index = bisect.bisect_left(self._keys, key)
        del self._keys[index:]
        del self._states[index:]


def replay_after_correction(
    checkpoints: StreamCheckpoints[StateT],
    corrected_key: int,
    rows: Iterable[tuple[int, PayloadT]],
    update: Callable[[StateT, PayloadT], StateT],
) -> StateT:
    """Invalidate from a corrected bar and replay the corrected rows from that bar onward.

    The caller supplies every row from ``corrected_key`` to the end of the stream, with corrected
    values. Snapshots before ``corrected_key`` are kept, so the replay costs only the rows after the
    correction.

    Args:
        checkpoints: Checkpoint log to repair in place.
        corrected_key: Bar time of the earliest corrected bar.
        rows: ``(bar time, payload)`` pairs from ``corrected_key`` onward, in time order.
        update: Function that consumes one payload and returns the next state.

    Returns:
        The state after the last replayed row.

    Raises:
        ValueError: If a row precedes ``corrected_key``.
    """
    checkpoints.invalidate_from(corrected_key)
    state = checkpoints.latest
    for key, payload in rows:
        if key < corrected_key:
            raise ValueError(f"replayed row {key} precedes the correction at {corrected_key}")
        state = update(state, payload)
        checkpoints.record(key, state)
    return state


__all__ = [
    "RecursiveMeanState",
    "StreamCheckpoints",
    "StreamingAtr",
    "StreamingAtrNormalizedPrice",
    "StreamingBollinger",
    "StreamingEma",
    "StreamingLogReturns",
    "StreamingMacd",
    "StreamingRealizedVol",
    "StreamingRsi",
    "StreamingStochastic",
    "StreamingVolumeSpike",
    "replay_after_correction",
    "time_features_at",
]
