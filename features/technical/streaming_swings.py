"""Streaming fractal pivots and ATR zigzag swings (CAUSAL-FEATURE-GRAPH item 5).

The batch definitions are :func:`features.technical.swings.detect_pivots` and
:func:`features.technical.swings.detect_swings`. A fractal pivot at bar ``i`` is confirmed at bar
``i + right``; the zigzag consumes the pivot confirmed at a bar, that bar's close and its ATR. Both
kernels therefore advance one completed bar at a time, and the state after bar ``t`` depends only on
bars ``0..t``. :func:`run_streaming_swings` drives the kernels over a frame and returns the same
columns and values as ``detect_swings(df, detect_pivots(df, left, right), atr=atr, atr_mult=...)``.

:func:`swing_frame` selects the engine for a feature block. ``"batch"`` is the reference definition
and ``"streaming"`` is this kernel; the feature builder defaults to ``"batch"``.

Scope: pivots and zigzag. The structure kernels that consume this frame (classification, swing
features and history, retained levels, candidate levels and BOS) are streamed in
:mod:`features.technical.streaming_structure`; the structure blocks select them with the same
``swing_engine`` value. The batch definitions of those kernels consume the frame of either engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from features.technical.streaming_atr import atr_streaming
from features.technical.swings import detect_pivots, detect_swings

NAN = float("nan")
SWING_ENGINES: tuple[str, ...] = ("batch", "streaming")
SWING_COLUMNS: tuple[str, ...] = (
    "swing_high_event",
    "swing_high_price",
    "swing_high_extreme",
    "swing_high_location",
    "swing_low_event",
    "swing_low_price",
    "swing_low_extreme",
    "swing_low_location",
)


@dataclass(frozen=True)
class PivotPoint:
    """A confirmed fractal pivot.

    Attributes:
        price: The pivot's extreme wick (high for a high pivot, low for a low pivot).
        location: Position of the pivot bar in the stream, counted from the first bar.
    """

    price: float
    location: int


@dataclass(frozen=True)
class PivotStep:
    """The pivots confirmed by one bar.

    Attributes:
        high: The confirmed high pivot, or None.
        low: The confirmed low pivot, or None.
    """

    high: PivotPoint | None
    low: PivotPoint | None


@dataclass(frozen=True)
class StreamingPivots:
    """Fractal pivot detector: the last ``left + right + 1`` bars of (high, low).

    Attributes:
        left: Bars before the pivot that must be strictly lower (high) or higher (low).
        right: Confirmation bars after the pivot.
        window: The most recent ``(high, low)`` pairs, at most ``left + right + 1`` of them.
        count: Number of bars consumed.
    """

    left: int
    right: int
    window: tuple[tuple[float, float], ...]
    count: int

    @classmethod
    def start(cls, left: int, right: int) -> StreamingPivots:
        """Return an empty detector.

        Args:
            left: Bars before the pivot, at least 1.
            right: Confirmation bars after the pivot, at least 1.

        Returns:
            A detector that has consumed no bars.

        Raises:
            ValueError: If ``left`` or ``right`` is below 1.
        """
        if left < 1 or right < 1:
            raise ValueError("left and right must be at least 1")
        return cls(left, right, (), 0)

    def update(self, high: float, low: float) -> tuple[StreamingPivots, PivotStep]:
        """Consume one completed bar and return the pivots it confirms.

        Args:
            high: Bar high.
            low: Bar low.

        Returns:
            The next detector state, and the pivot step of this bar. The bar confirms the pivot at
            the bar ``right`` positions earlier, when that bar has ``left`` bars before it.
        """
        size = self.left + self.right + 1
        window = (*self.window, (float(high), float(low)))[-size:]
        count = self.count + 1
        nxt = StreamingPivots(self.left, self.right, window, count)
        if len(window) < size:
            return nxt, PivotStep(None, None)
        centre = window[self.left]
        left_highs = np.array([w[0] for w in window[: self.left]], dtype=float)
        right_highs = np.array([w[0] for w in window[self.left + 1 :]], dtype=float)
        left_lows = np.array([w[1] for w in window[: self.left]], dtype=float)
        right_lows = np.array([w[1] for w in window[self.left + 1 :]], dtype=float)
        location = count - 1 - self.right
        high_pivot = None
        if centre[0] > left_highs.max() and centre[0] > right_highs.max():
            high_pivot = PivotPoint(price=centre[0], location=location)
        low_pivot = None
        if centre[1] < left_lows.min() and centre[1] < right_lows.min():
            low_pivot = PivotPoint(price=centre[1], location=location)
        return nxt, PivotStep(high_pivot, low_pivot)


@dataclass(frozen=True)
class SwingCandidate:
    """A zigzag candidate awaiting reversal confirmation.

    Attributes:
        price: Candidate pivot price.
        extreme: Candidate extreme, equal to the price for a fractal pivot.
        location: Pivot location in the stream.
        atr: ATR frozen at the candidate's confirmation bar; 0 when that ATR is not finite.
    """

    price: float
    extreme: float
    location: float
    atr: float


@dataclass(frozen=True)
class SwingRow:
    """The swing columns of one bar: events, and the last accepted swing per side.

    Attributes:
        high_event: A high swing was accepted on this bar.
        high: Last accepted high swing ``(price, extreme, location)``, NaN before the first.
        low_event: A low swing was accepted on this bar.
        low: Last accepted low swing ``(price, extreme, location)``, NaN before the first.
    """

    high_event: bool
    high: tuple[float, float, float]
    low_event: bool
    low: tuple[float, float, float]


_NO_SWING = (NAN, NAN, NAN)


@dataclass(frozen=True)
class StreamingSwings:
    """ATR zigzag over confirmed fractal pivots, as ``detect_swings`` with a streamed ATR.

    Attributes:
        atr_mult: Reversal threshold in ATR units; 0 accepts on the first close past the candidate.
        pivots: The fractal pivot detector.
        candidate_high: Pending high candidate, or None.
        candidate_low: Pending low candidate, or None.
        last_side: 1 after an accepted high, -1 after an accepted low, 0 before any.
        accepted_high: Last accepted high swing.
        accepted_low: Last accepted low swing.
    """

    atr_mult: float
    pivots: StreamingPivots
    candidate_high: SwingCandidate | None
    candidate_low: SwingCandidate | None
    last_side: int
    accepted_high: tuple[float, float, float]
    accepted_low: tuple[float, float, float]

    @classmethod
    def start(cls, left: int, right: int, atr_mult: float) -> StreamingSwings:
        """Return an empty zigzag over pivots with the given fractal settings.

        Args:
            left: Fractal bars before the pivot.
            right: Fractal confirmation bars.
            atr_mult: Reversal threshold in ATR units.

        Returns:
            A zigzag that has consumed no bars.
        """
        return cls(
            float(atr_mult),
            StreamingPivots.start(left, right),
            None,
            None,
            0,
            _NO_SWING,
            _NO_SWING,
        )

    def update(
        self, high: float, low: float, close: float, atr: float
    ) -> tuple[StreamingSwings, SwingRow]:
        """Consume one completed bar and return the swing row of that bar.

        Args:
            high: Bar high.
            low: Bar low.
            close: Bar close, used for the reversal test.
            atr: ATR of this bar, frozen into a candidate created on this bar. Non-finite values
                count as 0, as the batch definition does.

        Returns:
            The next zigzag state, and the swing row of this bar.
        """
        pivots, step = self.pivots.update(high, low)
        atr_now = float(atr) if math.isfinite(atr) else 0.0
        cand_h, cand_l, last_side = self.candidate_high, self.candidate_low, self.last_side

        if step.high is not None and last_side != 1:
            candidate = SwingCandidate(
                price=step.high.price,
                extreme=step.high.price,
                location=float(step.high.location),
                atr=atr_now,
            )
            if cand_h is None or candidate.extreme >= cand_h.extreme:
                cand_h = candidate
        if step.low is not None and last_side != -1:
            candidate = SwingCandidate(
                price=step.low.price,
                extreme=step.low.price,
                location=float(step.low.location),
                atr=atr_now,
            )
            if cand_l is None or candidate.extreme <= cand_l.extreme:
                cand_l = candidate

        accepted_high, accepted_low = self.accepted_high, self.accepted_low
        high_event = False
        low_event = False
        if cand_h is not None and last_side != 1:
            threshold = self.atr_mult * cand_h.atr
            if threshold <= 0.0 or close <= cand_h.price - threshold:
                high_event = True
                accepted_high = (cand_h.price, cand_h.extreme, cand_h.location)
                last_side = 1
                cand_h = None
        # The batch definition skips the low reversal test on a bar that accepted a high.
        if not high_event and cand_l is not None and last_side != -1:
            threshold = self.atr_mult * cand_l.atr
            if threshold <= 0.0 or close >= cand_l.price + threshold:
                low_event = True
                accepted_low = (cand_l.price, cand_l.extreme, cand_l.location)
                last_side = -1
                cand_l = None

        nxt = StreamingSwings(
            self.atr_mult,
            pivots,
            cand_h,
            cand_l,
            last_side,
            accepted_high,
            accepted_low,
        )
        return nxt, SwingRow(high_event, accepted_high, low_event, accepted_low)


def run_streaming_swings(
    bars: pd.DataFrame,
    atr: pd.Series | npt.NDArray[np.float64],
    *,
    left: int,
    right: int,
    atr_mult: float,
) -> pd.DataFrame:
    """Drive the streaming zigzag over a bar frame and return the batch-shaped swing frame.

    Args:
        bars: OHLC frame with ``high``, ``low`` and ``close`` and a datetime index.
        atr: ATR per bar, aligned to ``bars`` by position.
        left: Fractal bars before the pivot.
        right: Fractal confirmation bars.
        atr_mult: Reversal threshold in ATR units.

    Returns:
        The eight swing columns of ``detect_swings`` on the index of ``bars``: boolean events and
        float64 last-accepted prices, extremes and locations.

    Raises:
        ValueError: If the ATR length differs from the bars or the fractal settings are below 1.
    """
    highs = bars["high"].to_numpy(dtype=float)
    lows = bars["low"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    atrs = np.asarray(atr, dtype=float)
    if len(atrs) != len(bars):
        raise ValueError("atr must have one value per bar")
    state = StreamingSwings.start(left, right, atr_mult)
    n = len(bars)
    out = np.empty((n, 8), dtype=float)
    events = np.zeros((n, 2), dtype=bool)
    for t in range(n):
        state, row = state.update(highs[t], lows[t], closes[t], atrs[t])
        events[t, 0] = row.high_event
        events[t, 1] = row.low_event
        out[t, 0:3] = row.high
        out[t, 4:7] = row.low
    frame = pd.DataFrame(
        {
            "swing_high_event": events[:, 0],
            "swing_high_price": out[:, 0],
            "swing_high_extreme": out[:, 1],
            "swing_high_location": out[:, 2],
            "swing_low_event": events[:, 1],
            "swing_low_price": out[:, 4],
            "swing_low_extreme": out[:, 5],
            "swing_low_location": out[:, 6],
        },
        index=bars.index,
    )
    return frame[list(SWING_COLUMNS)]


def checked_swing_engine(engine: str) -> str:
    """Return ``engine`` if it names a swing engine.

    Args:
        engine: ``"batch"`` or ``"streaming"``.

    Returns:
        The same engine name.

    Raises:
        ValueError: If the name is not a swing engine.
    """
    if engine not in SWING_ENGINES:
        raise ValueError(f"unknown swing engine {engine!r}; expected one of {SWING_ENGINES}")
    return engine


def swing_frame(
    bars: pd.DataFrame,
    *,
    left: int,
    right: int,
    atr_mult: float,
    engine: str = "batch",
) -> pd.DataFrame:
    """Return the eight swing columns of ``bars`` from the selected engine.

    The batch engine is ``detect_swings(bars, detect_pivots(bars, left, right), atr_mult=...)``, in
    which ``detect_swings`` computes ATR(14) itself. The streaming engine runs
    :func:`run_streaming_swings` on that same ATR(14), so the two frames are equal row by row.

    Args:
        bars: OHLC frame with ``high``, ``low`` and ``close`` and a datetime index.
        left: Fractal bars before the pivot.
        right: Fractal confirmation bars.
        atr_mult: Reversal threshold in ATR units.
        engine: ``"batch"`` (reference) or ``"streaming"``.

    Returns:
        The swing columns of ``detect_swings`` on the index of ``bars``.

    Raises:
        ValueError: If the engine is unknown, or the fractal settings are below 1 when streaming.
    """
    if checked_swing_engine(engine) == "batch":
        pivots = detect_pivots(bars, left=left, right=right)
        return detect_swings(bars, pivots, atr_mult=atr_mult)[list(SWING_COLUMNS)]
    return run_streaming_swings(
        bars, atr_streaming(bars, period=14), left=left, right=right, atr_mult=atr_mult
    )


__all__ = [
    "SWING_ENGINES",
    "PivotPoint",
    "PivotStep",
    "StreamingPivots",
    "StreamingSwings",
    "SwingCandidate",
    "SwingRow",
    "checked_swing_engine",
    "run_streaming_swings",
    "swing_frame",
]
