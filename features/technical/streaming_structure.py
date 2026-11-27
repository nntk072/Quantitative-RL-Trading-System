"""Streaming structure kernels after the swing frame (CAUSAL-FEATURE-GRAPH item 5).

The batch definitions are :func:`features.technical.swings.classify_structure`,
:func:`features.technical.swings.swing_features`, :func:`features.technical.swings.swing_history`,
:func:`features.technical.swings.retained_swing_levels`,
:func:`features.technical.swings.recent_unswept_swing_candidates` and
:func:`features.context.liquidity.detect_bos`. Each is a sequential recursion over bars: the row at bar
``t`` reads the swing row and the bar at ``t`` together with the state that earlier bars left behind.
Each kernel here keeps that state explicitly, consumes one bar at a time, and performs the same float
operations in the same order, so its frame equals the batch frame column for column, value for value.

The kernels consume the swing frame of either engine (see
:func:`features.technical.streaming_swings.swing_frame`). Candidate pivot times are read from the bar at
the pivot location, which is an earlier bar, and from the bar at confirmation, which is the current one.
No kernel reads a later bar.

The swing ATR(14) used by :func:`swing_features_streaming` when no ATR is passed is the streamed ATR
of :mod:`features.technical.streaming_atr`, which equals the batch ``atr`` column bit for bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from features.technical.streaming_atr import atr_streaming
from features.technical.swings import MAX_RETAINED_LEVELS

NAN = float("nan")
_BOS_COLUMNS = ("bos_up", "bos_down", "bos_up_level", "bos_down_level")


def _nan_min(a: float, b: float) -> float:
    """Return the smaller of two values, skipping a NaN operand as pandas ``min`` does.

    Args:
        a: First value.
        b: Second value.

    Returns:
        The smaller finite value, or NaN when both are NaN.
    """
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return a if a <= b else b


def _check_same_index(left: pd.DataFrame, right: pd.DataFrame) -> None:
    """Refuse frames whose indexes differ, since the kernels pair rows by position.

    Args:
        left: First frame.
        right: Second frame.

    Raises:
        ValueError: If the indexes are not identical.
    """
    if not left.index.equals(right.index):
        raise ValueError("the streaming structure kernels need identical indexes")


# --- HH/HL/LH/LL classification -------------------------------------------------------------


@dataclass(frozen=True)
class StructureLabel:
    """The structure flags of one bar.

    Attributes:
        label: ``"HH"``, ``"HL"``, ``"LH"`` or ``"LL"`` for the swing on this bar, else ``""``.
        hh: 1.0 when this bar's high swing is a higher high.
        hl: 1.0 when this bar's low swing is a higher low.
        lh: 1.0 when this bar's high swing is a lower high.
        ll: 1.0 when this bar's low swing is a lower low.
    """

    label: str
    hh: float
    hl: float
    lh: float
    ll: float


@dataclass(frozen=True)
class StreamingStructure:
    """Classify each accepted swing against the previous accepted swing on its side.

    Attributes:
        prev_high: Price of the last accepted high swing, NaN before the first.
        prev_low: Price of the last accepted low swing, NaN before the first.
    """

    prev_high: float = NAN
    prev_low: float = NAN

    def update(
        self, high_event: bool, high_price: float, low_event: bool, low_price: float
    ) -> tuple[StreamingStructure, StructureLabel]:
        """Consume one bar's swing events and return the label of that bar.

        Args:
            high_event: A high swing was accepted on this bar.
            high_price: Accepted high price on this bar (the swing's price, not its extreme).
            low_event: A low swing was accepted on this bar.
            low_price: Accepted low price on this bar.

        Returns:
            The next state and the structure flags of this bar.
        """
        label = ""
        hh = hl = lh = ll = 0.0
        prev_h, prev_l = self.prev_high, self.prev_low
        if high_event:
            if math.isfinite(prev_h):
                if high_price > prev_h:
                    label, hh = "HH", 1.0
                elif high_price < prev_h:
                    label, lh = "LH", 1.0
            prev_h = high_price
        if low_event:
            if math.isfinite(prev_l):
                if low_price > prev_l:
                    label, hl = "HL", 1.0
                elif low_price < prev_l:
                    label, ll = "LL", 1.0
            prev_l = low_price
        return StreamingStructure(prev_h, prev_l), StructureLabel(label, hh, hl, lh, ll)


def classify_structure_streaming(swings: pd.DataFrame) -> pd.DataFrame:
    """Classify accepted swings as HH/HL/LH/LL, row for row, as ``classify_structure`` does.

    Args:
        swings: Swing frame of either engine.

    Returns:
        Frame with ``structure`` (string) plus the one-hot HH/HL/LH/LL flags.
    """
    n = len(swings)
    ev_h = swings["swing_high_event"].to_numpy(dtype=bool)
    ev_l = swings["swing_low_event"].to_numpy(dtype=bool)
    px_h = swings["swing_high_price"].to_numpy(dtype=float)
    px_l = swings["swing_low_price"].to_numpy(dtype=float)
    labels = np.empty(n, dtype=object)
    flags = np.zeros((n, 4))
    state = StreamingStructure()
    for t in range(n):
        state, row = state.update(bool(ev_h[t]), float(px_h[t]), bool(ev_l[t]), float(px_l[t]))
        labels[t] = row.label
        flags[t] = (row.hh, row.hl, row.lh, row.ll)
    return pd.DataFrame(
        {
            "structure": labels,
            "hh": flags[:, 0],
            "hl": flags[:, 1],
            "lh": flags[:, 2],
            "ll": flags[:, 3],
        },
        index=swings.index,
    )


# --- Swing features -------------------------------------------------------------------------


@dataclass(frozen=True)
class SwingFeatureValues:
    """The continuous swing features of one bar.

    Attributes:
        dist_to_last_high_atr: Distance from close to the last high, in ATR.
        dist_to_last_low_atr: Distance from the last low to close, in ATR.
        dist_to_nearest_swing_atr: The nearer of the two distances, absolute, in ATR.
        last_swing_side: 1.0 after a high swing, -1.0 after a low swing, carried forward.
        last_swing_size_atr: Range between the last high and last low, in ATR.
        bars_since_last_swing: Bars since the latest swing, capped at the window, over the window.
    """

    dist_to_last_high_atr: float
    dist_to_last_low_atr: float
    dist_to_nearest_swing_atr: float
    last_swing_side: float
    last_swing_size_atr: float
    bars_since_last_swing: float


@dataclass(frozen=True)
class StreamingSwingFeatures:
    """Carry the last swing side and the bars since the last high and low swing.

    Attributes:
        obs_window: Maximum bar age used to normalize the time since the latest swing, at least 1.
        last_side: Side of the last swing, NaN before the first.
        bars_since_high: Bars since the last accepted high, NaN before the first.
        bars_since_low: Bars since the last accepted low, NaN before the first.
    """

    obs_window: int
    last_side: float = NAN
    bars_since_high: float = NAN
    bars_since_low: float = NAN

    @classmethod
    def start(cls, obs_window: int) -> StreamingSwingFeatures:
        """Return the state before the first bar.

        Args:
            obs_window: Observation window in bars; values below 1 act as 1.

        Returns:
            A state with no swings.
        """
        return cls(max(int(obs_window), 1))

    def update(
        self,
        *,
        high_event: bool,
        low_event: bool,
        close: float,
        atr_value: float,
        last_high: float,
        last_low: float,
    ) -> tuple[StreamingSwingFeatures, SwingFeatureValues]:
        """Consume one bar and return its swing features.

        Args:
            high_event: A high swing was accepted on this bar.
            low_event: A low swing was accepted on this bar.
            close: Bar close.
            atr_value: ATR(14) of this bar; a value that is not positive makes the ATR features NaN.
            last_high: Extreme of the last accepted high, as of this bar.
            last_low: Extreme of the last accepted low, as of this bar.

        Returns:
            The next state and the features of this bar.
        """
        atr_safe = atr_value if atr_value > 0 else NAN
        dist_h = (last_high - close) / atr_safe
        dist_l = (close - last_low) / atr_safe
        nearest = _nan_min(abs(dist_h), abs(dist_l))
        size = abs(last_high - last_low) / atr_safe
        side_raw: float | None = None
        if high_event:
            side_raw = 1.0
        if low_event:
            side_raw = -1.0
        side = self.last_side if side_raw is None else side_raw
        since_h = 0.0 if high_event else self.bars_since_high + 1.0
        since_l = 0.0 if low_event else self.bars_since_low + 1.0
        since_raw = _nan_min(since_h, since_l)
        window = float(self.obs_window)
        since = NAN if math.isnan(since_raw) else min(since_raw, window) / window
        nxt = StreamingSwingFeatures(self.obs_window, side, since_h, since_l)
        return nxt, SwingFeatureValues(dist_h, dist_l, nearest, side, size, since)


def swing_features_streaming(
    df: pd.DataFrame,
    swings: pd.DataFrame,
    structure: pd.DataFrame,
    atr: pd.Series | None = None,
    obs_window: int = 60,
) -> pd.DataFrame:
    """Causal continuous swing features, row for row, as ``swing_features`` computes them.

    Args:
        df: OHLC frame.
        swings: Swing frame of either engine, on the index of ``df``.
        structure: Output of :func:`classify_structure_streaming` (or ``classify_structure``).
        atr: ATR(14) series aligned to ``df``; computed with the batch ``atr`` when None.
        obs_window: Maximum bar age used to normalize time since the latest swing.

    Returns:
        The twelve swing feature columns of ``swing_features``, on the index of ``df``.
    """
    if atr is None:
        atr_values = atr_streaming(df, period=14)
    else:
        atr_values = atr.reindex(df.index).to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    last_h = swings["swing_high_extreme"].to_numpy(dtype=float)
    last_l = swings["swing_low_extreme"].to_numpy(dtype=float)
    ev_h = swings["swing_high_event"].to_numpy(dtype=bool)
    ev_l = swings["swing_low_event"].to_numpy(dtype=bool)
    n = len(df)
    out = np.empty((n, 6))
    state = StreamingSwingFeatures.start(obs_window)
    for t in range(n):
        state, row = state.update(
            high_event=bool(ev_h[t]),
            low_event=bool(ev_l[t]),
            close=float(close[t]),
            atr_value=float(atr_values[t]),
            last_high=float(last_h[t]),
            last_low=float(last_l[t]),
        )
        out[t] = (
            row.dist_to_last_high_atr,
            row.dist_to_last_low_atr,
            row.dist_to_nearest_swing_atr,
            row.last_swing_side,
            row.last_swing_size_atr,
            row.bars_since_last_swing,
        )
    return pd.DataFrame(
        {
            "dist_to_last_high_atr": out[:, 0],
            "dist_to_last_low_atr": out[:, 1],
            "dist_to_nearest_swing_atr": out[:, 2],
            "last_swing_side": out[:, 3],
            "last_swing_size_atr": out[:, 4],
            "bars_since_last_swing": out[:, 5],
            "hh": structure["hh"].to_numpy(dtype=float),
            "hl": structure["hl"].to_numpy(dtype=float),
            "lh": structure["lh"].to_numpy(dtype=float),
            "ll": structure["ll"].to_numpy(dtype=float),
            "swing_high_event": swings["swing_high_event"].to_numpy(dtype=float),
            "swing_low_event": swings["swing_low_event"].to_numpy(dtype=float),
        },
        index=df.index,
    )


# --- Swing history --------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamingSwingHistory:
    """The last ``n`` accepted swing extremes per side, most recent first.

    Attributes:
        n: Number of swings kept per side, at least 1.
        highs: Accepted high extremes, oldest first, at most ``n``.
        lows: Accepted low extremes, oldest first, at most ``n``.
    """

    n: int
    highs: tuple[float, ...] = ()
    lows: tuple[float, ...] = ()

    @classmethod
    def start(cls, n: int) -> StreamingSwingHistory:
        """Return the state before the first bar.

        Args:
            n: Swings kept per side; values below 1 act as 1.

        Returns:
            A state with no swings.
        """
        return cls(max(int(n), 1))

    def update(
        self,
        *,
        high_event: bool,
        high_extreme: float,
        low_event: bool,
        low_extreme: float,
    ) -> tuple[StreamingSwingHistory, tuple[tuple[float, ...], tuple[float, ...]]]:
        """Consume one bar and return the history after it.

        Args:
            high_event: A high swing was accepted on this bar.
            high_extreme: Extreme of the accepted high on this bar.
            low_event: A low swing was accepted on this bar.
            low_extreme: Extreme of the accepted low on this bar.

        Returns:
            The next state, and the high and low histories, most recent first, padded with NaN.
        """
        highs, lows = self.highs, self.lows
        if high_event and math.isfinite(high_extreme):
            highs = (*highs, float(high_extreme))[-self.n :]
        if low_event and math.isfinite(low_extreme):
            lows = (*lows, float(low_extreme))[-self.n :]
        recent_h = tuple(reversed(highs)) + (NAN,) * (self.n - len(highs))
        recent_l = tuple(reversed(lows)) + (NAN,) * (self.n - len(lows))
        return StreamingSwingHistory(self.n, highs, lows), (recent_h, recent_l)


def swing_history_streaming(swings: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Last ``n`` accepted swing extremes per side, row for row, as ``swing_history`` returns them.

    Args:
        swings: Swing frame of either engine.
        n: Swings kept per side.

    Returns:
        Columns ``swing_high_1..n`` and ``swing_low_1..n``, the most recent first, NaN before a swing.
    """
    state = StreamingSwingHistory.start(n)
    size = state.n
    ev_h = swings["swing_high_event"].to_numpy(dtype=bool)
    ev_l = swings["swing_low_event"].to_numpy(dtype=bool)
    ext_h = swings["swing_high_extreme"].to_numpy(dtype=float)
    ext_l = swings["swing_low_extreme"].to_numpy(dtype=float)
    m = len(swings)
    hist_h = np.full((m, size), NAN)
    hist_l = np.full((m, size), NAN)
    for t in range(m):
        state, (recent_h, recent_l) = state.update(
            high_event=bool(ev_h[t]),
            high_extreme=float(ext_h[t]),
            low_event=bool(ev_l[t]),
            low_extreme=float(ext_l[t]),
        )
        hist_h[t] = recent_h
        hist_l[t] = recent_l
    columns: dict[str, npt.NDArray[np.float64]] = {}
    for i in range(size):
        columns[f"swing_high_{i + 1}"] = hist_h[:, i]
        columns[f"swing_low_{i + 1}"] = hist_l[:, i]
    return pd.DataFrame(columns, index=swings.index)


# --- Retained (unswept) levels --------------------------------------------------------------

_Level = tuple[float, float, bool]


@dataclass(frozen=True)
class RetainedRow:
    """The retained-level state of one bar, after any sweep on the bar.

    Attributes:
        n_highs: Retained high levels after the cap.
        n_lows: Retained low levels after the cap.
        swept_high: High level swept on this bar, else NaN.
        swept_low: Low level swept on this bar, else NaN.
        swept_high_loc: Pivot location of the swept high, else NaN.
        swept_low_loc: Pivot location of the swept low, else NaN.
        highs: Retained high levels as ``(level, pivot location)``, oldest first.
        lows: Retained low levels as ``(level, pivot location)``, oldest first.
    """

    n_highs: int
    n_lows: int
    swept_high: float
    swept_low: float
    swept_high_loc: float
    swept_low_loc: float
    highs: tuple[tuple[float, float], ...]
    lows: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class StreamingRetainedLevels:
    """Confirmed swing levels still unswept, per side, at most ``max_levels`` each.

    Attributes:
        max_levels: Cap on retained levels per side, at least 1.
        highs: Retained high levels ``(level, pivot location, swept flag)``, oldest first.
        lows: Retained low levels ``(level, pivot location, swept flag)``, oldest first.
    """

    max_levels: int
    highs: tuple[_Level, ...] = ()
    lows: tuple[_Level, ...] = ()

    @classmethod
    def start(cls, max_levels: int = MAX_RETAINED_LEVELS) -> StreamingRetainedLevels:
        """Return the state before the first bar.

        Args:
            max_levels: Cap on retained levels per side; values below 1 act as 1.

        Returns:
            A state with no levels.
        """
        return cls(max(int(max_levels), 1))

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        high_event: bool,
        high_level: float,
        high_loc: float,
        low_event: bool,
        low_level: float,
        low_loc: float,
    ) -> tuple[StreamingRetainedLevels, RetainedRow]:
        """Consume one bar: add confirmed swings, invalidate on close, record wick sweeps.

        Args:
            high: Bar high.
            low: Bar low.
            close: Bar close.
            high_event: A high swing was accepted on this bar.
            high_level: Extreme of the accepted high.
            high_loc: Pivot location of the accepted high.
            low_event: A low swing was accepted on this bar.
            low_level: Extreme of the accepted low.
            low_loc: Pivot location of the accepted low.

        Returns:
            The next state and the retained-level row of this bar.
        """
        highs: list[_Level] = list(self.highs)
        lows: list[_Level] = list(self.lows)
        if high_event and math.isfinite(high_level) and math.isfinite(high_loc):
            highs.append((float(high_level), float(high_loc), False))
        if low_event and math.isfinite(low_level) and math.isfinite(low_loc):
            lows.append((float(low_level), float(low_loc), False))

        # A body close through a level invalidates it; the surviving levels carry no swept flag.
        highs = [(lv, lc, close > lv) for lv, lc, _ in highs]
        lows = [(lv, lc, close < lv) for lv, lc, _ in lows]
        highs = [item for item in highs if not item[2]]
        lows = [item for item in lows if not item[2]]

        swept_h = swept_h_loc = NAN
        for i, (lv, lc, swept) in enumerate(highs):
            if not swept and high > lv:
                swept_h, swept_h_loc = lv, lc
                highs[i] = (lv, lc, True)
                break
        swept_l = swept_l_loc = NAN
        for i, (lv, lc, swept) in enumerate(lows):
            if not swept and low < lv:
                swept_l, swept_l_loc = lv, lc
                lows[i] = (lv, lc, True)
                break

        if len(highs) > self.max_levels:
            highs = highs[-self.max_levels :]
        if len(lows) > self.max_levels:
            lows = lows[-self.max_levels :]

        row = RetainedRow(
            n_highs=len(highs),
            n_lows=len(lows),
            swept_high=swept_h,
            swept_low=swept_l,
            swept_high_loc=swept_h_loc,
            swept_low_loc=swept_l_loc,
            highs=tuple((lv, lc) for lv, lc, _ in highs),
            lows=tuple((lv, lc) for lv, lc, _ in lows),
        )
        return StreamingRetainedLevels(self.max_levels, tuple(highs), tuple(lows)), row


def retained_swing_levels_streaming(
    swings: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    max_levels: int = MAX_RETAINED_LEVELS,
) -> pd.DataFrame:
    """Retained unswept swing levels, row for row, as ``retained_swing_levels`` returns them.

    Args:
        swings: Swing frame of either engine, on the index of ``bars``.
        bars: OHLC frame with ``high``, ``low`` and ``close``.
        max_levels: Cap on retained levels per side.

    Returns:
        The columns of ``retained_swing_levels``, in the same order.
    """
    _check_same_index(swings, bars)
    state = StreamingRetainedLevels.start(max_levels)
    k = state.max_levels
    n = len(swings)
    ev_h = swings["swing_high_event"].to_numpy(dtype=bool)
    ev_l = swings["swing_low_event"].to_numpy(dtype=bool)
    lv_h = swings["swing_high_extreme"].to_numpy(dtype=float)
    lv_l = swings["swing_low_extreme"].to_numpy(dtype=float)
    loc_h = swings["swing_high_location"].to_numpy(dtype=float)
    loc_l = swings["swing_low_location"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)

    out_h = np.full((n, k), NAN)
    out_l = np.full((n, k), NAN)
    out_loc_h = np.full((n, k), NAN)
    out_loc_l = np.full((n, k), NAN)
    n_h = np.zeros(n, dtype=int)
    n_l = np.zeros(n, dtype=int)
    swept_h = np.full(n, NAN)
    swept_l = np.full(n, NAN)
    swept_h_loc = np.full(n, NAN)
    swept_l_loc = np.full(n, NAN)
    for t in range(n):
        state, row = state.update(
            high=float(high[t]),
            low=float(low[t]),
            close=float(close[t]),
            high_event=bool(ev_h[t]),
            high_level=float(lv_h[t]),
            high_loc=float(loc_h[t]),
            low_event=bool(ev_l[t]),
            low_level=float(lv_l[t]),
            low_loc=float(loc_l[t]),
        )
        n_h[t], n_l[t] = row.n_highs, row.n_lows
        swept_h[t], swept_l[t] = row.swept_high, row.swept_low
        swept_h_loc[t], swept_l_loc[t] = row.swept_high_loc, row.swept_low_loc
        for i, (level, loc) in enumerate(row.highs):
            out_h[t, i], out_loc_h[t, i] = level, loc
        for i, (level, loc) in enumerate(row.lows):
            out_l[t, i], out_loc_l[t, i] = level, loc

    cols: dict[str, npt.NDArray[Any]] = {
        "n_retained_highs": n_h,
        "n_retained_lows": n_l,
        "swept_high": swept_h,
        "swept_low": swept_l,
        "swept_high_loc": swept_h_loc,
        "swept_low_loc": swept_l_loc,
    }
    for i in range(k):
        cols[f"retained_high_{i + 1}"] = out_h[:, i]
        cols[f"retained_low_{i + 1}"] = out_l[:, i]
        cols[f"retained_high_{i + 1}_loc"] = out_loc_h[:, i]
        cols[f"retained_low_{i + 1}_loc"] = out_loc_l[:, i]
    return pd.DataFrame(cols, index=swings.index)


# --- Recent unswept candidates --------------------------------------------------------------


@dataclass(frozen=True)
class CandidateRecord:
    """A confirmed swing candidate awaiting a sweep.

    Attributes:
        price: Candidate price.
        pivot_time_ms: Epoch milliseconds of the pivot bar.
        confirmed_index: Row at which the swing was accepted.
        confirmed_at_ms: Epoch milliseconds of that row's close plus the confirmation delay.
    """

    price: float
    pivot_time_ms: float
    confirmed_index: int
    confirmed_at_ms: float


@dataclass(frozen=True)
class CandidateRows:
    """The candidates kept after one bar, newest last.

    Attributes:
        highs: Kept high candidates, oldest first.
        lows: Kept low candidates, oldest first.
    """

    highs: tuple[CandidateRecord, ...]
    lows: tuple[CandidateRecord, ...]


@dataclass(frozen=True)
class StreamingCandidates:
    """Recent confirmed, unswept swing candidates per side, newest slot first when exposed.

    Attributes:
        count: Candidates kept per side.
        price_increment: Tick size for de-duplication, or None to compare raw prices.
        confirmation_delay_ms: Delay from the swing bar's start to its completed-bar confirmation.
        highs: Kept high candidates, oldest first.
        lows: Kept low candidates, oldest first.
    """

    count: int
    price_increment: float | None
    confirmation_delay_ms: int
    highs: tuple[CandidateRecord, ...] = ()
    lows: tuple[CandidateRecord, ...] = ()

    @classmethod
    def start(
        cls,
        count: int = 3,
        *,
        price_increment: float | None = None,
        confirmation_delay_ms: int = 0,
    ) -> StreamingCandidates:
        """Return the state before the first bar.

        Args:
            count: Candidates kept per side, at least 1.
            price_increment: Optional tick size; finite and positive when given.
            confirmation_delay_ms: Nonnegative confirmation delay in milliseconds.

        Returns:
            A state with no candidates.

        Raises:
            ValueError: If an argument is outside its range.
        """
        if count < 1:
            raise ValueError("count must be at least one")
        if price_increment is not None and (
            not np.isfinite(price_increment) or price_increment <= 0
        ):
            raise ValueError("price_increment must be finite and positive")
        if confirmation_delay_ms < 0:
            raise ValueError("confirmation_delay_ms must be nonnegative")
        return cls(int(count), price_increment, int(confirmation_delay_ms))

    def _tick_key(self, price: float) -> int | float:
        """Return the tick coordinate of a price, or the raw price without a tick.

        Args:
            price: Candidate price.

        Returns:
            Integer tick coordinate, or the price itself.
        """
        if self.price_increment is None:
            return price
        return int(np.rint(price / self.price_increment))

    def _add_distinct(
        self, candidates: list[CandidateRecord], candidate: CandidateRecord
    ) -> list[CandidateRecord]:
        """Keep the newest confirmed candidate at each price level.

        Args:
            candidates: Existing candidates on one side.
            candidate: Newly confirmed candidate.

        Returns:
            Candidates with older representatives of the same level removed, the new one last.
        """
        key = self._tick_key(candidate.price)
        kept = [item for item in candidates if self._tick_key(item.price) != key]
        kept.append(candidate)
        return kept

    def update(
        self,
        *,
        index: int,
        close: float,
        high_candidate: tuple[float, float] | None,
        low_candidate: tuple[float, float] | None,
        confirmed_at_ms: float,
    ) -> tuple[StreamingCandidates, CandidateRows]:
        """Consume one bar: add its confirmed swings, drop swept candidates, keep the newest.

        Args:
            index: Row number of this bar, counted from the first bar.
            close: Bar close, which sweeps a candidate when it closes through the level.
            high_candidate: ``(price, pivot time ms)`` of a high swing accepted on this bar, or None.
            low_candidate: ``(price, pivot time ms)`` of a low swing accepted on this bar, or None.
            confirmed_at_ms: Epoch milliseconds of this bar's confirmation instant.

        Returns:
            The next state and the candidates kept after this bar.
        """
        highs = list(self.highs)
        lows = list(self.lows)
        if high_candidate is not None:
            highs = self._add_distinct(
                highs,
                CandidateRecord(high_candidate[0], high_candidate[1], index, confirmed_at_ms),
            )
        if low_candidate is not None:
            lows = self._add_distinct(
                lows,
                CandidateRecord(low_candidate[0], low_candidate[1], index, confirmed_at_ms),
            )
        highs = [c for c in highs if close <= c.price]
        lows = [c for c in lows if close >= c.price]
        highs = highs[-self.count :]
        lows = lows[-self.count :]
        nxt = StreamingCandidates(
            self.count,
            self.price_increment,
            self.confirmation_delay_ms,
            tuple(highs),
            tuple(lows),
        )
        return nxt, CandidateRows(tuple(highs), tuple(lows))


def recent_unswept_swing_candidates_streaming(
    swings: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    count: int = 3,
    price_increment: float | None = None,
    confirmation_delay_ms: int = 0,
) -> pd.DataFrame:
    """Recent unswept swing candidates, row for row, as ``recent_unswept_swing_candidates`` returns them.

    Args:
        swings: Swing frame of either engine, on the index of ``bars``.
        bars: OHLC frame with ``close`` and a datetime index.
        count: Candidates per side.
        price_increment: Optional tick size for de-duplication.
        confirmation_delay_ms: Confirmation delay in milliseconds.

    Returns:
        The candidate columns of ``recent_unswept_swing_candidates``, in the same order.
    """
    _check_same_index(swings, bars)
    state = StreamingCandidates.start(
        count, price_increment=price_increment, confirmation_delay_ms=confirmation_delay_ms
    )
    n = len(bars)
    ev_h = swings["swing_high_event"].to_numpy(dtype=bool)
    ev_l = swings["swing_low_event"].to_numpy(dtype=bool)
    px_h = swings["swing_high_extreme"].to_numpy(dtype=float)
    px_l = swings["swing_low_extreme"].to_numpy(dtype=float)
    loc_h = swings["swing_high_location"].to_numpy(dtype=float)
    loc_l = swings["swing_low_location"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    times_ms = pd.DatetimeIndex(bars.index).to_numpy(dtype="datetime64[ns]").view(np.int64)
    times_ms = times_ms // 1_000_000

    values: dict[str, npt.NDArray[np.float64]] = {}
    for side in ("high", "low"):
        for slot in range(1, state.count + 1):
            stem = f"swing_{side}_candidate_{slot}"
            for name in ("", "_pivot_time_ms", "_confirmed_at_ms", "_age_bars"):
                values[f"{stem}{name}"] = np.full(n, NAN)

    for t in range(n):
        high_candidate = None
        if ev_h[t] and math.isfinite(px_h[t]) and math.isfinite(loc_h[t]):
            high_candidate = (float(px_h[t]), float(times_ms[int(loc_h[t])]))
        low_candidate = None
        if ev_l[t] and math.isfinite(px_l[t]) and math.isfinite(loc_l[t]):
            low_candidate = (float(px_l[t]), float(times_ms[int(loc_l[t])]))
        confirmed_at = float(int(times_ms[t]) + state.confirmation_delay_ms)
        state, rows = state.update(
            index=t,
            close=float(close[t]),
            high_candidate=high_candidate,
            low_candidate=low_candidate,
            confirmed_at_ms=confirmed_at,
        )
        for side, candidates in (("high", rows.highs), ("low", rows.lows)):
            for slot, record in enumerate(reversed(candidates), start=1):
                stem = f"swing_{side}_candidate_{slot}"
                values[stem][t] = record.price
                values[f"{stem}_pivot_time_ms"][t] = record.pivot_time_ms
                values[f"{stem}_confirmed_at_ms"][t] = record.confirmed_at_ms
                values[f"{stem}_age_bars"][t] = t - record.confirmed_index
    return pd.DataFrame(values, index=bars.index)


# --- Break of structure ---------------------------------------------------------------------


@dataclass(frozen=True)
class StreamingBos:
    """Break-of-structure state: the confirmed levels as of the previous bar.

    Attributes:
        prev_high: Last swing high as of the previous bar, NaN before the first.
        prev_low: Last swing low as of the previous bar, NaN before the first.
    """

    prev_high: float = NAN
    prev_low: float = NAN

    def update(
        self, close: float, high_level: float, low_level: float
    ) -> tuple[StreamingBos, tuple[int, int, float, float]]:
        """Consume one bar and return its break flags against the previous bar's levels.

        Args:
            close: Bar close.
            high_level: Last swing high as of this bar, used by the next bar.
            low_level: Last swing low as of this bar, used by the next bar.

        Returns:
            The next state, and ``(bos_up, bos_down, bos_up_level, bos_down_level)`` of this bar.
        """
        up = (close > self.prev_high) and not math.isnan(self.prev_high)
        down = (close < self.prev_low) and not math.isnan(self.prev_low)
        row = (
            int(up),
            int(down),
            self.prev_high if up else NAN,
            self.prev_low if down else NAN,
        )
        return StreamingBos(high_level, low_level), row


def detect_bos_streaming(bars: pd.DataFrame, structure: pd.DataFrame) -> pd.DataFrame:
    """Break-of-structure flags, row for row, as ``detect_bos`` returns them.

    Args:
        bars: OHLC frame with a ``close`` column.
        structure: Frame with ``last_swing_high`` and ``last_swing_low`` on the index of ``bars``.

    Returns:
        ``bos_up``, ``bos_down`` (0/1) and ``bos_up_level``, ``bos_down_level``.
    """
    _check_same_index(structure, bars)
    close = bars["close"].to_numpy(dtype=float)
    levels_h = structure["last_swing_high"].to_numpy(dtype=float)
    levels_l = structure["last_swing_low"].to_numpy(dtype=float)
    n = len(bars)
    out = np.empty((n, 4))
    state = StreamingBos()
    for t in range(n):
        state, row = state.update(float(close[t]), float(levels_h[t]), float(levels_l[t]))
        out[t] = row
    return pd.DataFrame(
        {
            "bos_up": out[:, 0].astype(int),
            "bos_down": out[:, 1].astype(int),
            "bos_up_level": out[:, 2],
            "bos_down_level": out[:, 3],
        },
        index=bars.index,
    )[list(_BOS_COLUMNS)]


__all__ = [
    "CandidateRecord",
    "CandidateRows",
    "RetainedRow",
    "StreamingBos",
    "StreamingCandidates",
    "StreamingRetainedLevels",
    "StreamingStructure",
    "StreamingSwingFeatures",
    "StreamingSwingHistory",
    "StructureLabel",
    "SwingFeatureValues",
    "classify_structure_streaming",
    "detect_bos_streaming",
    "recent_unswept_swing_candidates_streaming",
    "retained_swing_levels_streaming",
    "swing_features_streaming",
    "swing_history_streaming",
]
