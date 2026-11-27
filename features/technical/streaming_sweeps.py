"""Streaming liquidity sweeps (CAUSAL-FEATURE-GRAPH items 5 and 7, sweep residual).

The batch definitions are :func:`features.context.liquidity.detect_liquidity_sweeps` and
:func:`features.context.liquidity.detect_liquidity_sweeps_retained`. Each is a per-bar state machine
over the swing levels known before the bar, the bar's attack price, its close and ATR. The
structure inputs are already streamed exactly: the swing frame from
:func:`features.technical.streaming_swings.swing_frame` (engine ``"streaming"``), the retained levels
from :func:`features.technical.streaming_structure.retained_swing_levels_streaming`, and the ATR from
:func:`features.technical.streaming_atr.atr_streaming`.

The kernels here consume one bar at a time, keep the previous bar's state explicitly, and perform the
same comparisons and the same float operations as the batch loops, so their frames equal the batch
frames exactly. Two batch details are reproduced on purpose:

- the retained sweep reads each level's location from the current bar's retained set but the level
  itself from the previous bar's set (the batch takes ``retained_*_loc.iloc[t]`` beside a shifted
  level); and
- a retained sweep fires only for the first retained level, in index order, that the bar takes.

Scope: the sweep kernels are not wired into the feature pipeline; the pipeline keeps the batch
functions as reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from features.technical.streaming_atr import atr_streaming
from features.technical.streaming_structure import retained_swing_levels_streaming
from features.technical.swings import MAX_RETAINED_LEVELS

NAN = float("nan")
SWEEP_COLUMNS: tuple[str, ...] = (
    "sweep_high",
    "sweep_low",
    "sweep_high_level",
    "sweep_low_level",
    "sweep_high_wick",
    "sweep_low_wick",
    "sweep_high_reclaimed",
    "sweep_low_reclaimed",
    "sweep_high_age",
    "sweep_low_age",
)
RETAINED_SWEEP_COLUMNS: tuple[str, ...] = (
    "sweep_high",
    "sweep_low",
    "swept_high_level",
    "swept_low_level",
    "swept_high_loc",
    "swept_low_loc",
    "n_swept_high",
    "n_swept_low",
)


@dataclass(frozen=True, slots=True)
class SweepSideRow:
    """One side's sweep values after one bar, as the batch columns report them.

    Attributes:
        event: 1.0 on a fresh take that is a sweep, else 0.0.
        reclaimed: 1.0 on the bar that closes back through the active level, else 0.0.
        level: The active level, NaN when no sweep setup is active.
        age: Bars since the event, NaN when no setup is active.
    """

    event: float
    reclaimed: float
    level: float
    age: float


@dataclass(frozen=True, slots=True)
class SweepSideState:
    """State of the one-sided sweep machine after the bars consumed so far.

    Attributes:
        side: 1 for takes above a swing high, -1 for takes below a swing low.
        max_sweep_distance_atr: Largest overshoot, in ATR, that still counts as a sweep.
        prev_level: The level the previous bar tested against, NaN before the first bar.
        prev_attack: The previous bar's attack price, NaN before the first bar.
        active: Whether a sweep setup is live.
        state_level: The level of the live setup.
        age: Bars since the live setup's event.
    """

    side: int
    max_sweep_distance_atr: float
    prev_level: float = NAN
    prev_attack: float = NAN
    active: bool = False
    state_level: float = NAN
    age: int = 0

    @classmethod
    def start(cls, side: int, max_sweep_distance_atr: float) -> SweepSideState:
        """Return the state before the first bar.

        Args:
            side: 1 or -1.
            max_sweep_distance_atr: Overshoot cap in ATR units.

        Returns:
            An empty state.

        Raises:
            ValueError: If side is neither 1 nor -1.
        """
        if side not in (1, -1):
            raise ValueError(f"side must be 1 or -1, got {side!r}")
        return cls(side, float(max_sweep_distance_atr))

    def update(
        self, level: float, attack: float, close: float, atr: float
    ) -> tuple[SweepSideState, SweepSideRow]:
        """Return the state after one bar and that bar's side values.

        Args:
            level: The swing level known before this bar (the batch's shifted level).
            attack: This bar's high (side 1) or low (side -1).
            close: This bar's close.
            atr: This bar's ATR; a value that is not finite blocks a fresh sweep.

        Returns:
            The new state and the bar's side values.
        """
        side = self.side
        fires = False
        takes = attack > level if side == 1 else attack < level
        if not math.isnan(level) and not math.isnan(atr) and takes:
            prev_lv = self.prev_level
            prev_attack = self.prev_attack
            if side == 1:
                fresh = math.isnan(prev_lv) or prev_attack <= prev_lv or level != prev_lv
                dist = attack - level
            else:
                fresh = math.isnan(prev_lv) or prev_attack >= prev_lv or level != prev_lv
                dist = level - attack
            if fresh and dist <= self.max_sweep_distance_atr * atr:
                fires = True
        active, state_level, age = self.active, self.state_level, self.age
        if fires:
            active, state_level, age = True, level, 0
        event = 0.0
        reclaimed = 0.0
        out_level = NAN
        out_age = NAN
        if active:
            event = 1.0 if fires else 0.0
            out_level = state_level
            out_age = float(age)
            back_through = close < state_level if side == 1 else close > state_level
            if back_through:
                reclaimed = 1.0
                active = False
        if active:
            age += 1
        nxt = SweepSideState(
            side, self.max_sweep_distance_atr, level, attack, active, state_level, age
        )
        return nxt, SweepSideRow(event, reclaimed, out_level, out_age)


def liquidity_sweeps_streaming(
    bars: pd.DataFrame,
    swings: pd.DataFrame,
    *,
    max_sweep_distance_atr: float = 2.0,
    atr_period: int = 5,
) -> pd.DataFrame:
    """Sweep events against the last swing level, row for row as ``detect_liquidity_sweeps``.

    Args:
        bars: OHLC frame with ``high``, ``low`` and ``close`` on a chronological index.
        swings: Swing frame of the bars at ``swing_period`` on both sides with ``atr_mult=0``, from
            either engine. It is the frame ``structure_levels`` reads.
        max_sweep_distance_atr: ATR cap on the overshoot for a sweep.
        atr_period: ATR period for the distance filter.

    Returns:
        The ten columns of ``detect_liquidity_sweeps`` on the index of ``bars``.
    """
    n = len(bars)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    atr_arr = atr_streaming(bars, atr_period)
    last_h = swings["swing_high_extreme"].to_numpy(dtype=float)
    last_l = swings["swing_low_extreme"].to_numpy(dtype=float)

    state_h = SweepSideState.start(1, max_sweep_distance_atr)
    state_l = SweepSideState.start(-1, max_sweep_distance_atr)
    out = np.empty((n, 10), dtype=float)
    prev_sh = NAN
    prev_sl = NAN
    for t in range(n):
        state_h, row_h = state_h.update(prev_sh, high[t], close[t], atr_arr[t])
        state_l, row_l = state_l.update(prev_sl, low[t], close[t], atr_arr[t])
        out[t] = (
            row_h.event,
            row_l.event,
            row_h.level,
            row_l.level,
            high[t] if row_h.event == 1.0 else NAN,
            low[t] if row_l.event == 1.0 else NAN,
            row_h.reclaimed,
            row_l.reclaimed,
            row_h.age,
            row_l.age,
        )
        prev_sh = last_h[t]
        prev_sl = last_l[t]
    return pd.DataFrame(out, columns=list(SWEEP_COLUMNS), index=bars.index)


def liquidity_sweeps_retained_streaming(
    bars: pd.DataFrame,
    swings: pd.DataFrame,
    *,
    max_sweep_distance_atr: float = 2.0,
    atr_period: int = 5,
    max_levels: int = MAX_RETAINED_LEVELS,
) -> pd.DataFrame:
    """Sweeps against every retained unswept level, row for row as the batch function.

    Args:
        bars: OHLC frame with ``high``, ``low`` and ``close`` on a chronological index.
        swings: Swing frame at ``swing_period`` on both sides with ``atr_mult=0``, from either engine.
        max_sweep_distance_atr: ATR cap on the overshoot for a sweep.
        atr_period: ATR period for the distance filter.
        max_levels: Cap on retained levels per side; values below 1 act as 1.

    Returns:
        The eight columns of ``detect_liquidity_sweeps_retained`` on the index of ``bars``.
    """
    retained = retained_swing_levels_streaming(swings, bars, max_levels=max_levels)
    k = max(int(max_levels), 1)
    n = len(bars)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    atr_arr = atr_streaming(bars, atr_period)
    lv_high = np.column_stack(
        [retained[f"retained_high_{i + 1}"].to_numpy(float) for i in range(k)]
    )
    lv_low = np.column_stack([retained[f"retained_low_{i + 1}"].to_numpy(float) for i in range(k)])
    loc_high = np.column_stack(
        [retained[f"retained_high_{i + 1}_loc"].to_numpy(float) for i in range(k)]
    )
    loc_low = np.column_stack(
        [retained[f"retained_low_{i + 1}_loc"].to_numpy(float) for i in range(k)]
    )
    # The level tested on bar t is the retained set of bar t-1; the location is bar t's own.
    prev_high = np.vstack([np.full((1, k), NAN), lv_high[:-1]]) if n else lv_high
    prev_low = np.vstack([np.full((1, k), NAN), lv_low[:-1]]) if n else lv_low

    out = np.empty((n, len(RETAINED_SWEEP_COLUMNS)), dtype=float)
    for t in range(n):
        out[t] = _retained_row(
            high[t],
            low[t],
            atr_arr[t],
            prev_high[t],
            prev_low[t],
            loc_high[t],
            loc_low[t],
            max_sweep_distance_atr,
        )
    frame = pd.DataFrame(out, columns=list(RETAINED_SWEEP_COLUMNS), index=bars.index)
    counts = ["n_swept_high", "n_swept_low"]
    frame[counts] = frame[counts].astype(np.int64)
    return frame


def _retained_row(
    high: float,
    low: float,
    atr: float,
    prev_highs: npt.NDArray[np.float64],
    prev_lows: npt.NDArray[np.float64],
    loc_highs: npt.NDArray[np.float64],
    loc_lows: npt.NDArray[np.float64],
    max_sweep_distance_atr: float,
) -> npt.NDArray[np.float64]:
    """Return one bar's retained-sweep values: first swept level per side, else zeros and NaN.

    Args:
        high: This bar's high.
        low: This bar's low.
        atr: This bar's ATR.
        prev_highs: Retained high levels of the previous bar, NaN where empty.
        prev_lows: Retained low levels of the previous bar, NaN where empty.
        loc_highs: Retained high locations of this bar, NaN where empty.
        loc_lows: Retained low locations of this bar, NaN where empty.
        max_sweep_distance_atr: ATR cap on the overshoot.

    Returns:
        Eight values in ``RETAINED_SWEEP_COLUMNS`` order.
    """
    row = np.array([0.0, 0.0, NAN, NAN, NAN, NAN, 0.0, 0.0])
    atr_ok = math.isfinite(atr) and atr > 0.0
    for i in range(len(prev_highs)):
        lv = float(prev_highs[i])
        if math.isnan(lv):
            continue
        dist = high - lv
        if atr_ok and dist > 0.0 and dist <= max_sweep_distance_atr * atr:
            row[0] = 1.0
            row[2] = lv
            row[4] = float(loc_highs[i])
            row[6] = 1.0
            break
    for i in range(len(prev_lows)):
        lv = float(prev_lows[i])
        if math.isnan(lv):
            continue
        dist = lv - low
        if atr_ok and dist > 0.0 and dist <= max_sweep_distance_atr * atr:
            row[1] = 1.0
            row[3] = lv
            row[5] = float(loc_lows[i])
            row[7] = 1.0
            break
    return row


__all__ = [
    "RETAINED_SWEEP_COLUMNS",
    "SWEEP_COLUMNS",
    "SweepSideRow",
    "SweepSideState",
    "liquidity_sweeps_retained_streaming",
    "liquidity_sweeps_streaming",
]
