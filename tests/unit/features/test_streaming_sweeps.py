"""Exact equality of the streamed liquidity sweeps and session levels with batch (items 5 and 7).

The batch definitions are :func:`features.context.liquidity.detect_liquidity_sweeps`,
:func:`features.context.liquidity.detect_liquidity_sweeps_retained` and
:func:`features.technical.structure.detect_session_levels`. Frames are compared with
``check_exact=True``; the session-level gates are the batch's whole-history decisions, which the
streaming kernel takes as inputs.
"""

from __future__ import annotations

from datetime import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from features.context.liquidity import detect_liquidity_sweeps, detect_liquidity_sweeps_retained
from features.technical.streaming_levels import StreamingSessionLevels
from features.technical.streaming_sweeps import (
    liquidity_sweeps_retained_streaming,
    liquidity_sweeps_streaming,
)
from features.technical.streaming_swings import swing_frame
from features.technical.structure import detect_session_levels
from features.technical.swings import MAX_RETAINED_LEVELS
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
LEVEL_COLUMNS = (
    "asian_high",
    "asian_low",
    "london_high",
    "london_low",
    "prev_day_close",
    "prev_day_high",
    "prev_day_low",
)


def _example_bars() -> pd.DataFrame:
    raw = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, _ = mt5_export_to_bars(raw, instrument_id="US100.cash", timeframe="M1")
    bars: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    bars.index = pd.DatetimeIndex(bars.pop("event_time"))
    return bars


def _synthetic(length: int, seed: int) -> pd.DataFrame:
    """Return a finite OHLC path with flat runs on a minute index.

    Args:
        length: Number of bars.
        seed: Random generator seed.

    Returns:
        Bars with high, low, close, open and volume on a tz-naive minute index.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 1.5, length)
    steps[length // 3 : length // 3 + 6] = 0.0
    close = 2.0e4 + np.cumsum(steps)
    open_ = close - rng.normal(0.0, 0.4, length)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 1.0, length))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 1.0, length))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1.0},
        index=pd.date_range("2025-03-03 00:00", periods=length, freq="min"),
    )


def _stream_sweeps(bars: pd.DataFrame, swing_period: int, atr_period: int) -> pd.DataFrame:
    swings = swing_frame(
        bars, left=swing_period, right=swing_period, atr_mult=0.0, engine="streaming"
    )
    return liquidity_sweeps_streaming(bars, swings, atr_period=atr_period)


def _stream_retained(bars: pd.DataFrame, swing_period: int, atr_period: int) -> pd.DataFrame:
    swings = swing_frame(
        bars, left=swing_period, right=swing_period, atr_mult=0.0, engine="streaming"
    )
    return liquidity_sweeps_retained_streaming(bars, swings, atr_period=atr_period)


@pytest.mark.parametrize("swing_period", [3, 5])
@pytest.mark.parametrize("atr_period", [5, 14])
def test_streamed_sweeps_equal_batch_exactly_on_the_example(
    swing_period: int, atr_period: int
) -> None:
    bars = _example_bars()
    batch = detect_liquidity_sweeps(bars, swing_period=swing_period, atr_period=atr_period)
    streamed = _stream_sweeps(bars, swing_period, atr_period)
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)
    assert batch["sweep_high"].sum() > 0 and batch["sweep_low"].sum() > 0


@pytest.mark.parametrize("swing_period", [3, 5])
@pytest.mark.parametrize("atr_period", [5, 14])
def test_streamed_retained_sweeps_equal_batch_exactly_on_the_example(
    swing_period: int, atr_period: int
) -> None:
    bars = _example_bars()
    batch = detect_liquidity_sweeps_retained(bars, swing_period=swing_period, atr_period=atr_period)
    streamed = _stream_retained(bars, swing_period, atr_period)
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)
    assert batch["sweep_high"].sum() > 0 and batch["sweep_low"].sum() > 0


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("swing_period", [2, 3, 5])
def test_streamed_sweeps_equal_batch_exactly_on_synthetic_series(
    seed: int, swing_period: int
) -> None:
    bars = _synthetic(900 + 150 * seed, seed)
    batch = detect_liquidity_sweeps(bars, swing_period=swing_period, atr_period=5)
    pd.testing.assert_frame_equal(_stream_sweeps(bars, swing_period, 5), batch, check_exact=True)
    batch_r = detect_liquidity_sweeps_retained(bars, swing_period=swing_period, atr_period=5)
    pd.testing.assert_frame_equal(
        _stream_retained(bars, swing_period, 5), batch_r, check_exact=True
    )


def test_streamed_sweeps_on_a_short_series_equal_batch() -> None:
    bars = _synthetic(12, 9)
    batch = detect_liquidity_sweeps(bars, swing_period=3, atr_period=5)
    pd.testing.assert_frame_equal(_stream_sweeps(bars, 3, 5), batch, check_exact=True)
    batch_r = detect_liquidity_sweeps_retained(bars, swing_period=3, atr_period=5)
    pd.testing.assert_frame_equal(_stream_retained(bars, 3, 5), batch_r, check_exact=True)


def test_streamed_sweeps_prefix_equals_batch_on_the_prefix() -> None:
    bars = _example_bars().iloc[:1200]
    full = _stream_sweeps(bars, 3, 5)
    for cut in (30, 400, 1199):
        batch = detect_liquidity_sweeps(bars.iloc[:cut], swing_period=3, atr_period=5)
        pd.testing.assert_frame_equal(full.iloc[:cut], batch, check_exact=True)


def test_retained_sweep_default_levels_match_the_batch_default() -> None:
    bars = _synthetic(400, 3)
    swings = swing_frame(bars, left=3, right=3, atr_mult=0.0, engine="streaming")
    batch = detect_liquidity_sweeps_retained(bars, swing_period=3, atr_period=5)
    streamed = liquidity_sweeps_retained_streaming(bars, swings, atr_period=5)
    assert MAX_RETAINED_LEVELS == 8
    pd.testing.assert_frame_equal(streamed, batch, check_exact=True)


def _session_gates(bars: pd.DataFrame) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Causal per-row gates: a window is enabled once it has 10 matching bars up to that row."""
    clock = pd.DatetimeIndex(bars.index).time
    asian = np.cumsum((clock >= time(1, 5)) & (clock < time(9, 0)))
    london = np.cumsum((clock >= time(9, 0)) & (clock < time(16, 30)))
    return asian >= 10, london >= 10


def _stream_levels(bars: pd.DataFrame, gates: tuple[npt.ArrayLike, npt.ArrayLike]) -> pd.DataFrame:
    state = StreamingSessionLevels.start(swing_period=50, asian_enabled=True, london_enabled=True)
    rows = []
    for moment, high, low, close in zip(
        bars.index, bars["high"], bars["low"], bars["close"], strict=True
    ):
        state = state.update(
            pd.Timestamp(moment).to_pydatetime(), float(high), float(low), float(close)
        )
        value = state.value
        assert value is not None
        rows.append(
            [
                value.asian_high,
                value.asian_low,
                value.london_high,
                value.london_low,
                value.prev_day_close,
                value.prev_day_high,
                value.prev_day_low,
            ]
        )
    frame = pd.DataFrame(rows, columns=list(LEVEL_COLUMNS), index=bars.index)
    # Causal gates: a window's levels are NaN before its gate row.
    frame.loc[~np.asarray(gates[0], dtype=bool), ["asian_high", "asian_low"]] = np.nan
    frame.loc[~np.asarray(gates[1], dtype=bool), ["london_high", "london_low"]] = np.nan
    return frame


def _assert_levels_exact(stream: pd.DataFrame, batch: pd.DataFrame) -> None:
    for column in LEVEL_COLUMNS:
        actual = stream[column].to_numpy(dtype=float)
        expected = batch[column].to_numpy(dtype=float)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected), err_msg=column)
        finite = ~np.isnan(expected)
        assert np.array_equal(actual[finite].view(np.int64), expected[finite].view(np.int64)), (
            column
        )


def test_streamed_session_levels_equal_batch_exactly_on_the_example() -> None:
    bars = _example_bars()
    gates = _session_gates(bars)
    _assert_levels_exact(_stream_levels(bars, gates), detect_session_levels(bars))


@pytest.mark.parametrize("seed", range(3))
def test_streamed_session_levels_equal_batch_exactly_on_synthetic_days(seed: int) -> None:
    bars = _synthetic(3 * 1440, 20 + seed)
    gates = _session_gates(bars)
    assert gates[0][-1] and gates[1][-1]
    _assert_levels_exact(_stream_levels(bars, gates), detect_session_levels(bars))
