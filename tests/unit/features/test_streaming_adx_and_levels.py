"""Batch vs streaming equivalence for ADX and session levels (CAUSAL-FEATURE-GRAPH items 5 and 7).

The batch definitions are :func:`features.technical.indicators.adx` and
:func:`features.technical.structure.detect_session_levels`. Each streaming kernel must reproduce its
batch frame row for row, and a stream over a prefix must equal the batch on that prefix. Tolerances
are frozen before comparison: the streaming recursions are the batch formulas evaluated in a
different order, so any difference is float rounding on a price-scale series.
"""

from __future__ import annotations

import math
from datetime import datetime, time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from numpy.typing import NDArray

from features.technical.indicators import adx
from features.technical.streaming import AdxValues, StreamingAdx
from features.technical.streaming_levels import StreamingSessionLevels
from features.technical.structure import detect_session_levels
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
RTOL = 1e-10
ATOL = 1e-9
LEVEL_COLUMNS = (
    "asian_high",
    "asian_low",
    "london_high",
    "london_low",
    "prev_day_close",
    "prev_day_high",
    "prev_day_low",
)


def _random_bars(length: int, seed: int) -> pd.DataFrame:
    """Return a deterministic OHLC path on a minute index, with a flat run and a gap bar.

    Args:
        length: Number of bars.
        seed: Random generator seed.

    Returns:
        Bars with high, low and close, each row high >= low, on a tz-naive minute index.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 1.5, length)
    steps[length // 3 : length // 3 + 5] = 0.0  # flat bars: true range zero, zero directional moves
    close = 2.0e4 + np.cumsum(steps)
    open_ = close - rng.normal(0.0, 0.4, length)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 1.0, length))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 1.0, length))
    index = pd.date_range("2025-03-03 00:00", periods=length, freq="min")
    return pd.DataFrame({"high": high, "low": low, "close": close}, index=index)


def _stream_adx(bars: pd.DataFrame, period: int) -> list[AdxValues | None]:
    """Run the ADX kernel over the bars and keep the value after each bar.

    Args:
        bars: OHLC bars in chronological order.
        period: Wilder period.

    Returns:
        One value (or None before the first bar) per bar.
    """
    state = StreamingAdx.start(period)
    out: list[AdxValues | None] = []
    for high, low, close in zip(bars["high"], bars["low"], bars["close"], strict=True):
        state = state.update(float(high), float(low), float(close))
        out.append(state.value)
    return out


def _assert_same_nan_pattern(actual: NDArray[np.float64], expected: NDArray[np.float64]) -> None:
    """Require equal NaN positions and values within tolerance elsewhere.

    Args:
        actual: Streaming values.
        expected: Batch values.
    """
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(actual[finite], expected[finite], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("period", [1, 2, 5, 14])
@pytest.mark.parametrize("length", [1, 2, 3, 9, 10, 27, 28, 29, 60, 400])
def test_streaming_adx_equals_batch_adx_on_every_row(period: int, length: int) -> None:
    bars = _random_bars(length, seed=period * 1000 + length)
    batch = adx(bars, period)
    values = _stream_adx(bars, period)
    assert len(values) == length
    adx_stream = np.array([math.nan if v is None else v.adx for v in values])
    plus_stream = np.array([math.nan if v is None else v.plus_di for v in values])
    minus_stream = np.array([math.nan if v is None else v.minus_di for v in values])
    _assert_same_nan_pattern(adx_stream, batch["adx"].to_numpy(dtype=float))
    _assert_same_nan_pattern(plus_stream, batch["plus_di"].to_numpy(dtype=float))
    _assert_same_nan_pattern(minus_stream, batch["minus_di"].to_numpy(dtype=float))


def test_adx_first_defined_bar_is_two_period_minus_one() -> None:
    bars = _random_bars(120, seed=7)
    for period in (3, 14):
        values = _stream_adx(bars, period)
        first_adx = next(i for i, v in enumerate(values) if v is not None and not math.isnan(v.adx))
        first_di = next(
            i for i, v in enumerate(values) if v is not None and not math.isnan(v.plus_di)
        )
        assert first_adx == 2 * period - 1
        assert first_di == period


@pytest.mark.parametrize("period", [3, 14])
def test_adx_prefix_stream_equals_batch_on_the_prefix(period: int) -> None:
    bars = _random_bars(200, seed=11)
    full = _stream_adx(bars, period)
    for cut in (1, period, 2 * period - 1, 2 * period, 120):
        prefix_bars = bars.iloc[:cut]
        prefix_batch = adx(prefix_bars, period)
        last = full[cut - 1]
        assert last is not None
        np.testing.assert_allclose(last.adx, prefix_batch["adx"].iloc[-1], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(
            last.plus_di, prefix_batch["plus_di"].iloc[-1], rtol=RTOL, atol=ATOL
        )
        np.testing.assert_allclose(
            last.minus_di, prefix_batch["minus_di"].iloc[-1], rtol=RTOL, atol=ATOL
        )


def test_adx_refuses_missing_inverted_and_invalid_inputs() -> None:
    state = StreamingAdx.start(5)
    with pytest.raises(ValueError, match="finite"):
        state.update(math.nan, 1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        state.update(2.0, 1.0, math.inf)
    with pytest.raises(ValueError, match="must not exceed"):
        state.update(1.0, 2.0, 1.5)
    with pytest.raises(ValueError, match="at least 1"):
        StreamingAdx.start(0)
    assert state.value is None


def test_adx_state_is_immutable_and_resumes_from_any_snapshot() -> None:
    bars = _random_bars(60, seed=3)
    state = StreamingAdx.start(4)
    snapshots = []
    for high, low, close in zip(bars["high"], bars["low"], bars["close"], strict=True):
        state = state.update(float(high), float(low), float(close))
        snapshots.append(state)
    # Resuming from a mid-stream snapshot reproduces the rest of the stream exactly.
    resumed = snapshots[29]
    for high, low, close in zip(
        bars["high"].iloc[30:], bars["low"].iloc[30:], bars["close"].iloc[30:], strict=True
    ):
        resumed = resumed.update(float(high), float(low), float(close))
    assert resumed == snapshots[-1]


# ---- session levels ---------------------------------------------------------------------------


def _session_bars(days: int, seed: int) -> pd.DataFrame:
    """Return minute bars over several local days with overnight gaps, in a New York index.

    Args:
        days: Number of local calendar days.
        seed: Random generator seed.

    Returns:
        Bars with high, low, close and a tz-aware index in America/Chicago.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-06 00:00", periods=days * 1440, freq="min", tz="America/Chicago")
    keep = rng.random(len(index)) > 0.15  # missing minutes, as in real feeds
    index = index[keep]
    steps = rng.normal(0.0, 1.0, len(index))
    close = 2.0e4 + np.cumsum(steps)
    high = close + np.abs(rng.normal(0.0, 0.8, len(index)))
    low = close - np.abs(rng.normal(0.0, 0.8, len(index)))
    return pd.DataFrame({"high": high, "low": low, "close": close}, index=index)


def _gates(bars: pd.DataFrame) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return the causal per-row Asian and London gates with the default ``min_bars_per_session``.

    Args:
        bars: Bars with a DatetimeIndex.

    Returns:
        ``(asian_enabled, london_enabled)`` boolean arrays: a row is enabled once its window has
        at least 10 matching bars up to and including that row.
    """
    clock = pd.DatetimeIndex(bars.index).time
    asian = np.cumsum((clock >= time(1, 5)) & (clock < time(9, 0)))
    london = np.cumsum((clock >= time(9, 0)) & (clock < time(16, 30)))
    return asian >= 10, london >= 10


def _stream_levels(
    bars: pd.DataFrame,
    gates: tuple[npt.ArrayLike, npt.ArrayLike],
    swing_period: int = 50,
) -> pd.DataFrame:
    """Run the session-level kernel over the bars and collect the seven levels per bar.

    Args:
        bars: Chronological bars with a DatetimeIndex.
        gates: The batch's whole-history Asian and London decisions.
        swing_period: Rolling window length in selected observations.

    Returns:
        A frame with the seven level columns on the bars' index.
    """
    state = StreamingSessionLevels.start(
        swing_period=swing_period, asian_enabled=True, london_enabled=True
    )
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
    # Causal gates: a window's levels are NaN on rows before its gate row.
    asian_on = np.broadcast_to(np.asarray(gates[0], dtype=bool), len(frame))
    london_on = np.broadcast_to(np.asarray(gates[1], dtype=bool), len(frame))
    frame.loc[~asian_on, ["asian_high", "asian_low"]] = np.nan
    frame.loc[~london_on, ["london_high", "london_low"]] = np.nan
    return frame


def _assert_levels_equal(stream: pd.DataFrame, batch: pd.DataFrame) -> None:
    """Require the streaming and batch level frames to agree on every row and column.

    Args:
        stream: Streaming levels.
        batch: Batch levels from ``detect_session_levels``.
    """
    for column in LEVEL_COLUMNS:
        actual = stream[column].to_numpy(dtype=float)
        expected = batch[column].to_numpy(dtype=float)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected), err_msg=column)
        finite = ~np.isnan(expected)
        np.testing.assert_allclose(
            actual[finite], expected[finite], rtol=RTOL, atol=ATOL, err_msg=column
        )


@pytest.mark.parametrize("days,seed", [(3, 1), (6, 2), (9, 3)])
def test_streaming_session_levels_equal_batch_on_every_row(days: int, seed: int) -> None:
    bars = _session_bars(days, seed)
    gates = _gates(bars)
    assert gates[0][-1] and gates[1][-1]
    batch = detect_session_levels(bars)
    _assert_levels_equal(_stream_levels(bars, gates), batch)


def test_session_levels_with_a_short_window_follow_the_batch_gate() -> None:
    bars = _session_bars(2, seed=5)
    # Keep only a handful of Asian-window bars so the batch disables the Asian window everywhere.
    clock = pd.DatetimeIndex(bars.index).time
    asian_rows = np.flatnonzero((clock >= time(1, 5)) & (clock < time(9, 0)))
    thinned = bars.drop(bars.index[asian_rows[5:]])
    gates = _gates(thinned)
    assert not gates[0].any()
    batch = detect_session_levels(thinned)
    stream = _stream_levels(thinned, gates)
    assert stream["asian_high"].isna().all()
    _assert_levels_equal(stream, batch)


def test_session_levels_rolling_window_keeps_the_last_selected_observations() -> None:
    # A synthetic Asian-window series: the rolling max must drop an old high after swing_period.
    index = pd.date_range("2025-01-06 02:00", periods=12, freq="min", tz="America/Chicago")
    highs = [10.0, 30.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
    bars = pd.DataFrame(
        {"high": highs, "low": [h - 1.0 for h in highs], "close": highs}, index=index
    )
    stream = _stream_levels(bars, gates=(True, True), swing_period=3)
    batch = detect_session_levels(bars, min_bars_per_session=1, swing_period=3)
    _assert_levels_equal(stream, batch)
    assert stream["asian_high"].iloc[1] == 30.0
    assert stream["asian_high"].iloc[3] == 30.0
    # The window at bar 4 holds 11, 12 and 13; bar 5 holds 12, 13 and 14.
    assert stream["asian_high"].iloc[4] == 13.0
    assert stream["asian_high"].iloc[5] == 14.0


def test_session_levels_prefix_stream_equals_batch_on_the_prefix() -> None:
    bars = _session_bars(4, seed=8)
    gates = _gates(bars)
    full = _stream_levels(bars, gates)
    for cut in (1, 300, 1500, 2600):
        prefix = bars.iloc[:cut]
        batch = detect_session_levels(prefix)
        _assert_levels_equal(full.iloc[:cut], batch)


def test_session_levels_on_the_example_bars_match_the_batch() -> None:
    raw = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, problems = mt5_export_to_bars(raw, instrument_id="US100.cash", timeframe="M1")
    assert problems == []
    bars = table.select(["event_time", "open", "high", "low", "close"]).to_pandas()
    bars.index = pd.DatetimeIndex(bars.pop("event_time"))
    gates = _gates(bars)
    _assert_levels_equal(_stream_levels(bars, gates), detect_session_levels(bars))


def test_session_levels_refuse_bad_inputs() -> None:
    state = StreamingSessionLevels.start()
    moment = datetime(2025, 1, 6, 3, 0)
    with pytest.raises(ValueError, match="finite"):
        state.update(moment, math.nan, 1.0, 1.0)
    with pytest.raises(ValueError, match="must not exceed"):
        state.update(moment, 1.0, 2.0, 1.5)
    state = state.update(moment, 2.0, 1.0, 1.5)
    with pytest.raises(ValueError, match="chronological"):
        state.update(datetime(2025, 1, 6, 2, 59), 2.0, 1.0, 1.5)
    with pytest.raises(ValueError, match="at least 1"):
        StreamingSessionLevels.start(swing_period=0)
    with pytest.raises(ValueError, match="asian_start < asian_end"):
        StreamingSessionLevels.start(asian_start=time(9, 0), asian_end=time(1, 0))


def test_session_gate_is_causal_an_early_row_never_depends_on_later_bars() -> None:
    # Causality (AGENTS.md invariant): the batch row t is the same whether or not later bars exist.
    bars = _session_bars(3, seed=21)
    whole = detect_session_levels(bars)
    for cut in (5, 40, 700, 1600):
        prefix_only = detect_session_levels(bars.iloc[:cut])
        _assert_levels_equal(whole.iloc[:cut], prefix_only)
