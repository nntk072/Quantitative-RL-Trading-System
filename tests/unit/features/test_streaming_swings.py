"""Batch-versus-streaming equivalence and prefix causality of the swing kernels (CAUSAL-FEATURE-GRAPH items 5, 7).

The streaming fractal pivots and ATR zigzag must reproduce ``detect_pivots`` and ``detect_swings``
column for column and value for value, on synthetic series, on the example bars and on their
resampled timeframes. The state after bar ``t`` must equal the batch result on the first ``t + 1``
bars, so no streamed value depends on a later bar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.technical.indicators import atr
from features.technical.streaming_swings import (
    SWING_COLUMNS,
    StreamingPivots,
    StreamingSwings,
    run_streaming_swings,
)
from features.technical.swings import TIMEFRAME_CONFIG, detect_pivots, detect_swings
from market_data.arrow_schemas import mt5_export_to_bars
from market_data.transforms.resample import resample

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
PIVOT_COLUMNS = (
    "pivot_high_event",
    "pivot_high_price",
    "pivot_high_extreme",
    "pivot_high_location",
    "pivot_low_event",
    "pivot_low_price",
    "pivot_low_extreme",
    "pivot_low_location",
)


def _synthetic(seed: int, n: int = 700) -> pd.DataFrame:
    """Return a random OHLC series with a minute index.

    Args:
        seed: Random seed.
        n: Number of bars.

    Returns:
        OHLC and volume columns on a datetime index.
    """
    rng = np.random.default_rng(seed)
    close = 100.0 + (rng.normal(0.0, 1.0, n).cumsum() * 0.5)
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0.0, 0.1, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 0.4, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 0.4, n))
    index = pd.date_range("2025-01-02 08:00", periods=n, freq="min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1.0},
        index=index,
    )


@pytest.fixture(scope="module")
def example_bars() -> pd.DataFrame:
    raw = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, problems = mt5_export_to_bars(raw, instrument_id="US100.cash", timeframe="M1")
    assert problems == []
    frame: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    frame.index = pd.DatetimeIndex(frame.pop("event_time"))
    return frame


def _streaming_pivot_frame(bars: pd.DataFrame, left: int, right: int) -> pd.DataFrame:
    """Drive the streaming pivot detector and shape its steps like ``detect_pivots``.

    Args:
        bars: OHLC frame.
        left: Bars before the pivot.
        right: Confirmation bars.

    Returns:
        The eight pivot columns on the index of ``bars``.
    """
    state = StreamingPivots.start(left, right)
    rows = []
    for high, low in zip(bars["high"].to_numpy(float), bars["low"].to_numpy(float), strict=True):
        state, step = state.update(high, low)
        rows.append(step)
    nan = float("nan")
    data: dict[str, list[object]] = {column: [] for column in PIVOT_COLUMNS}
    for step in rows:
        high_point, low_point = step.high, step.low
        data["pivot_high_event"].append(high_point is not None)
        data["pivot_high_price"].append(high_point.price if high_point else nan)
        data["pivot_high_extreme"].append(high_point.price if high_point else nan)
        data["pivot_high_location"].append(float(high_point.location) if high_point else nan)
        data["pivot_low_event"].append(low_point is not None)
        data["pivot_low_price"].append(low_point.price if low_point else nan)
        data["pivot_low_extreme"].append(low_point.price if low_point else nan)
        data["pivot_low_location"].append(float(low_point.location) if low_point else nan)
    frame = pd.DataFrame(data, index=bars.index)
    frame[["pivot_high_event", "pivot_low_event"]] = frame[
        ["pivot_high_event", "pivot_low_event"]
    ].astype(bool)
    frame[[c for c in PIVOT_COLUMNS if not c.endswith("event")]] = frame[
        [c for c in PIVOT_COLUMNS if not c.endswith("event")]
    ].astype(float)
    return frame[list(PIVOT_COLUMNS)]


def _batch_swings(bars: pd.DataFrame, left: int, right: int, atr_mult: float) -> pd.DataFrame:
    """Return the batch swing frame of the structure stage's definition.

    Args:
        bars: OHLC frame.
        left: Fractal bars before the pivot.
        right: Fractal confirmation bars.
        atr_mult: Reversal threshold in ATR units.

    Returns:
        ``detect_swings`` output on the ATR(14) of ``bars``.
    """
    pivots = detect_pivots(bars, left=left, right=right)
    return detect_swings(bars, pivots, atr=atr(bars, period=14), atr_mult=atr_mult)


@pytest.mark.parametrize("left,right", [(1, 1), (2, 2), (3, 1), (2, 4), (5, 5)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pivots_equal_batch_on_synthetic(left: int, right: int, seed: int) -> None:
    bars = _synthetic(seed)
    batch = detect_pivots(bars, left=left, right=right)
    streamed = _streaming_pivot_frame(bars, left, right)
    pd.testing.assert_frame_equal(streamed, batch[list(PIVOT_COLUMNS)], check_exact=True)


@pytest.mark.parametrize("left,right", [(1, 1), (2, 2), (3, 3), (5, 5)])
@pytest.mark.parametrize("atr_mult", [0.0, 0.5, 2.0])
@pytest.mark.parametrize("seed", list(range(6)))
def test_swings_equal_batch_on_synthetic(left: int, right: int, atr_mult: float, seed: int) -> None:
    bars = _synthetic(seed)
    batch = _batch_swings(bars, left, right, atr_mult)
    streamed = run_streaming_swings(
        bars, atr(bars, period=14), left=left, right=right, atr_mult=atr_mult
    )
    pd.testing.assert_frame_equal(streamed, batch[list(SWING_COLUMNS)], check_exact=True)


def test_swings_exercise_both_sides_and_the_same_bar_branch() -> None:
    # The equivalence above must cover accepted highs and lows, not only an empty zigzag.
    accepted_high = accepted_low = 0
    for seed in range(6):
        bars = _synthetic(seed)
        frame = run_streaming_swings(bars, atr(bars, period=14), left=2, right=2, atr_mult=0.5)
        accepted_high += int(frame["swing_high_event"].sum())
        accepted_low += int(frame["swing_low_event"].sum())
    assert accepted_high > 0
    assert accepted_low > 0


@pytest.mark.parametrize("atr_mult", [0.0, 0.8])
def test_non_finite_atr_counts_as_zero_threshold(atr_mult: float) -> None:
    bars = _synthetic(7)
    atr_values = atr(bars, period=14).copy()
    atr_values.iloc[::5] = np.nan
    batch = detect_swings(
        bars, detect_pivots(bars, left=3, right=3), atr=atr_values, atr_mult=atr_mult
    )
    streamed = run_streaming_swings(bars, atr_values, left=3, right=3, atr_mult=atr_mult)
    pd.testing.assert_frame_equal(streamed, batch[list(SWING_COLUMNS)], check_exact=True)


@pytest.mark.parametrize("timeframe", ["M1", "M5", "H1", "H4"])
def test_example_bars_equal_batch_at_their_timeframe_settings(
    example_bars: pd.DataFrame, timeframe: str
) -> None:
    bars = example_bars if timeframe == "M1" else resample(example_bars, timeframe)  # type: ignore[arg-type]
    config = TIMEFRAME_CONFIG[timeframe]
    left, right = int(config["left"]), int(config["right"])
    atr_mult = float(config["atr_mult"])
    batch = _batch_swings(bars, left, right, atr_mult)
    streamed = run_streaming_swings(
        bars, atr(bars, period=14), left=left, right=right, atr_mult=atr_mult
    )
    pd.testing.assert_frame_equal(streamed, batch[list(SWING_COLUMNS)], check_exact=True)


@pytest.mark.parametrize("cut", [8, 40, 333, 699])
def test_streamed_state_on_a_prefix_equals_the_batch_on_that_prefix(cut: int) -> None:
    bars = _synthetic(3)
    full = run_streaming_swings(bars, atr(bars, period=14), left=3, right=3, atr_mult=0.5)
    head = bars.iloc[:cut]
    batch_head = _batch_swings(head, 3, 3, 0.5)
    pd.testing.assert_frame_equal(
        full.iloc[:cut],
        batch_head[list(SWING_COLUMNS)],
        check_exact=True,
        check_freq=False,
    )


def test_a_confirmed_pivot_is_known_only_after_its_right_bars() -> None:
    bars = _synthetic(11)
    frame = _streaming_pivot_frame(bars, 2, 3)
    events = np.flatnonzero(frame["pivot_high_event"].to_numpy())
    locations = frame["pivot_high_location"].to_numpy()[events]
    # A pivot at location i is first visible at bar i + right, never earlier.
    assert np.all(events - locations.astype(int) == 3)


def test_invalid_settings_and_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        StreamingSwings.start(0, 2, 0.5)
    bars = _synthetic(0, n=20)
    with pytest.raises(ValueError, match="one value per bar"):
        run_streaming_swings(bars, np.ones(5), left=2, right=2, atr_mult=0.5)
