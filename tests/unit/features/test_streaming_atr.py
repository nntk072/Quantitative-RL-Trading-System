"""Bit-equality of the exact streaming ATR with the batch ``atr`` column (CAUSAL-FEATURE-GRAPH item 5).

The batch definition is :func:`features.technical.indicators.atr`. :class:`StreamingAtrExact` runs the
same pandas ``ewm(adjust=False)`` recursion with the same floating-point operations, so every row must
match the batch exactly: compared here as int64 bit patterns, so even a sign of zero differs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from features.technical.indicators import atr
from features.technical.streaming_atr import StreamingAtrExact, atr_streaming
from market_data.arrow_schemas import mt5_export_to_bars

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"


def _example_bars() -> pd.DataFrame:
    raw = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda n: n.strip("<>"))
    table, _ = mt5_export_to_bars(raw, instrument_id="US100.cash", timeframe="M1")
    bars: pd.DataFrame = table.select(
        ["event_time", "open", "high", "low", "close", "volume"]
    ).to_pandas()
    bars.index = pd.DatetimeIndex(bars.pop("event_time"))
    return bars


def _synthetic(length: int, seed: int, nan_rate: float = 0.0) -> pd.DataFrame:
    """Return a deterministic OHLC path with flat runs; optionally inject NaN into the OHLC cells.

    Args:
        length: Number of bars.
        seed: Random generator seed.
        nan_rate: Fraction of cells set to NaN, chosen independently per column.

    Returns:
        Bars with high, low and close on a minute index.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 1.5, length)
    steps[rng.integers(0, length, size=length // 10 + 1)] = 0.0
    close = 2.0e4 + np.cumsum(steps)
    open_ = close - rng.normal(0.0, 0.4, length)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 1.0, length))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 1.0, length))
    frame = pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2025-03-03 00:00", periods=length, freq="min"),
    )
    if nan_rate > 0.0:
        for column in ("high", "low", "close"):
            hit = rng.random(length) < nan_rate
            frame.loc[hit, column] = np.nan
    return frame


def _stream(bars: pd.DataFrame, period: int) -> npt.NDArray[np.float64]:
    return atr_streaming(bars, period)


def _assert_bit_equal(bars: pd.DataFrame, period: int) -> None:
    batch = atr(bars, period).to_numpy(dtype=float)
    streamed = _stream(bars, period)
    assert streamed.shape == batch.shape
    mismatched = np.flatnonzero(streamed.view(np.int64) != batch.view(np.int64))
    assert mismatched.size == 0, f"first mismatch at row {mismatched[:5]}"


@pytest.mark.parametrize("period", [5, 14])
def test_streaming_atr_is_bit_equal_to_batch_on_the_example(period: int) -> None:
    _assert_bit_equal(_example_bars(), period)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("period", [1, 5, 14, 50])
def test_streaming_atr_is_bit_equal_on_synthetic_series(seed: int, period: int) -> None:
    _assert_bit_equal(_synthetic(600 + 37 * seed, seed), period)


@pytest.mark.parametrize("seed", range(6))
def test_streaming_atr_is_bit_equal_with_nan_injected(seed: int) -> None:
    _assert_bit_equal(_synthetic(800, 100 + seed, nan_rate=0.05), 14)


def test_streaming_atr_is_bit_equal_with_a_leading_nan_run() -> None:
    bars = _synthetic(300, 7)
    bars.iloc[:20, :] = np.nan
    _assert_bit_equal(bars, 14)


@pytest.mark.parametrize("length", [1, 2, 3])
def test_streaming_atr_is_bit_equal_on_short_series(length: int) -> None:
    _assert_bit_equal(_synthetic(length, 11), 14)


def test_streaming_atr_is_bit_equal_with_a_flat_final_candle() -> None:
    bars = _synthetic(200, 5)
    last = float(bars["close"].iloc[-2])
    bars.iloc[-1] = [last, last, last]
    _assert_bit_equal(bars, 14)
    streamed = _stream(bars, 14)
    assert np.isfinite(streamed[-1])


def test_streaming_atr_prefix_invariance() -> None:
    bars = _example_bars()
    full = _stream(bars, 14)
    for cut in (1, 2, 14, 15, 500, 1733):
        prefix = _stream(bars.iloc[:cut], 14)
        assert prefix.view(np.int64).tolist() == full[:cut].view(np.int64).tolist()


def test_streaming_atr_snapshot_resumes_to_the_continuous_run() -> None:
    bars = _example_bars()
    continuous = _stream(bars, 14)
    split = 1000
    state = StreamingAtrExact.start(14)
    for high, low, close in zip(
        bars["high"].iloc[:split], bars["low"].iloc[:split], bars["close"].iloc[:split], strict=True
    ):
        state = state.update(float(high), float(low), float(close))
    resumed = []
    for high, low, close in zip(
        bars["high"].iloc[split:], bars["low"].iloc[split:], bars["close"].iloc[split:], strict=True
    ):
        state = state.update(float(high), float(low), float(close))
        resumed.append(state.value)
    assert np.array_equal(np.asarray(resumed).view(np.int64), continuous[split:].view(np.int64))


def test_streaming_atr_refuses_bad_period_and_alpha() -> None:
    with pytest.raises(ValueError):
        StreamingAtrExact.start(0)
    with pytest.raises(ValueError):
        StreamingAtrExact.start(14).mean.start(0.0)
