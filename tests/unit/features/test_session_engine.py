"""Session-level engine selection: the streaming engine equals the batch output for every input.

``session_level_frame(engine="streaming")`` runs the streamed kernel on streamable input and the batch
function otherwise. Each case is compared with ``detect_session_levels`` using ``check_exact=True``.
Monkeypatching shows which path ran: the batch function is replaced in the clean case, and the streamed
kernel is replaced in the NaN case.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.technical import session_engine
from features.technical.session_engine import SESSION_LEVEL_COLUMNS, session_level_frame
from features.technical.structure import detect_session_levels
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


def _synthetic(days: int, seed: int) -> pd.DataFrame:
    """Return a finite multi-day minute series with flat runs, on a tz-naive index.

    Args:
        days: Number of calendar days.
        seed: Random generator seed.

    Returns:
        Bars with open, high, low, close and volume.
    """
    length = days * 1440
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


def _assert_exact(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_batch_engine_is_the_reference() -> None:
    bars = _synthetic(2, 1)
    _assert_exact(
        session_level_frame(bars), detect_session_levels(bars)[list(SESSION_LEVEL_COLUMNS)]
    )


def test_unknown_engine_is_refused() -> None:
    with pytest.raises(ValueError):
        session_level_frame(_synthetic(1, 1), engine="vectorised")


def test_streaming_engine_equals_batch_on_the_example() -> None:
    bars = _example_bars()
    expected = detect_session_levels(bars)[list(SESSION_LEVEL_COLUMNS)]
    _assert_exact(session_level_frame(bars, engine="streaming"), expected)


@pytest.mark.parametrize("seed", range(3))
def test_clean_input_runs_the_stream_and_equals_batch(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    bars = _synthetic(3, 30 + seed)
    expected = detect_session_levels(bars)[list(SESSION_LEVEL_COLUMNS)]

    def batch_called(*args: object, **kwargs: object) -> pd.DataFrame:
        raise AssertionError("the batch function must not run for streamable input")

    monkeypatch.setattr(session_engine, "detect_session_levels", batch_called)
    _assert_exact(session_level_frame(bars, engine="streaming"), expected)


@pytest.mark.parametrize("column", ["high", "low", "close", "volume"])
def test_nan_input_through_streaming_engine_equals_batch(
    column: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bars = _synthetic(3, 41)
    rows = np.arange(40, len(bars), 97)
    bars.loc[bars.index[rows], column] = np.nan
    expected = detect_session_levels(bars)[list(SESSION_LEVEL_COLUMNS)]

    class StreamNotAllowed:
        @staticmethod
        def start(*args: object, **kwargs: object) -> None:
            raise AssertionError("the streamed kernel must not run for NaN input")

    monkeypatch.setattr(session_engine, "StreamingSessionLevels", StreamNotAllowed)
    _assert_exact(session_level_frame(bars, engine="streaming"), expected)


def test_nat_index_falls_back_to_the_batch_error() -> None:
    # The batch function cannot evaluate a NaT index (it raises TypeError), so the streaming engine
    # must fail in the same way rather than stream it.
    bars = _synthetic(2, 5)
    index = bars.index.to_numpy(copy=True)
    index[100] = np.datetime64("NaT")
    bars.index = pd.DatetimeIndex(index)
    with pytest.raises(TypeError):
        detect_session_levels(bars)
    with pytest.raises(TypeError):
        session_level_frame(bars, engine="streaming")


def test_non_chronological_index_falls_back_to_batch() -> None:
    bars = _synthetic(2, 6).iloc[::-1]
    expected = detect_session_levels(bars)[list(SESSION_LEVEL_COLUMNS)]
    _assert_exact(session_level_frame(bars, engine="streaming"), expected)


def test_unordered_windows_fall_back_to_batch() -> None:
    bars = _synthetic(2, 7)
    expected = detect_session_levels(
        bars, asian_start="09:00", asian_end="01:05", london_end="16:30"
    )[list(SESSION_LEVEL_COLUMNS)]
    actual = session_level_frame(
        bars, engine="streaming", asian_start="09:00", asian_end="01:05", london_end="16:30"
    )
    _assert_exact(actual, expected)


def test_disabled_asian_gate_is_reproduced_exactly() -> None:
    bars = _synthetic(3, 8)
    clock = pd.DatetimeIndex(bars.index).time
    asian_rows = (clock >= pd.Timestamp("2000-01-01 01:05").time()) & (
        clock < pd.Timestamp("2000-01-01 09:00").time()
    )
    keep = ~asian_rows | (np.arange(len(bars)) % 1000 == 0)
    bars = bars[keep]
    expected = detect_session_levels(bars)[list(SESSION_LEVEL_COLUMNS)]
    assert expected["asian_high"].isna().all()
    _assert_exact(session_level_frame(bars, engine="streaming"), expected)
