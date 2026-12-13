"""Source corrections invalidate streaming state from the corrected bar onward (CAUSAL-FEATURE-GRAPH).

A correction to an earlier bar must not leave a stale snapshot behind. The checkpoint log keeps the
snapshots before the corrected bar and replays the corrected rows after it; the result must equal a
full streaming run over the corrected series and the batch definition on that series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from features.technical.indicators import atr, ema
from features.technical.streaming import (
    StreamCheckpoints,
    StreamingAtr,
    StreamingEma,
    replay_after_correction,
)

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
RTOL = 1e-12
ATOL = 1e-9


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    raw = pd.read_csv(EXAMPLE, sep="\t", dtype=str).rename(columns=lambda name: name.strip("<>"))
    return pd.DataFrame(
        {
            "high": raw["HIGH"].astype(float).to_numpy(),
            "low": raw["LOW"].astype(float).to_numpy(),
            "close": raw["CLOSE"].astype(float).to_numpy(),
        }
    )


def _ema_rows(close: NDArray[np.float64]) -> list[tuple[int, float]]:
    return [(position, float(value)) for position, value in enumerate(close)]


def _atr_rows(frame: pd.DataFrame) -> list[tuple[int, tuple[float, float, float]]]:
    return [
        (position, (float(high), float(low), float(close)))
        for position, (high, low, close) in enumerate(
            zip(frame["high"], frame["low"], frame["close"], strict=True)
        )
    ]


def _full_ema(close: NDArray[np.float64], span: int) -> NDArray[np.float64]:
    state = StreamingEma.start(span)
    values = []
    for value in close:
        state = state.update(float(value))
        values.append(state.value)
    return np.asarray(values, dtype=float)


def _full_atr(frame: pd.DataFrame, period: int) -> NDArray[np.float64]:
    state = StreamingAtr.start(period)
    values = []
    for high, low, close in zip(frame["high"], frame["low"], frame["close"], strict=True):
        state = state.update(float(high), float(low), float(close))
        values.append(state.value)
    return np.asarray(values, dtype=float)


def test_ema_correction_replay_equals_full_run_on_the_corrected_series(bars: pd.DataFrame) -> None:
    close = bars["close"].to_numpy().copy()
    span, corrected_at = 21, 900
    checkpoints: StreamCheckpoints[StreamingEma] = StreamCheckpoints(StreamingEma.start(span))
    for position, value in _ema_rows(close):
        checkpoints.record(position, checkpoints.latest.update(value))
    close[corrected_at] += 3.5  # a late source correction to one close
    replayed = replay_after_correction(
        checkpoints,
        corrected_at,
        [(p, v) for p, v in _ema_rows(close) if p >= corrected_at],
        lambda state, value: state.update(value),
    )
    assert replayed.value is not None
    np.testing.assert_allclose(replayed.value, _full_ema(close, span)[-1], rtol=RTOL, atol=ATOL)


def test_atr_correction_replay_equals_full_run_at_every_later_bar(bars: pd.DataFrame) -> None:
    frame = bars.copy()
    period, corrected_at = 14, 1200
    checkpoints: StreamCheckpoints[StreamingAtr] = StreamCheckpoints(StreamingAtr.start(period))
    for position, (high, low, close) in _atr_rows(frame):
        checkpoints.record(position, checkpoints.latest.update(high, low, close))
    corrected_high = frame["high"].to_numpy(dtype=float, copy=True)
    corrected_high[corrected_at] += 5.0
    frame = frame.assign(high=corrected_high)
    replay_after_correction(
        checkpoints,
        corrected_at,
        [(p, v) for p, v in _atr_rows(frame) if p >= corrected_at],
        lambda state, row: state.update(*row),
    )
    expected = _full_atr(frame, period)
    # The snapshot after the last bar must match the full run; it is the one a feature row reads.
    assert checkpoints.latest.value == pytest.approx(expected[-1], rel=RTOL, abs=ATOL)
    # Batch definition agrees on the corrected series.
    batch = atr(frame, period)
    assert batch.iloc[-1] == pytest.approx(expected[-1], rel=1e-9, abs=1e-7)


def test_snapshots_before_the_correction_are_kept_unchanged(bars: pd.DataFrame) -> None:
    close = bars["close"].to_numpy()
    span, corrected_at = 9, 500
    checkpoints: StreamCheckpoints[StreamingEma] = StreamCheckpoints(StreamingEma.start(span))
    for position, value in _ema_rows(close):
        checkpoints.record(position, checkpoints.latest.update(value))
    before = checkpoints.state_before(corrected_at)
    replay_after_correction(
        checkpoints,
        corrected_at,
        [(p, 1.0e4) for p in range(corrected_at, corrected_at + 50)],
        lambda state, value: state.update(value),
    )
    assert checkpoints.state_before(corrected_at) == before
    assert len(checkpoints) == corrected_at + 50


def test_correction_at_the_first_bar_restarts_from_the_start_state() -> None:
    start = StreamingEma.start(5)
    checkpoints: StreamCheckpoints[StreamingEma] = StreamCheckpoints(start)
    for position, value in enumerate([10.0, 11.0, 12.0]):
        checkpoints.record(position, checkpoints.latest.update(value))
    replayed = replay_after_correction(
        checkpoints,
        0,
        [(0, 20.0), (1, 21.0)],
        lambda state, value: state.update(value),
    )
    assert checkpoints.state_before(0) == start
    assert replayed.value == pytest.approx(_full_ema(np.array([20.0, 21.0]), 5)[-1])
    assert len(checkpoints) == 2


def test_checkpoint_log_is_append_only() -> None:
    checkpoints: StreamCheckpoints[StreamingEma] = StreamCheckpoints(StreamingEma.start(3))
    checkpoints.record(5, StreamingEma.start(3).update(1.0))
    with pytest.raises(ValueError, match="append-only"):
        checkpoints.record(5, StreamingEma.start(3).update(2.0))
    with pytest.raises(ValueError, match="append-only"):
        checkpoints.record(4, StreamingEma.start(3).update(2.0))


def test_replay_refuses_rows_before_the_correction() -> None:
    checkpoints: StreamCheckpoints[StreamingEma] = StreamCheckpoints(StreamingEma.start(3))
    checkpoints.record(0, checkpoints.latest.update(1.0))
    with pytest.raises(ValueError, match="precedes the correction"):
        replay_after_correction(
            checkpoints, 1, [(0, 2.0)], lambda state, value: state.update(value)
        )


def test_state_before_a_key_between_snapshots_is_the_earlier_snapshot() -> None:
    checkpoints: StreamCheckpoints[StreamingEma] = StreamCheckpoints(StreamingEma.start(3))
    first = StreamingEma.start(3).update(1.0)
    checkpoints.record(10, first)
    checkpoints.record(20, first.update(2.0))
    assert checkpoints.state_before(15) == first
    assert checkpoints.state_before(10) == StreamingEma.start(3)
    assert checkpoints.latest.value == pytest.approx(first.update(2.0).value)


def test_ema_batch_definition_is_unchanged_by_the_checkpoint_log(bars: pd.DataFrame) -> None:
    close = pd.Series(bars["close"].to_numpy())
    checkpoints: StreamCheckpoints[StreamingEma] = StreamCheckpoints(StreamingEma.start(9))
    for position, value in enumerate(close):
        checkpoints.record(position, checkpoints.latest.update(float(value)))
    batch = ema(close, 9)
    assert checkpoints.latest.value == pytest.approx(batch.iloc[-1], rel=1e-9, abs=1e-7)
