from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from evaluation.trade_ideas.costs import TickQuotes
from evaluation.trade_ideas.stop_geometry import (
    EXIT_DAY_END,
    EXIT_STOP,
    EXIT_TARGET,
    fixed_stop_paths,
    own_atr_points,
    priced_fixed_stop,
    session_ranges,
)

START = pd.Timestamp("2025-01-02 14:30:00", tz="UTC")  # 08:30 in Chicago, winter time


def _bars(
    rows: list[tuple[float, float, float, float]], start: pd.Timestamp = START
) -> pd.DataFrame:
    index = pd.date_range(start, periods=len(rows), freq="1min", tz="UTC")
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)
    return frame


def _paths(
    bars: pd.DataFrame, stop: float, rr: float = 1.0, side: int = 1
) -> dict[str, NDArray[Any]]:
    arrays = tuple(bars[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    return fixed_stop_paths(
        np.array([0]),
        np.array([len(bars)]),
        np.array([side]),
        np.array([stop], float),
        arrays,
        reward_risk=(rr,),
    )


def test_stop_and_target_on_one_bar_count_as_the_stop() -> None:
    # Entry at 100 with a 2-point stop: the second bar's low is 97 (stop) and its high is 103 (1R = 102).
    bars = _bars([(100.0, 101.0, 99.5, 100.0), (100.0, 103.0, 97.0, 98.0)])
    out = _paths(bars, stop=2.0, rr=1.0)
    assert out["rr1_how"][0] == EXIT_STOP
    assert out["rr1_gross"][0] == pytest.approx(-1.0)
    assert out["rr1_won"][0] == 0.0
    assert out["rr1_exit"][0] == 1


def test_target_reached_before_any_stop() -> None:
    bars = _bars([(100.0, 101.0, 99.5, 100.5), (100.5, 102.5, 99.8, 102.0)])
    out = _paths(bars, stop=2.0, rr=1.0)
    assert out["rr1_how"][0] == EXIT_TARGET
    assert out["rr1_gross"][0] == pytest.approx(1.0)
    assert out["rr1_won"][0] == 1.0
    assert out["rr1_exit"][0] == 1


def test_neither_stop_nor_target_marks_to_the_day_close() -> None:
    bars = _bars([(100.0, 101.0, 99.5, 100.5), (100.5, 101.2, 99.8, 100.5)])
    out = _paths(bars, stop=2.0, rr=1.0)
    assert out["rr1_how"][0] == EXIT_DAY_END
    assert out["rr1_gross"][0] == pytest.approx(0.25)
    assert out["rr1_exit"][0] == 1


def test_short_side_mirrors_the_long_rules() -> None:
    bars = _bars([(100.0, 100.5, 99.0, 99.5), (99.5, 103.0, 98.5, 102.5)])
    out = _paths(bars, stop=2.0, rr=1.0, side=-1)
    assert out["rr1_how"][0] == EXIT_STOP
    assert out["rr1_gross"][0] == pytest.approx(-1.0)


def test_session_range_counts_only_the_cash_session_and_the_full_day() -> None:
    # In January, Chicago is UTC-6: 14:29 UTC is 08:29 (before the open), 21:00 UTC is 15:00 (end, exclusive).
    stamps = [
        pd.Timestamp("2025-01-02 14:29", tz="UTC"),  # outside: before the open
        pd.Timestamp("2025-01-02 14:30", tz="UTC"),  # 08:30, inside: high 11, low 9
        pd.Timestamp("2025-01-02 14:31", tz="UTC"),  # 08:31, inside: high 12, low 8
        pd.Timestamp("2025-01-02 20:59", tz="UTC"),  # 14:59, inside: high 11, low 7
        pd.Timestamp("2025-01-02 21:00", tz="UTC"),  # 15:00, outside: end is exclusive
    ]
    rows = [
        (10.0, 13.0, 4.0, 10.0),
        (10.0, 11.0, 9.0, 10.0),
        (10.0, 12.0, 8.0, 10.0),
        (10.0, 11.0, 7.0, 10.0),
        (10.0, 13.0, 6.0, 10.0),
    ]
    bars = pd.DataFrame(
        rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(stamps)
    )
    so_far, full = session_ranges(bars, "America/Chicago", "08:30", "15:00")
    assert np.isnan(so_far[0]) and np.isnan(full[0])
    assert so_far[1] == pytest.approx(2.0)
    assert so_far[2] == pytest.approx(4.0)
    assert so_far[3] == pytest.approx(5.0)
    assert full[1] == pytest.approx(5.0)
    assert full[2] == pytest.approx(5.0)
    assert np.isnan(so_far[4]) and np.isnan(full[4])


def test_own_atr_uses_the_last_feature_row_at_or_before_the_decision() -> None:
    index = pd.DatetimeIndex([START, START + pd.Timedelta(minutes=5)])
    features = pd.DataFrame({"atr_points": [3.0, 4.0], "M5_atr_points": [10.0, 11.0]}, index=index)
    decisions = np.array(
        [
            (START + pd.Timedelta(minutes=2)).value,
            (START + pd.Timedelta(minutes=6)).value,
            (START - pd.Timedelta(minutes=1)).value,
        ],
        dtype=np.int64,
    )
    out = own_atr_points(features, ["M1", "M5", "M5"], decisions)
    assert out[0] == pytest.approx(3.0)
    assert out[1] == pytest.approx(11.0)
    assert np.isnan(out[2])


def test_priced_fixed_stop_charges_the_spread_and_the_stop_slippage() -> None:
    bars = _bars(
        [
            (100.0, 100.0, 99.5, 100.2),
            (100.2, 100.5, 97.5, 98.0),
            (98.0, 98.5, 97.0, 97.5),
        ]
    )

    def ns(text: str) -> int:
        return int(pd.Timestamp(text, tz="UTC").value)

    quotes = TickQuotes(
        ts=np.array([ns("2025-01-02 14:30:10"), ns("2025-01-02 14:31:05")], dtype=np.int64),
        bid=np.array([99.9, 97.9]),
        ask=np.array([100.0, 98.0]),
    )
    out = priced_fixed_stop(
        pd.DatetimeIndex([pd.Timestamp("2025-01-02 14:29:30", tz="UTC")]),
        np.array(["po3"], dtype=object),
        np.array(["M1"], dtype=object),
        np.array([1]),
        np.array([2.0]),
        np.array([-1.0]),
        np.array([0.0]),
        np.array([1.0]),
        bars,
        quotes,
        max_slip=5.0,
        breakeven_buffer=2.0,
    )
    # Entry: spread 0.1 at the first quote, no adverse move. Stop: the bid reaches 98.0 at 97.9, slippage 0.1.
    assert out["cost"][0] == pytest.approx(0.2)
    assert out["net"][0] == pytest.approx((-1.0 * 2.0 - 0.2) / (2.0 + 0.1))
    assert out["refused"][0] == 0.0
    assert out["missing"][0] == 0.0
    assert out["exit_name"][0] == "stop"
