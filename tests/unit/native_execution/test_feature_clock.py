"""Action/fill clock checks against feature rows (NATIVE-EXECUTION item 5).

A decision uses the feature row of its bar. The row closes with the bar and is available from that
close; the decision is keyed at the close and the fill at the next bar's open. The binding
``qrl_native.check_decision_clock`` must admit the timing the event-driven backtester really uses,
and must refuse a row used before it closes, a decision before availability, and a fill that is not
strictly after the decision.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tests.unit.native_execution.test_backtest_equivalence import (
    LONG_STOP,
    SHORT_STOP,
    TWO_TRADES,
    _bar_position,
    _bars,
    _run_backtester,
)

qrl_native = pytest.importorskip("qrl_native")

MINUTE = 60_000_000_000


def _ns(index: pd.Index, position: int) -> int:
    return int(pd.Timestamp(index[position]).value)


@pytest.mark.parametrize(
    ("rows", "decisions"),
    [
        pytest.param(LONG_STOP, {1: ("buy", 99.0)}, id="long"),
        pytest.param(SHORT_STOP, {1: ("sell", 101.5)}, id="short"),
        pytest.param(TWO_TRADES, {1: ("buy", 99.0), 4: ("buy", 98.0)}, id="two-trades"),
    ],
)
def test_backtester_decision_and_fill_timing_is_admitted_by_the_clock(
    rows: list[tuple[float, float, float, float, float]],
    decisions: dict[int, tuple[str, float]],
) -> None:
    trades = _run_backtester(rows, decisions)
    bars = _bars(rows)
    submits = trades.loc[trades["type"] == "order_submit"]
    fills = trades.loc[trades["type"] == "order_fill"]
    assert len(submits) == len(fills) == len(decisions)
    for (_, submit), (_, fill) in zip(submits.iterrows(), fills.iterrows(), strict=True):
        decision_bar = int(submit["decision_bar"])
        fill_bar = _bar_position(bars, fill["time"])
        assert fill_bar == decision_bar + 1
        open_ns = _ns(bars.index, decision_bar)
        close_ns = open_ns + MINUTE
        assert close_ns == _ns(bars.index, fill_bar)
        # The feature row closes with its bar and is available from that close.
        qrl_native.check_decision_clock(
            open_ns,
            close_ns,
            close_ns,
            close_ns,
            10 * decision_bar + 2,
            close_ns,
            10 * fill_bar + 1,
        )


def test_clock_refuses_a_row_used_before_its_bar_closes() -> None:
    open_ns, close_ns = 0, MINUTE
    with pytest.raises(ValueError, match="before its bar closes"):
        qrl_native.check_decision_clock(open_ns, close_ns, open_ns, close_ns, 2, close_ns, 3)


def test_clock_refuses_a_decision_taken_before_the_row_is_available() -> None:
    open_ns, close_ns = 0, MINUTE
    with pytest.raises(ValueError, match="before the feature row is available"):
        qrl_native.check_decision_clock(open_ns, close_ns, close_ns, close_ns - 1, 2, close_ns, 3)


def test_clock_refuses_a_fill_that_is_not_strictly_after_the_decision() -> None:
    open_ns, close_ns = 0, MINUTE
    with pytest.raises(ValueError, match="strictly after"):
        qrl_native.check_decision_clock(open_ns, close_ns, close_ns, close_ns, 2, close_ns, 2)


def test_clock_refuses_a_bar_that_does_not_close_after_it_opens() -> None:
    with pytest.raises(ValueError, match="closes after it opens"):
        qrl_native.check_decision_clock(MINUTE, MINUTE, MINUTE, MINUTE, 2, MINUTE, 3)
