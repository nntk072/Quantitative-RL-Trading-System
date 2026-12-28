from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.trade_ideas.costs import TickQuotes, tick_costs

BAR0 = pd.Timestamp("2026-01-05 10:00:00")  # naive UTC, as the outcome table stores signal times


def _ns(text: str) -> int:
    return int(pd.Timestamp(text, tz="UTC").value)


def _bars(opens: list[float]) -> pd.DataFrame:
    index = pd.date_range(BAR0, periods=len(opens), freq="1min", tz="UTC")
    return pd.DataFrame({"open": opens, "close": opens}, index=index)


def _quotes(ticks: list[tuple[str, float, float]]) -> TickQuotes:
    return TickQuotes(
        ts=np.array([_ns(t) for t, _, _ in ticks], dtype=np.int64),
        bid=np.array([b for _, b, _ in ticks], dtype=float),
        ask=np.array([a for _, _, a in ticks], dtype=float),
    )


def _trade(
    *, won: int, gross: float, exit_bar: int, stop_points: float = 10.0, direction: int = 1
) -> dict[str, object]:
    return {
        "dec": BAR0 + pd.Timedelta(seconds=30),
        "setup_family": "fvg_retest",
        "source_timeframe": "M5",
        "direction": direction,
        "any_level": True,
        "stop_points": stop_points,
        "near_exit": exit_bar,
        "near_gross": gross,
        "near_won": won,
        "near_net": gross,
    }


def _costs(
    trade: dict[str, object], bars: pd.DataFrame, quotes: TickQuotes, max_slip: float = 5.0
) -> pd.Series:
    frame = pd.DataFrame([trade])
    return tick_costs(frame, bars, quotes, max_slip=max_slip, breakeven_buffer=0.0).iloc[0]


def test_target_exit_pays_only_the_entry_spread() -> None:
    bars = _bars([100.0, 100.0, 100.0, 100.0])
    quotes = _quotes([("2026-01-05 10:01:00", 100.0, 100.2)])
    row = _costs(_trade(won=1, gross=2.0, exit_bar=2), bars, quotes)
    assert row["kind"] == "target"
    assert row["entry_cost"] == pytest.approx(0.2)
    assert row["cost"] == pytest.approx(0.2)
    assert row["net_tick"] == pytest.approx((2.0 * 10.0 - 0.2) / (10.0 + 0.1))


def test_entry_adverse_move_is_capped_but_raw_is_kept() -> None:
    bars = _bars([100.0, 100.0, 100.0, 100.0])
    quotes = _quotes([("2026-01-05 10:01:00", 110.0, 110.2)])
    row = _costs(_trade(won=1, gross=2.0, exit_bar=2), bars, quotes, max_slip=5.0)
    assert row["entry_cost"] == pytest.approx(0.2 + 5.0)
    assert row["entry_raw"] == pytest.approx(0.2 + 10.0)
    assert row["refused"] == 1.0


def test_entry_within_the_cap_is_opened() -> None:
    bars = _bars([100.0, 100.0, 100.0, 100.0])
    quotes = _quotes([("2026-01-05 10:01:00", 100.0, 100.2)])
    row = _costs(_trade(won=1, gross=2.0, exit_bar=2), bars, quotes, max_slip=5.0)
    assert row["refused"] == 0.0


def test_stop_exit_pays_the_adverse_move_from_the_stop_level() -> None:
    bars = _bars([100.0, 100.0, 100.0, 100.0])
    # Long, stop 10 points below the open of bar 1: level 90.0. The first tick through it fills at 89.0.
    quotes = _quotes(
        [
            ("2026-01-05 10:01:00", 100.0, 100.2),
            ("2026-01-05 10:02:30", 89.0, 89.2),
        ]
    )
    row = _costs(_trade(won=0, gross=-1.0, exit_bar=2), bars, quotes)
    assert row["kind"] == "stop"
    assert row["exit_slip"] == pytest.approx(1.0)
    assert row["cost"] == pytest.approx(0.2 + 1.0)


def test_missing_entry_quote_is_flagged_and_left_unpriced() -> None:
    bars = _bars([100.0, 100.0, 100.0, 100.0])
    quotes = _quotes([("2026-01-05 10:03:00", 100.0, 100.2)])  # no tick inside bar 1
    row = _costs(_trade(won=1, gross=2.0, exit_bar=2), bars, quotes)
    assert row["missing"] == 1.0
    assert np.isnan(row["cost"])
    assert np.isnan(row["net_tick"])


def test_short_target_exit_pays_the_spread_at_the_target() -> None:
    bars = _bars([100.0, 100.0, 100.0, 100.0])
    # Short, target 20 points under the open of bar 1: the bid reaches 80.0 on the second tick of bar 2.
    quotes = _quotes(
        [
            ("2026-01-05 10:01:00", 100.0, 100.2),
            ("2026-01-05 10:02:10", 90.0, 90.9),
            ("2026-01-05 10:02:30", 80.0, 80.4),
        ]
    )
    row = _costs(_trade(won=1, gross=2.0, exit_bar=2, direction=-1), bars, quotes)
    assert row["entry_cost"] == pytest.approx(0.0)
    assert row["exit_spread"] == pytest.approx(0.4)
    assert row["cost"] == pytest.approx(0.4)


def test_short_day_end_exit_pays_the_spread_once() -> None:
    bars = _bars([100.0, 100.0, 100.0, 100.0])
    # Short closed at the last bar's close of 100.0; the next tick's bid is 1.0 higher.
    quotes = _quotes(
        [
            ("2026-01-05 10:01:00", 100.0, 100.2),
            ("2026-01-05 10:03:00", 101.0, 101.3),
        ]
    )
    row = _costs(_trade(won=0, gross=0.5, exit_bar=2, direction=-1), bars, quotes)
    assert row["kind"] == "day_end"
    assert row["exit_slip"] == pytest.approx(1.0)
    assert row["exit_spread"] == pytest.approx(0.3)
    assert row["cost"] == pytest.approx(1.3)
