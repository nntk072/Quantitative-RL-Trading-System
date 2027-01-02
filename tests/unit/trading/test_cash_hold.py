"""Lot fit and cash-hold simulation for the US100 loss rules."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from trading.baselines.cash_hold import (
    fit_hold_lots,
    fit_session_hold_lots,
    simulate_hold,
    simulate_session_hold,
    swap_usd_per_lot,
)

# Account and contract figures the caller supplies; these mirror the configured US100 account.
INITIAL_BALANCE = 100_000.0
MAX_LOSS_USD = 10_000.0
DAILY_LOSS_USD = 5_000.0
POINT_SIZE = 0.01
CONTRACT_SIZE = 1.0
LEVERAGE_INTRADAY = 50
LEVERAGE_SWING = 15


def _bars(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(t, tz="Etc/GMT-3") for t, _, _ in rows])
    return pd.DataFrame(
        {"close": [c for _, c, _ in rows], "low": [lo for _, _, lo in rows]},
        index=idx,
    )


def _hold(**overrides: Any) -> dict[str, Any]:
    """Return the full keyword set for ``simulate_hold`` with the given overrides."""
    kwargs: dict[str, Any] = {
        "initial_balance": INITIAL_BALANCE,
        "max_loss_usd": MAX_LOSS_USD,
        "daily_loss_usd": DAILY_LOSS_USD,
        "swap_per_lot": 0.0,
        "spread": 0.0,
        "obs_window": 0,
        "leverage_intraday": LEVERAGE_INTRADAY,
        "leverage_swing": LEVERAGE_SWING,
        "contract_size": CONTRACT_SIZE,
    }
    kwargs.update(overrides)
    return kwargs


def _session(**overrides: Any) -> dict[str, Any]:
    """Return the full keyword set for the session hold functions with the given overrides."""
    kwargs: dict[str, Any] = {
        "initial_balance": INITIAL_BALANCE,
        "max_loss_usd": MAX_LOSS_USD,
        "daily_loss_usd": DAILY_LOSS_USD,
        "spread": 0.0,
        "obs_window": 0,
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.unit
def test_swap_points_convert_at_one_cent() -> None:
    assert swap_usd_per_lot(-675.12, POINT_SIZE, CONTRACT_SIZE) == pytest.approx(-6.7512)


@pytest.mark.unit
def test_fit_uses_the_tighter_of_max_loss_and_daily_loss() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-07 16:30", 90.0, 40.0),
        ]
    )
    fitted = fit_hold_lots(
        bars,
        max_loss_usd=MAX_LOSS_USD,
        daily_loss_usd=DAILY_LOSS_USD,
        swap_per_lot=0.0,
        spread=0.0,
        obs_window=0,
    )
    # Adverse from entry is 60 points. The session drop is 50, so $5,000 binds.
    assert fitted["lots_from_max_loss"] == pytest.approx(10_000 / 60)
    assert fitted["lots_from_daily_loss"] == pytest.approx(5_000 / 50)
    assert fitted["lots"] == pytest.approx(5_000 / 50)


@pytest.mark.unit
def test_fit_rejects_empty_post_warmup_data_and_paths_without_adverse_move() -> None:
    one_bar = _bars([("2025-01-06 16:30", 100.0, 99.0)])
    with pytest.raises(ValueError, match="after the observation window"):
        fit_hold_lots(
            one_bar,
            max_loss_usd=MAX_LOSS_USD,
            daily_loss_usd=DAILY_LOSS_USD,
            swap_per_lot=0.0,
            spread=0.0,
            obs_window=1,
        )

    rising = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 110.0, 101.0),
        ]
    )
    with pytest.raises(ValueError, match="no adverse move"):
        fit_hold_lots(
            rising,
            max_loss_usd=MAX_LOSS_USD,
            daily_loss_usd=DAILY_LOSS_USD,
            swap_per_lot=0.0,
            spread=0.0,
            obs_window=0,
        )


@pytest.mark.unit
def test_hold_closes_when_the_max_loss_is_reached() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 80.0, 70.0),
        ]
    )
    out = simulate_hold(bars, lots=1.0, **_hold(max_loss_usd=10.0, daily_loss_usd=5_000.0))
    assert out["reason"] == "max_loss"
    assert out["total_pnl"] == pytest.approx(-10.0)
    assert out["margin_ok"] is True


@pytest.mark.unit
def test_hold_closes_on_daily_loss_and_counts_wednesday_swap_three_times() -> None:
    daily_loss_bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 99.0, 98.0),
        ]
    )
    daily_loss = simulate_hold(
        daily_loss_bars,
        lots=1.0,
        **_hold(max_loss_usd=1_000.0, daily_loss_usd=1.0),
    )
    assert daily_loss["reason"] == "daily_loss"
    assert daily_loss["total_pnl"] == pytest.approx(-1.0)

    overnight_bars = _bars(
        [
            ("2025-01-08 16:30", 100.0, 100.0),
            ("2025-01-09 16:30", 100.0, 99.0),
        ]
    )
    overnight = simulate_hold(
        overnight_bars,
        lots=1.0,
        **_hold(max_loss_usd=1_000.0, daily_loss_usd=1_000.0, swap_per_lot=-1.0),
    )
    assert overnight["reason"] == "held_to_end"
    assert overnight["swap_pnl"] == pytest.approx(-3.0)


@pytest.mark.unit
def test_hold_drawdown_is_measured_on_bar_low_equity() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 100.0, 80.0),
            ("2025-01-06 16:32", 110.0, 110.0),
        ]
    )
    out = simulate_hold(bars, lots=10.0, **_hold())
    # Equity marks at the lows on a 100,000 balance: 100,000, 99,800, 100,100. The fall is 200.
    assert out["max_drawdown_pct"] == pytest.approx(0.2)


@pytest.mark.unit
def test_session_fit_uses_the_worst_cumulative_fall_and_the_daily_cap() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 95.0, 90.0),
            ("2025-01-07 16:30", 95.0, 95.0),
            ("2025-01-07 16:31", 94.0, 80.0),
        ]
    )
    fitted = fit_session_hold_lots(bars, **_session())
    # Session 1 nets -5 per lot and its low is -10. Session 2 opens at -5 and reaches -20 at its
    # low, so the worst fall from the start is 20 per lot. Its worst fall from its own start is 15.
    assert fitted["lots_from_max_loss"] == pytest.approx(10_000 / 20)
    assert fitted["lots_from_daily_loss"] == pytest.approx(5_000 / 15)
    assert fitted["lots"] == pytest.approx(5_000 / 15)


@pytest.mark.unit
def test_session_hold_closes_on_daily_loss_then_stops_at_max_loss() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 95.0, 90.0),
            ("2025-01-07 16:30", 95.0, 95.0),
            ("2025-01-07 16:31", 94.0, 80.0),
            ("2025-01-08 16:30", 94.0, 94.0),
        ]
    )
    out = simulate_session_hold(bars, 600.0, **_session())
    # Session 1 hits the $5,000 daily cap and ends at -5,000. Session 2 then reaches the
    # $10,000 maximum loss and the run stops, so session 3 is never traded.
    assert out["sessions"] == 2
    assert out["breach_count"] == 2
    assert out["total_pnl"] == pytest.approx(-10_000.0)
    assert out["total_return_pct"] == pytest.approx(-10.0)


@pytest.mark.unit
def test_session_hold_carries_realized_pnl_across_sessions() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 102.0, 100.0),
            ("2025-01-07 16:30", 102.0, 102.0),
            ("2025-01-07 16:31", 101.0, 101.0),
        ]
    )
    out = simulate_session_hold(bars, 10.0, **_session())
    # Session 1: 100 to 102, +20. Session 2: 102 to 101, -10. Net +10 at 10 lots.
    # The session-2 low marks 100,010, which is 10 below the 100,020 peak.
    assert out["sessions"] == 2
    assert out["breach_count"] == 0
    assert out["total_pnl"] == pytest.approx(10.0)
    assert out["max_drawdown_pct"] == pytest.approx(10 / 100_020 * 100)
