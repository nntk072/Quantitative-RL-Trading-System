"""Hand-calculated fixtures for the episode-ledger metric definitions.

Expected values are derived from the definitions in the module docstrings and
the arithmetic shown in each comment, not from the engine's output. The
arithmetic uses periods per year of 4 so annualisation stays exact.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from evaluation.ledger import EpisodeMetrics, evaluate_episode_ledger
from tests.unit.evaluation.ledger_engine_support import (
    Fixture,
    lifecycle,
    snapshot,
    spec,
    write,
)


def _three_bar_fixture() -> Fixture:
    """Equity 100 -> 110 -> 99 -> 108.9 with one completed position of +8.9.

    Bar returns are +0.1, -0.1, and +0.1 because 110/100, 99/110, and 108.9/99
    are 1.1, 0.9, and 1.1. Sessions: session 0 closes at 99 from 100, and
    session 1 closes at 108.9 from 99.

    Returns:
        The fixture.
    """
    return Fixture(
        name="hand_three_bar",
        spec=spec(periods_per_year=4, n_sessions=2),
        equity=[110.0, 99.0, 108.9],
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "close", pnl=8.9, net_pnl=8.9, complete=True),
        ],
        account_state=[
            snapshot(0, 110.0, 100.0),
            snapshot(0, 99.0, 100.0),
            snapshot(1, 108.9, 99.0),
        ],
        breach_events=[],
    )


def test_ratio_metrics_match_hand_derivation(tmp_path: Path) -> None:
    """Sharpe and Sortino reduce to 1/sqrt(3) and 2/sqrt(3) for returns (+a, -a, +a).

    The mean is a/3. Deviations from it are 2a/3, -4a/3, and 2a/3, whose squares sum
    to 8a^2/3. Dividing by n - 1 = 2 gives a sample variance of 4a^2/3, so the sample
    standard deviation is 2a/sqrt(3). Sharpe is (a/3) / (2a/sqrt(3)) * sqrt(4), which is
    1/sqrt(3). Downside returns are (0, -a, 0) with mean square a^2/3, so the RMS is
    a/sqrt(3) and Sortino is (a/3) / (a/sqrt(3)) * 2, which is 2/sqrt(3).

    Args:
        tmp_path: Pytest temporary directory.
    """
    metrics = _metrics(_three_bar_fixture(), tmp_path)

    assert metrics.sharpe == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-12)
    assert metrics.sortino == pytest.approx(2.0 / math.sqrt(3.0), rel=1e-12)


def test_drawdown_return_and_calmar_match_hand_derivation(tmp_path: Path) -> None:
    """Drawdown is 1 - 99/110 = 0.1; total PnL is 8.9; Calmar uses the annualised log return.

    Years equal 3 bar intervals / 4 periods per year = 0.75. The annualised return is
    1.089^(1/0.75) - 1, so Calmar is that value divided by the 0.1 drawdown.

    Args:
        tmp_path: Pytest temporary directory.
    """
    metrics = _metrics(_three_bar_fixture(), tmp_path)

    assert metrics.max_drawdown == pytest.approx(0.1, rel=1e-12)
    assert metrics.total_pnl == pytest.approx(8.9, rel=1e-12)
    assert metrics.total_return_pct == pytest.approx(8.9, rel=1e-12)
    assert metrics.calmar == pytest.approx((1.089 ** (1.0 / 0.75) - 1.0) / 0.1, rel=1e-12)


def test_trade_and_turnover_statistics_match_hand_derivation(tmp_path: Path) -> None:
    """One winning completed position gives profit factor inf, win rate 1, and expectancy 8.9.

    Turnover is one completed position over three equity observations, which is 1/3.

    Args:
        tmp_path: Pytest temporary directory.
    """
    metrics = _metrics(_three_bar_fixture(), tmp_path)

    assert metrics.n_trades == 1
    assert metrics.profit_factor == math.inf
    assert metrics.win_rate == 1.0
    assert metrics.expectancy == pytest.approx(8.9, rel=1e-12)
    assert metrics.avg_trade == metrics.expectancy
    assert metrics.turnover == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert metrics.max_consec_loss == 0


def test_daily_returns_match_hand_derivation(tmp_path: Path) -> None:
    """Session 0 returns 99/100 - 1 = -1%; session 1 returns 108.9/99 - 1 = +10%.

    Their mean is 4.5%, and the sample standard deviation is 11/sqrt(2) = sqrt(60.5).

    Args:
        tmp_path: Pytest temporary directory.
    """
    metrics = _metrics(_three_bar_fixture(), tmp_path)

    assert metrics.daily_return_count == 2
    assert metrics.daily_return_mean_pct == pytest.approx(4.5, rel=1e-12)
    assert metrics.daily_return_std_pct == pytest.approx(math.sqrt(60.5), rel=1e-12)
    assert metrics.daily_return_min_pct == pytest.approx(-1.0, rel=1e-12)
    assert metrics.daily_return_max_pct == pytest.approx(10.0, rel=1e-12)
    assert metrics.daily_return_availability is None


def test_survivor_is_right_censored_at_observed_sessions(tmp_path: Path) -> None:
    """A path with no breach is censored at its two observed sessions.

    Args:
        tmp_path: Pytest temporary directory.
    """
    metrics = _metrics(_three_bar_fixture(), tmp_path)

    assert metrics.time_to_ruin_sessions == 2
    assert metrics.ruin_event_observed is False
    assert metrics.ruin_time_censored is True
    assert metrics.time_to_ruin_availability is None


def test_breach_counts_and_rate_match_hand_derivation(tmp_path: Path) -> None:
    """A breach on session 1 of two sessions gives one event, one session, and rate 1/2.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="hand_breach_rate",
        spec=spec(n_sessions=2, n_breach_sessions=1, breach_count=1),
        equity=[110.0, 99.0, 108.9],
        trades=[lifecycle("p1", "close", pnl=8.9, net_pnl=8.9, complete=True)],
        account_state=[
            snapshot(0, 110.0, 100.0),
            snapshot(0, 99.0, 100.0),
            snapshot(1, 108.9, 99.0),
        ],
        breach_events=[{"session_id": 1}],
    )

    metrics = _metrics(fixture, tmp_path)

    assert metrics.breach_event_count == 1
    assert metrics.breach_event_count_availability is None
    assert metrics.breach_session_count == 1
    assert metrics.breach_rate == pytest.approx(0.5, rel=1e-12)
    assert metrics.breach_rate_availability is None
    assert metrics.time_to_ruin_sessions == 2
    assert metrics.ruin_event_observed is True
    assert metrics.ruin_time_censored is False


def test_negative_path_matches_hand_derivation(tmp_path: Path) -> None:
    """Two losing positions of -5 give profit factor 0, expectancy -5, and streak 2.

    The path 100 -> 95 -> 90 has drawdown 0.1 from its peak of 100. Over 2 bar intervals
    at 4 periods per year, the annualised return is 0.9^2 - 1 = -0.19, so Calmar is -1.9.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="hand_negative",
        spec=spec(n_sessions=1),
        equity=[95.0, 90.0],
        trades=[
            lifecycle("p1", "close", pnl=-5.0, net_pnl=-5.0, complete=True),
            lifecycle("p2", "close", pnl=-5.0, net_pnl=-5.0, complete=True),
        ],
        account_state=[snapshot(0, 95.0, 100.0), snapshot(0, 90.0, 100.0)],
        breach_events=[],
    )

    metrics = _metrics(fixture, tmp_path)

    assert metrics.total_pnl == pytest.approx(-10.0, rel=1e-12)
    assert metrics.total_return_pct == pytest.approx(-10.0, rel=1e-12)
    assert metrics.max_drawdown == pytest.approx(0.1, rel=1e-12)
    assert metrics.calmar == pytest.approx(-1.9, rel=1e-12)
    assert metrics.profit_factor == 0.0
    assert metrics.win_rate == 0.0
    assert metrics.expectancy == pytest.approx(-5.0, rel=1e-12)
    assert metrics.max_consec_loss == 2
    assert metrics.turnover == pytest.approx(2.0 / 2.0, rel=1e-12)


def test_profit_factor_and_streaks_match_hand_derivation(tmp_path: Path) -> None:
    """PnLs (3, -1, 2, -4, -2, 5) give profit factor 10/7, win rate 1/2, and expectancy 1/2.

    The sign sequence is + - + - - +, so the longest losing streak is 2.

    Args:
        tmp_path: Pytest temporary directory.
    """
    pnls = [3.0, -1.0, 2.0, -4.0, -2.0, 5.0]
    fixture = Fixture(
        name="hand_trade_stats",
        spec=spec(n_sessions=1),
        equity=[100.0, 101.0],
        trades=[
            lifecycle(f"p{i}", "close", pnl=value, net_pnl=value, complete=True)
            for i, value in enumerate(pnls)
        ],
        breach_events=[],
    )

    metrics = _metrics(fixture, tmp_path)

    assert metrics.n_trades == 6
    assert metrics.profit_factor == pytest.approx(10.0 / 7.0, rel=1e-12)
    assert metrics.win_rate == pytest.approx(0.5, rel=1e-12)
    assert metrics.expectancy == pytest.approx(0.5, rel=1e-12)
    assert metrics.max_consec_loss == 2
    assert metrics.turnover == pytest.approx(6.0 / 2.0, rel=1e-12)
    assert metrics.sharpe == 0.0


def test_drawdown_uses_the_running_peak_across_chunk_boundaries(tmp_path: Path) -> None:
    """The path 100, 120, 60, 130, 117 has maximum drawdown 0.5.

    The largest decline is from the peak of 120 to 60, a fraction of 1 - 60/120 = 0.5.
    The later decline from 130 to 117 is only 0.1. Chunks of two rows split the path
    between 60 and 130, so the running peak must be carried across that boundary.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="hand_drawdown_chunked",
        spec=spec(n_sessions=1),
        equity=[120.0, 60.0, 130.0, 117.0],
        breach_events=[],
    )

    metrics = _metrics(fixture, tmp_path, chunk_rows=2)

    assert metrics.max_drawdown == pytest.approx(0.5, rel=1e-12)


def test_annualised_ratio_convention_for_no_bar_intervals(tmp_path: Path) -> None:
    """With no bar intervals the annualised return, Sharpe, and Calmar are all zero.

    A single equity value equal to the opening balance has zero bar intervals.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(name="hand_single_bar", spec=spec(), equity=[100.0], breach_events=[])

    metrics = _metrics(fixture, tmp_path)

    assert metrics.sharpe == 0.0
    assert metrics.calmar == 0.0
    assert metrics.total_pnl == 0.0
    assert metrics.max_drawdown == 0.0


def _metrics(fixture: Fixture, root: Path, *, chunk_rows: int = 1_000_000) -> EpisodeMetrics:
    """Write a fixture and return its metrics, failing if the episode is invalid.

    Args:
        fixture: Fixture to evaluate.
        root: Parent directory for the ledger.
        chunk_rows: Maximum rows per chunk.

    Returns:
        The episode metrics.
    """
    record = evaluate_episode_ledger(write(fixture, root, chunk_rows=chunk_rows))
    assert record.metrics is not None, record.reasons
    return record.metrics
