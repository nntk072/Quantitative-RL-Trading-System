"""Outcome classification: invalid, negative, breached, no-trade, and incomplete episodes.

Every outcome is preserved as a record. The flags are set independently, and the
primary status follows the precedence invalid, breached, incomplete, no_trade,
complete.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from evaluation.ledger import (
    EpisodeLedgerError,
    EpisodeLedgerSpec,
    EvaluationRecord,
    evaluate_episode_ledger,
)
from tests.unit.evaluation.ledger_engine_support import (
    Fixture,
    lifecycle,
    snapshot,
    spec,
    write,
)


def _evaluate(fixture: Fixture, root: Path) -> EvaluationRecord:
    """Write and evaluate one fixture.

    Args:
        fixture: Fixture to evaluate.
        root: Parent directory for the ledger.

    Returns:
        The evaluation record.
    """
    return evaluate_episode_ledger(write(fixture, root))


def test_complete_episode_sets_no_outcome_flags(tmp_path: Path) -> None:
    """A profitable, completed, breach-free episode is complete with every flag clear.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="complete",
        spec=spec(n_sessions=1),
        equity=[101.0, 103.0],
        trades=[lifecycle("p1", "close", pnl=3.0, net_pnl=3.0, complete=True)],
        account_state=[snapshot(0, 101.0, 100.0), snapshot(0, 103.0, 100.0)],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "complete"
    assert record.reasons == ()
    assert not record.is_invalid
    assert not record.is_breached
    assert not record.is_incomplete
    assert not record.is_no_trade
    assert record.is_negative is False
    assert record.trade_statistics_defined is True


def test_negative_episode_is_preserved_with_its_sign_flag(tmp_path: Path) -> None:
    """A losing completed episode keeps status complete and sets the negative flag.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="negative",
        spec=spec(n_sessions=1),
        equity=[95.0, 90.0],
        trades=[lifecycle("p1", "close", pnl=-10.0, net_pnl=-10.0, complete=True)],
        account_state=[snapshot(0, 95.0, 100.0), snapshot(0, 90.0, 100.0)],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "complete"
    assert record.is_negative is True
    assert record.metrics is not None
    assert record.metrics.total_pnl == pytest.approx(-10.0)


def test_no_trade_episode_is_kept_with_conventional_trade_statistics(tmp_path: Path) -> None:
    """A flat episode with no fill is no_trade, with trade statistics marked undefined.

    The existing convention reports zero profit factor, win rate, and expectancy
    here. The engine keeps those values and sets trade_statistics_defined to False.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="no_trade",
        spec=spec(n_sessions=1),
        equity=[100.0, 100.0],
        account_state=[snapshot(0, 100.0, 100.0), snapshot(0, 100.0, 100.0)],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "no_trade"
    assert record.is_no_trade is True
    assert record.trade_statistics_defined is False
    assert record.is_negative is False
    assert record.metrics is not None
    assert record.metrics.n_trades == 0
    assert record.metrics.win_rate == 0.0
    assert record.metrics.expectancy == 0.0


def test_breached_no_trade_episode_sets_both_flags_and_reports_breached(tmp_path: Path) -> None:
    """A breached episode with no fill sets both flags, and its status is breached.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="breached_no_trade",
        spec=spec(n_sessions=1, n_breach_sessions=1, breach_count=1),
        equity=[100.0, 100.0],
        account_state=[snapshot(0, 100.0, 100.0), snapshot(0, 100.0, 100.0)],
        breach_events=[{"session_id": 0}],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "breached"
    assert record.is_breached is True
    assert record.is_no_trade is True
    assert record.reasons == ("breach_recorded",)


def test_breach_count_alone_marks_an_episode_breached(tmp_path: Path) -> None:
    """A caller-supplied breach count without events still marks the episode breached.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="breach_count_only",
        spec=spec(n_sessions=1, breach_count=1),
        equity=[100.0, 100.0],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.is_breached is True
    assert record.status == "breached"


@pytest.mark.parametrize("completed", [False, None])
def test_unknown_or_unfinished_split_is_incomplete(tmp_path: Path, completed: bool | None) -> None:
    """A split that did not finish, or whose completion is unknown, is incomplete.

    Args:
        tmp_path: Pytest temporary directory.
        completed: Declared completion value.
    """
    fixture = Fixture(
        name=f"incomplete_{completed}",
        spec=spec(n_sessions=1, completed=completed),
        equity=[100.0, 101.0],
        trades=[lifecycle("p1", "close", pnl=1.0, net_pnl=1.0, complete=True)],
        account_state=[snapshot(0, 101.0, 100.0)],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "incomplete"
    assert record.is_incomplete is True
    assert record.reasons == ("completed_data_split_not_true",)


def test_open_position_without_a_final_close_is_incomplete(tmp_path: Path) -> None:
    """A position opened but never closed is counted and makes the episode incomplete.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="open_position",
        spec=spec(n_sessions=1),
        equity=[100.0, 101.0],
        trades=[lifecycle("p1", "open")],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "incomplete"
    assert record.reasons == ("positions_open_without_final_close",)
    assert record.metrics is not None
    assert record.metrics.incomplete_positions == 1
    assert record.metrics.n_trades == 0


def test_breach_takes_precedence_over_incomplete_while_both_flags_stay_set(
    tmp_path: Path,
) -> None:
    """Breached and incomplete are both recorded; the status shows the breach.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="breached_incomplete",
        spec=spec(n_sessions=1, n_breach_sessions=1, breach_count=1, completed=False),
        equity=[100.0, 90.0],
        trades=[lifecycle("p1", "close", pnl=-10.0, net_pnl=-10.0, complete=True)],
        account_state=[snapshot(0, 90.0, 100.0)],
        breach_events=[{"session_id": 0}],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "breached"
    assert record.is_breached is True
    assert record.is_incomplete is True
    assert record.is_negative is True
    assert set(record.reasons) == {"breach_recorded", "completed_data_split_not_true"}


def test_invalid_equity_is_preserved_with_reason_and_no_metrics(tmp_path: Path) -> None:
    """Zero equity gives an invalid record that keeps the fill-based flags.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="invalid_zero",
        spec=spec(n_sessions=1),
        equity=[100.0, 0.0],
        trades=[lifecycle("p1", "close", pnl=-100.0, net_pnl=-100.0, complete=True)],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "invalid"
    assert record.is_invalid is True
    assert record.reasons == ("equity_nonpositive",)
    assert record.metrics is None
    assert record.is_negative is None
    assert record.is_no_trade is False
    assert record.trade_statistics_defined is False


def test_missing_equity_is_invalid_rather_than_zero_filled(tmp_path: Path) -> None:
    """A missing equity observation is reported as invalid, not treated as zero.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="invalid_missing",
        spec=spec(n_sessions=1),
        equity=[100.0, None, 101.0],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "invalid"
    assert record.reasons == ("equity_missing_or_nonfinite",)


def test_invalid_account_row_only_affects_account_metrics(tmp_path: Path) -> None:
    """A missing account snapshot leaves the episode complete and clears only the account path.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixture = Fixture(
        name="account_row_missing",
        spec=spec(n_sessions=1),
        equity=[101.0, 103.0],
        trades=[lifecycle("p1", "close", pnl=3.0, net_pnl=3.0, complete=True)],
        account_state=[snapshot(0, 101.0, 100.0), snapshot(0, None, 100.0)],
        breach_events=[],
    )

    record = _evaluate(fixture, tmp_path)

    assert record.status == "complete"
    assert record.metrics is not None
    assert record.metrics.daily_return_availability == "account_state_trace_missing_or_invalid"
    assert record.metrics.daily_return_count is None
    assert record.metrics.sharpe is not None and math.isfinite(record.metrics.sharpe)


def test_every_outcome_is_retained_in_a_mixed_batch(tmp_path: Path) -> None:
    """Each episode in a mixed batch yields one record, and none is dropped.

    Args:
        tmp_path: Pytest temporary directory.
    """
    fixtures = [
        Fixture(
            name="a_complete",
            spec=spec(n_sessions=1),
            equity=[101.0, 102.0],
            trades=[lifecycle("p1", "close", pnl=2.0, net_pnl=2.0, complete=True)],
            breach_events=[],
        ),
        Fixture(name="b_flat", spec=spec(n_sessions=1), equity=[100.0, 100.0], breach_events=[]),
        Fixture(name="c_invalid", spec=spec(n_sessions=1), equity=[100.0, -1.0], breach_events=[]),
        Fixture(
            name="d_incomplete",
            spec=spec(n_sessions=1, completed=False),
            equity=[100.0, 99.0],
            breach_events=[],
        ),
    ]

    records = {f.name: _evaluate(f, tmp_path) for f in fixtures}

    assert {r.status for r in records.values()} == {
        "complete",
        "no_trade",
        "invalid",
        "incomplete",
    }
    assert len({r.ledger_identity for r in records.values()}) == len(fixtures)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"initial_balance": 0.0}, "initial_balance"),
        ({"initial_balance": float("nan")}, "initial_balance"),
        ({"initial_balance": True}, "initial_balance"),
        ({"periods_per_year": 0}, "periods_per_year"),
        ({"periods_per_year": True}, "periods_per_year"),
        ({"n_sessions": -1}, "n_sessions"),
        ({"breach_count": -1}, "breach_count"),
        ({"n_breach_sessions": -1}, "n_breach_sessions"),
        ({"completed_data_split": "yes"}, "completed_data_split"),
        ({"account_state_trace_complete": 1}, "account_state_trace_complete"),
    ],
)
def test_run_level_values_outside_their_domain_fail_closed(
    kwargs: dict[str, object], message: str
) -> None:
    """Invalid run-level configuration raises rather than producing a record.

    Args:
        kwargs: One invalid field.
        message: Field name expected in the error.
    """
    base: dict[str, object] = {
        "initial_balance": 100.0,
        "periods_per_year": 4,
        "n_sessions": 1,
        "n_breach_sessions": 0,
        "breach_count": 0,
        "completed_data_split": True,
        "account_state_trace_complete": True,
    }
    base.update(kwargs)
    with pytest.raises(EpisodeLedgerError, match=message):
        EpisodeLedgerSpec(**base)  # type: ignore[arg-type]
