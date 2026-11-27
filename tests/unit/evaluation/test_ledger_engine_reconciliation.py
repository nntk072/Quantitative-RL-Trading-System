"""Reconciliation of an episode ledger with the account-state trace of its run.

Every disagreement is reported as a named failure, and a comparison that cannot run
is reported as incomplete rather than as a pass. A mismatch takes precedence over
incomplete evidence.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evaluation.ledger import EpisodeLedgerError, reconcile_ledger_with_account_trace
from tests.unit.evaluation.ledger_engine_support import Fixture, lifecycle, snapshot, spec, write


def _fixture(*, breach: list[dict[str, int]] | None = None, trace_complete: bool = True) -> Fixture:
    """Return a valid episode with a complete account trace and optional breaches.

    Args:
        breach: Breach events, or ``None`` when breaches are not recorded.
        trace_complete: Declared completeness of the account trace.

    Returns:
        The fixture.
    """
    return Fixture(
        name="reconciled",
        spec=spec(n_sessions=2, trace_complete=trace_complete),
        equity=[101.0, 99.0, 104.0, 102.0],
        trades=[
            lifecycle("p1", "open"),
            lifecycle("p1", "close", pnl=2.0, net_pnl=2.0, complete=True),
        ],
        account_state=[
            snapshot(0, 101.0, 100.0),
            snapshot(0, 99.0, 100.0),
            snapshot(1, 104.0, 99.0),
            snapshot(1, 102.0, 99.0),
        ],
        breach_events=breach,
    )


def _ledger(fixture: Fixture, root: Path) -> Path:
    """Write the fixture as a ledger and return its directory.

    Args:
        fixture: Episode to write.
        root: Parent directory.

    Returns:
        The committed ledger directory.
    """
    return write(fixture, root)


def _trace(fixture: Fixture) -> pd.DataFrame:
    """Return the fixture's account snapshots as a trace frame.

    Args:
        fixture: Source fixture.

    Returns:
        The trace frame.
    """
    return pd.DataFrame(list(fixture.account_state))


def test_matching_trace_reconciles_every_comparison(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), _trace(fixture))

    assert result.status == "reconciled"
    assert result.failures == ()
    assert result.incomplete_reasons == ()
    assert all(result.checks.values())
    assert set(result.checks) == {
        "account_state_row_count",
        "account_state_session_ids",
        "account_state_equity",
        "account_state_session_start_equity",
        "account_state_cumulative_payouts",
        "final_equity_matches_account_trace",
    }


def test_altered_equity_row_is_a_named_mismatch(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)
    trace = _trace(fixture)
    trace.loc[2, "equity"] = 104.5

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), trace)

    assert result.status == "mismatch"
    assert result.failures == ("account_state_equity",)
    assert result.checks["account_state_session_ids"] is True


def test_changed_session_identifier_is_a_mismatch(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)
    trace = _trace(fixture)
    trace.loc[1, "session_id"] = 5

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), trace)

    assert result.status == "mismatch"
    assert result.failures == ("account_state_session_ids",)


def test_extra_trace_row_fails_row_count_and_final_equity(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)
    trace = pd.concat(
        [_trace(fixture), pd.DataFrame([snapshot(1, 110.0, 99.0)])], ignore_index=True
    )

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), trace)

    assert result.status == "mismatch"
    assert result.failures == ("account_state_row_count", "final_equity_matches_account_trace")


def test_missing_ledger_final_equity_is_a_mismatch_not_a_pass(tmp_path: Path) -> None:
    fixture = Fixture(
        name="missing_final",
        spec=spec(n_sessions=1),
        equity=[101.0, None],
        account_state=[snapshot(0, 101.0, 100.0), snapshot(0, None, 100.0)],
        breach_events=None,
    )

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), _trace(fixture))

    assert result.status == "mismatch"
    assert result.checks["final_equity_matches_account_trace"] is False
    assert result.checks["account_state_equity"] is True


def test_absent_trace_is_incomplete_not_reconciled(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), None)

    assert result.status == "incomplete"
    assert result.checks == {}
    assert result.incomplete_reasons == ("account_state_trace_absent",)


def test_ledger_that_declares_its_trace_incomplete_is_incomplete(tmp_path: Path) -> None:
    fixture = _fixture(breach=None, trace_complete=False)

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), _trace(fixture))

    assert result.status == "incomplete"
    assert result.incomplete_reasons == ("ledger_account_state_trace_incomplete",)


def test_trace_missing_a_required_column_is_incomplete(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)
    trace = _trace(fixture).drop(columns=["cumulative_payouts"])

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), trace)

    assert result.status == "incomplete"
    assert result.incomplete_reasons == ("trace_column_missing:cumulative_payouts",)


def test_breach_sessions_are_compared_in_event_order(tmp_path: Path) -> None:
    fixture = _fixture(breach=[{"session_id": 1}])
    ledger = _ledger(fixture, tmp_path)

    agree = reconcile_ledger_with_account_trace(
        ledger, _trace(fixture), breach_events=pd.DataFrame([{"session_id": 1}])
    )
    disagree = reconcile_ledger_with_account_trace(
        ledger, _trace(fixture), breach_events=pd.DataFrame([{"session_id": 0}])
    )

    assert agree.status == "reconciled"
    assert agree.checks["breach_event_sessions"] is True
    assert disagree.status == "mismatch"
    assert disagree.failures == ("breach_event_sessions",)


def test_recorded_breaches_without_supplied_events_are_incomplete(tmp_path: Path) -> None:
    fixture = _fixture(breach=[{"session_id": 1}])

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), _trace(fixture))

    assert result.status == "incomplete"
    assert result.incomplete_reasons == ("breach_events_not_supplied",)


def test_run_breaches_missing_from_an_unrecorded_ledger_are_a_mismatch(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)

    result = reconcile_ledger_with_account_trace(
        _ledger(fixture, tmp_path),
        _trace(fixture),
        breach_events=pd.DataFrame([{"session_id": 1}]),
    )

    assert result.status == "mismatch"
    assert result.failures == ("breach_events_recorded_in_ledger",)


def test_mismatch_outranks_incomplete_evidence(tmp_path: Path) -> None:
    fixture = _fixture(breach=[{"session_id": 1}])
    trace = _trace(fixture)
    trace.loc[0, "equity"] = 0.0

    result = reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), trace)

    assert result.status == "mismatch"
    assert result.incomplete_reasons == ("breach_events_not_supplied",)


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), True])
def test_tolerance_must_be_positive_and_finite(tmp_path: Path, tolerance: float) -> None:
    fixture = _fixture(breach=None)

    with pytest.raises(ValueError, match="tolerance"):
        reconcile_ledger_with_account_trace(
            _ledger(fixture, tmp_path), _trace(fixture), tolerance=tolerance
        )


def test_fractional_trace_session_identifier_is_refused(tmp_path: Path) -> None:
    fixture = _fixture(breach=None)
    trace = _trace(fixture).astype({"session_id": float})
    trace.loc[0, "session_id"] = 0.5

    with pytest.raises(EpisodeLedgerError, match="integer-valued"):
        reconcile_ledger_with_account_trace(_ledger(fixture, tmp_path), trace)
