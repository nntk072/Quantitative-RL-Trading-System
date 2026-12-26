"""Reconciliation of an episode ledger with the account-state trace of its run.

Every disagreement is reported as a named failure, and a comparison that cannot run
is reported as incomplete rather than as a pass. A mismatch takes precedence over
incomplete evidence.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evaluation.ledger import (
    EpisodeLedgerError,
    ShadowExecutionEvent,
    ShadowExecutionProvenance,
    reconcile_ledger_with_account_trace,
    reconcile_shadow_executions,
)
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


def _shadow_event(
    submission_id: str,
    *,
    side: str = "BUY",
    event_time: str = "2026-01-01T10:00:00Z",
    fill_price: float = 100.0,
    fee: float = 1.0,
    pnl: float = 2.0,
    quantity: float = 2.0,
    fill_quantity: float = 1.0,
    position_after: float = 1.0,
    tick_size: float = 0.25,
    fill_sequence: int = 0,
) -> ShadowExecutionEvent:
    return ShadowExecutionEvent(
        intent_id="intent-1",
        submission_id=submission_id,
        side=side,  # type: ignore[arg-type]
        quantity=quantity,
        fill_quantity=fill_quantity,
        event_time=event_time,
        fill_price=fill_price,
        tick_size=tick_size,
        fee=fee,
        pnl=pnl,
        position_after=position_after,
        fill_sequence=fill_sequence,
    )


def _provenance(**overrides: object) -> ShadowExecutionProvenance:
    """Return valid lane provenance with caller-overridable identities."""
    values: dict[str, object] = {
        "comparison_id": "comparison-1",
        "account_scope_sha256": "a" * 64,
        "venue": "test-venue",
        "instrument_id": "US100",
        "contract_multiplier": "1",
        "price_currency": "USD",
        "account_currency": "USD",
        "model_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "data_manifest_sha256": "d" * 64,
        "market_stream_sha256": "e" * 64,
        "tape_sha256": "f" * 64,
        "policy_sha256": "0" * 64,
        "mode": "observed_shadow",
        "source_run_id": "observed-run",
        "source_event_id": "observed-event",
        "source_fill_id": "observed-fill",
        "source_cursor_id": "observed-cursor",
    }
    values.update(overrides)
    return ShadowExecutionProvenance(**values)  # type: ignore[arg-type]


def _reconcile_shadow(
    observed: list[ShadowExecutionEvent],
    replay: list[ShadowExecutionEvent],
    *,
    observed_provenance: ShadowExecutionProvenance | None = None,
    replay_provenance: ShadowExecutionProvenance | None = None,
):
    """Reconcile with valid, side-specific provenance by default."""
    return reconcile_shadow_executions(
        observed,
        replay,
        observed_provenance=observed_provenance or _provenance(),
        replay_provenance=replay_provenance
        or _provenance(
            mode="offline_replay",
            source_run_id="replay-run",
            source_event_id="replay-event",
            source_fill_id="replay-fill",
            source_cursor_id="replay-cursor",
        ),
    )


def test_shadow_reconciliation_matches_by_identity_and_retains_unmatched() -> None:
    result = _reconcile_shadow(
        [_shadow_event("a"), _shadow_event("observed-only")],
        [_shadow_event("a"), _shadow_event("replay-only")],
    )

    assert result.matched_sample_count == 1
    assert result.status == "incomplete"
    assert result.comparisons[0].status == "matched"
    assert [event.submission_id for event in result.unmatched_observed] == ["observed-only"]
    assert [event.submission_id for event in result.unmatched_replay] == ["replay-only"]
    assert (result.observed_sample_count, result.replay_sample_count) == (2, 2)
    assert (result.unmatched_observed_count, result.unmatched_replay_count) == (1, 1)


def test_shadow_reconciliation_empty_inputs_are_incomplete() -> None:
    result = _reconcile_shadow([], [])

    assert result.status == "incomplete"
    assert result.observed_sample_count == result.replay_sample_count == 0
    assert result.matched_sample_count == 0
    assert result.comparisons == ()


def test_shadow_reconciliation_reports_execution_discrepancies() -> None:
    result = _reconcile_shadow(
        [
            _shadow_event(
                "a",
                event_time="2026-01-01T10:00:00.500Z",
                fill_price=100.5,
                fee=1.5,
                pnl=1.0,
                quantity=3.0,
                fill_quantity=2.0,
                position_after=2.0,
            )
        ],
        [_shadow_event("a")],
    )

    comparison = result.comparisons[0]
    assert comparison.status == "discrepancy"
    assert comparison.timing_delta_ms == 500.0
    assert comparison.adverse_slippage_delta_ticks == 2.0
    assert comparison.fee_delta == 0.5
    assert comparison.pnl_delta == -1.0
    assert comparison.quantity_delta == 1.0
    assert comparison.fill_quantity_delta == 1.0
    assert comparison.position_delta == 1.0
    assert result.discrepancy_count == 1
    assert result.status == "discrepancy"


def test_shadow_reconciliation_reports_sell_slippage_with_adverse_positive_sign() -> None:
    result = _reconcile_shadow(
        [_shadow_event("sell", side="SELL", fill_price=99.5)],
        [_shadow_event("sell", side="SELL", fill_price=100.0)],
    )

    assert result.comparisons[0].adverse_slippage_delta_ticks == 2.0


def test_shadow_reconciliation_is_input_order_independent() -> None:
    first = _reconcile_shadow(
        [_shadow_event("b"), _shadow_event("a")],
        [_shadow_event("a"), _shadow_event("b")],
    )
    second = _reconcile_shadow(
        [_shadow_event("a"), _shadow_event("b")],
        [_shadow_event("b"), _shadow_event("a")],
    )

    assert first == second


def test_shadow_reconciliation_pairs_partial_fills_and_retains_residual_rows() -> None:
    observed = [
        _shadow_event("a", event_time="2026-01-01T10:00:02Z", fill_quantity=1.0, fill_sequence=1),
        _shadow_event("a", event_time="2026-01-01T10:00:01Z", fill_quantity=1.0, fill_sequence=0),
    ]
    replay = [
        _shadow_event("a", event_time="2026-01-01T10:00:01Z", fill_quantity=1.0, fill_sequence=0)
    ]

    result = _reconcile_shadow(observed, replay)

    assert result.status == "incomplete"
    assert result.matched_sample_count == 1
    assert result.unmatched_observed == (
        _shadow_event("a", event_time="2026-01-01T10:00:02Z", fill_quantity=1.0, fill_sequence=1),
    )
    assert result.unmatched_observed_count == 1
    assert result.unmatched_replay_count == 0


def test_shadow_reconciliation_retains_conflicting_side_pair_as_conflict() -> None:
    result = _reconcile_shadow([_shadow_event("a")], [_shadow_event("a", side="SELL")])

    assert result.status == "discrepancy"
    assert result.discrepancy_count == 1
    assert result.comparisons[0].status == "conflict"
    assert result.comparisons[0].observed_event == _shadow_event("a")
    assert result.comparisons[0].replay_event == _shadow_event("a", side="SELL")


def test_shadow_reconciliation_retains_tick_size_conflict_without_slippage() -> None:
    observed = _shadow_event("a", fill_price=100.5)
    replay = _shadow_event("a", fill_price=100.0, tick_size=0.5)

    result = _reconcile_shadow([observed], [replay])

    comparison = result.comparisons[0]
    assert result.status == "discrepancy"
    assert comparison.status == "conflict"
    assert comparison.observed_event == observed
    assert comparison.replay_event == replay
    assert comparison.adverse_slippage_delta_ticks is None
    assert result.matched_sample_count == 0


def test_shadow_matched_sample_count_excludes_conflicts_but_counts_comparable_discrepancies() -> (
    None
):
    result = _reconcile_shadow(
        [
            _shadow_event("clean"),
            _shadow_event("different-price", fill_price=100.5),
            _shadow_event("wrong-side"),
        ],
        [
            _shadow_event("clean"),
            _shadow_event("different-price"),
            _shadow_event("wrong-side", side="SELL"),
        ],
    )

    assert [comparison.status for comparison in result.comparisons] == [
        "matched",
        "discrepancy",
        "conflict",
    ]
    assert result.matched_sample_count == 2
    assert result.discrepancy_count == 2


def test_shadow_reconciliation_retains_colliding_partial_events() -> None:
    result = _reconcile_shadow(
        [
            _shadow_event("a"),
            _shadow_event("a", event_time="2026-01-01T10:00:01Z", fill_sequence=1),
        ],
        [_shadow_event("a")],
    )

    assert result.observed_sample_count == 2
    assert result.matched_sample_count == 1
    assert result.unmatched_observed_count == 1
    assert result.status == "incomplete"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("quantity", "2", "real numeric"),
        ("fill_price", "100", "real numeric"),
        ("fee", float("nan"), "finite"),
        ("pnl", float("inf"), "finite"),
        ("position_after", float("-inf"), "finite"),
        ("quantity", 1.5, "whole number"),
        ("fill_quantity", 0.5, "whole number"),
        ("position_after", 1.5, "whole number"),
    ],
)
def test_shadow_execution_event_rejects_malformed_numeric_fields(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _shadow_event("invalid", **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("quantity", "fill_quantity", "message"),
    [
        (0.0, 0.0, "quantity must be positive"),
        (0.0, 0.1, "quantity must be positive"),
        (1.0, 1.1, "fill_quantity must be between zero and quantity"),
        (1.0, -0.1, "fill_quantity must be between zero and quantity"),
    ],
)
def test_shadow_execution_event_rejects_zero_request_and_invalid_fill(
    quantity: float, fill_quantity: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _shadow_event("invalid", quantity=quantity, fill_quantity=fill_quantity)


@pytest.mark.parametrize("fill_sequence", [-1, True, 1.5])
def test_shadow_execution_event_rejects_invalid_fill_sequence(fill_sequence: object) -> None:
    with pytest.raises(ValueError, match="fill_sequence"):
        _shadow_event("invalid", fill_sequence=fill_sequence)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("instrument_id", "US500"),
        ("contract_multiplier", "2"),
        ("comparison_id", "comparison-other"),
        ("venue", "other-venue"),
        ("price_currency", "EUR"),
        ("account_currency", "EUR"),
        ("account_scope_sha256", "1" * 64),
        ("model_sha256", "1" * 64),
        ("config_sha256", "1" * 64),
        ("data_manifest_sha256", "1" * 64),
        ("market_stream_sha256", "1" * 64),
        ("tape_sha256", "1" * 64),
        ("policy_sha256", "1" * 64),
    ],
)
def test_shadow_provenance_scope_mismatch_is_conflict_without_deltas(
    field: str, value: str
) -> None:
    observed_event = _shadow_event("a", fill_price=101.0)
    replay_event = _shadow_event("a", fill_price=100.0)
    result = _reconcile_shadow(
        [observed_event],
        [replay_event],
        replay_provenance=_provenance(
            mode="offline_replay",
            source_run_id="replay-run",
            source_event_id="replay-event",
            source_fill_id="replay-fill",
            source_cursor_id="replay-cursor",
            **{field: value},
        ),
    )

    comparison = result.comparisons[0]
    assert comparison.status == "conflict"
    assert comparison.observed_event is observed_event
    assert comparison.replay_event is replay_event
    assert comparison.quantity_delta is None
    assert comparison.adverse_slippage_delta_ticks is None
    assert result.provenance_conflict is True


def test_shadow_provenance_accepts_side_specific_run_and_event_identities() -> None:
    observed = _provenance()
    replay = _provenance(
        mode="offline_replay",
        source_run_id="different-run",
        source_event_id="different-event",
        source_fill_id="different-fill",
        source_cursor_id="different-cursor",
    )

    result = _reconcile_shadow(
        [_shadow_event("a")],
        [_shadow_event("a")],
        observed_provenance=observed,
        replay_provenance=replay,
    )

    assert result.provenance_conflict is False
    assert result.comparisons[0].status == "matched"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.100", "0.1"), ("2.50", "2.5"), ("3", "3")],
)
def test_shadow_provenance_normalizes_contract_multiplier(raw: str, expected: str) -> None:
    provenance = _provenance(contract_multiplier=raw)

    assert provenance.contract_multiplier == expected


@pytest.mark.parametrize("value", [True, 1.5, "NaN", "0", "-1", "bad"])
def test_shadow_provenance_rejects_invalid_contract_multiplier(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        _provenance(contract_multiplier=value)


def test_shadow_provenance_rejects_wrong_lane_mode_without_deltas() -> None:
    result = _reconcile_shadow(
        [_shadow_event("a", fill_price=101.0)],
        [_shadow_event("a")],
        observed_provenance=_provenance(mode="offline_replay"),
    )

    assert result.provenance_conflict is True
    assert result.comparisons[0].status == "conflict"
    assert result.comparisons[0].adverse_slippage_delta_ticks is None


def test_shadow_fill_sequence_pairs_independent_of_input_order() -> None:
    observed = [
        _shadow_event("a", fill_sequence=1, fill_price=101.0),
        _shadow_event("a", fill_sequence=0, fill_price=100.0),
    ]
    replay = [
        _shadow_event("a", fill_sequence=0, fill_price=100.0),
        _shadow_event("a", fill_sequence=1, fill_price=101.0),
    ]

    result = _reconcile_shadow(observed, replay)

    assert [item.observed_event.fill_sequence for item in result.comparisons] == [0, 1]
    assert [item.fill_sequence for item in result.comparisons] == [0, 1]
    assert [item.status for item in result.comparisons] == ["matched", "matched"]


def test_shadow_duplicate_fill_sequences_conflict_and_preserve_every_event() -> None:
    observed = [_shadow_event("a"), _shadow_event("a", fill_price=101.0)]
    replay = [_shadow_event("a")]

    result = _reconcile_shadow(observed, replay)

    assert result.provenance_conflict is False
    assert result.status == "discrepancy"
    assert all(item.status == "conflict" for item in result.comparisons)
    assert sum(item.observed_event is not None for item in result.comparisons) == 2
    assert sum(item.replay_event is not None for item in result.comparisons) == 0
    assert result.unmatched_replay_count == 1
    assert [item.fill_sequence for item in result.comparisons] == [0, 0]
    assert all(item.adverse_slippage_delta_ticks is None for item in result.comparisons)


def test_shadow_observation_hash_mismatch_is_reported_but_comparable() -> None:
    result = _reconcile_shadow(
        [_shadow_event("a")],
        [_shadow_event("a")],
        observed_provenance=_provenance(observation_sha256="1" * 64),
        replay_provenance=_provenance(
            mode="offline_replay",
            source_run_id="replay-run",
            source_event_id="replay-event",
            source_fill_id="replay-fill",
            source_cursor_id="replay-cursor",
            observation_sha256="2" * 64,
        ),
    )

    assert result.observation_hash_mismatch is True
    assert result.provenance_conflict is False
    assert result.comparisons[0].status == "matched"
    assert result.comparisons[0].adverse_slippage_delta_ticks == 0.0


def test_shadow_missing_provenance_fails_closed() -> None:
    event = _shadow_event("a", fill_price=101.0)
    with pytest.raises((TypeError, ValueError)):
        reconcile_shadow_executions(
            [event],
            [_shadow_event("a")],
            observed_provenance=None,  # type: ignore[arg-type]
            replay_provenance=None,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("model_sha256", "not-a-digest"), ("comparison_id", " "), ("mode", "live")],
)
def test_shadow_provenance_rejects_malformed_required_fields(field: str, value: str) -> None:
    with pytest.raises((TypeError, ValueError)):
        _provenance(**{field: value})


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
