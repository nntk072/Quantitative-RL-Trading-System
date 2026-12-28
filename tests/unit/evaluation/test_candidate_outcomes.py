from dataclasses import replace
from typing import Any, Literal, NotRequired, TypedDict, cast

import pytest

from evaluation import (
    CandidateBinaryLabel,
    CandidateConditionalOutcome,
    candidate_supervised_label,
    partition_candidate_labels,
)
from evaluation.candidate_outcomes import candidate_interval_uniqueness_weights
from evaluation.candidate_proposals import CandidateProposal


class _OutcomeValues(TypedDict):
    proposal_id: str
    status: Literal[
        "filled_resolved",
        "unfilled_expired",
        "censored_order_horizon",
        "censored_exit_horizon",
        "unresolved_data",
    ]
    evaluated_until: str
    order_expires_at: str
    stop_choice: str
    target_choice: str
    fill_time: NotRequired[str | None]
    fill_price: NotRequired[float | None]
    exit_time: NotRequired[str | None]
    exit_price: NotRequired[float | None]
    exit_reason: NotRequired[str | None]
    net_r: NotRequired[float | None]
    unresolved_reason: NotRequired[str | None]


def _outcome(**overrides: Any) -> CandidateConditionalOutcome:
    values: _OutcomeValues = {
        "proposal_id": "cp1-example",
        "status": "filled_resolved",
        "evaluated_until": "2025-01-02T10:03:00Z",
        "order_expires_at": "2025-01-02T10:02:00Z",
        "stop_choice": "swing_low",
        "target_choice": "tp1",
        "fill_time": "2025-01-02T10:01:00Z",
        "fill_price": 100.5,
        "exit_time": "2025-01-02T10:02:00Z",
        "exit_price": 101.0,
        "exit_reason": "tp",
        "net_r": 1.0 / 3.0,
    }
    cast(Any, values).update(overrides)
    return CandidateConditionalOutcome(**values)


def _proposal(**overrides: Any) -> CandidateProposal:
    values: dict[str, object] = {
        "candidate_id": 3,
        "idea_family": "ifvg_retest",
        "source_timeframe": "M5",
        "direction": 1,
        "source_event_id": "event-abc",
        "signal_confirmed_at": "2025-01-02T10:00:00Z",
        "quote_observed_at": "2025-01-02T10:00:59Z",
        "valid_from": "2025-01-02T10:01:00Z",
        "expires_at": "2025-01-02T11:01:00Z",
        "entry_type": "limit",
        "proposed_entry_price": 100.5,
        "permissible_stop_choices": (("swing_low", 99.0),),
        "permissible_target_choices": (("tp1", 102.0),),
        "price_increment": 0.25,
        "max_wait_seconds": 3600.0,
    }
    values.update(overrides)
    return CandidateProposal(**values)  # type: ignore[arg-type]


def test_outcome_identity_is_stable_and_bracket_specific() -> None:
    first = _outcome()
    same = _outcome()
    other_bracket = _outcome(target_choice="tp2")

    assert first.outcome_id == same.outcome_id
    assert first.outcome_id != other_bracket.outcome_id
    assert first.to_record()["schema_version"] == "candidate-conditional-outcome-v2"


def test_unresolved_fill_preserves_fill_without_return_label() -> None:
    outcome = _outcome(
        status="unresolved_data",
        evaluated_until="2025-01-02T10:01:00Z",
        exit_time=None,
        exit_price=None,
        exit_reason=None,
        net_r=None,
        unresolved_reason="target fell behind realized entry after a market gap",
    )

    assert outcome.fill_price == 100.5
    assert outcome.net_r is None
    assert outcome.unresolved_reason


def test_unfilled_order_requires_full_expiry() -> None:
    with pytest.raises(ValueError, match="before expiry"):
        _outcome(
            status="unfilled_expired",
            evaluated_until="2025-01-02T10:01:30Z",
            fill_time=None,
            fill_price=None,
            exit_time=None,
            exit_price=None,
            exit_reason=None,
            net_r=None,
        )

    outcome = _outcome(
        status="unfilled_expired",
        evaluated_until="2025-01-02T10:02:00Z",
        fill_time=None,
        fill_price=None,
        exit_time=None,
        exit_price=None,
        exit_reason=None,
        net_r=None,
    )
    assert outcome.net_r is None
    with pytest.raises(ValueError, match="cannot carry execution"):
        replace(outcome, net_r=0.1)


def test_order_censor_requires_cutoff_before_expiry() -> None:
    with pytest.raises(ValueError, match="must end before expiry"):
        _outcome(
            status="censored_order_horizon",
            evaluated_until="2025-01-02T10:02:00Z",
            fill_time=None,
            fill_price=None,
            exit_time=None,
            exit_price=None,
            exit_reason=None,
            net_r=None,
        )


def test_censored_exit_never_has_realized_return() -> None:
    with pytest.raises(ValueError, match="no realized exit label"):
        _outcome(
            status="censored_exit_horizon",
            evaluated_until="2025-01-02T10:02:00Z",
            exit_time=None,
            exit_price=None,
            exit_reason=None,
            net_r=0.0,
        )

    outcome = _outcome(
        status="censored_exit_horizon",
        evaluated_until="2025-01-02T10:02:00Z",
        exit_time=None,
        exit_price=None,
        exit_reason=None,
        net_r=None,
    )
    assert outcome.fill_time == "2025-01-02T10:01:00Z"
    assert outcome.fill_price == 100.5


def test_unresolved_fill_requires_both_timestamp_and_price() -> None:
    with pytest.raises(ValueError, match="both time and price"):
        _outcome(
            status="unresolved_data",
            evaluated_until="2025-01-02T10:01:00Z",
            fill_price=None,
            exit_time=None,
            exit_price=None,
            exit_reason=None,
            net_r=None,
            unresolved_reason="quote gap after a known fill",
        )


def test_resolved_outcome_requires_chronological_complete_execution() -> None:
    outcome = _outcome()
    assert outcome.estimand == "conditional_fixed_entry"
    assert outcome.to_record()["schema_version"] == "candidate-conditional-outcome-v2"

    with pytest.raises(ValueError, match="requires fill, exit, and net R"):
        replace(outcome, net_r=None)
    with pytest.raises(ValueError, match="resolved fill chronology"):
        replace(
            outcome,
            fill_time="2025-01-02T10:03:00Z",
            exit_time="2025-01-02T10:04:00Z",
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"exit_reason": None},
        {"unresolved_reason": "missing source quote"},
    ],
)
def test_resolved_outcome_requires_one_supported_exit_reason(
    overrides: dict[str, str | None],
) -> None:
    with pytest.raises(ValueError, match="requires only an exit reason"):
        _outcome(**overrides)


def test_candidate_supervised_label_uses_resolved_net_return_and_full_interval() -> None:
    proposal = _proposal(proposal_id="cp1-example")
    positive = candidate_supervised_label(proposal, _outcome(net_r=0.25))
    zero = candidate_supervised_label(proposal, _outcome(net_r=0.0))
    unresolved = candidate_supervised_label(
        proposal,
        _outcome(
            status="unresolved_data",
            exit_time=None,
            exit_price=None,
            exit_reason=None,
            net_r=None,
            unresolved_reason="missing exit quote",
        ),
    )

    assert positive is not None
    assert (positive.decision_at, positive.outcome_end_at, positive.target) == (
        proposal.valid_from,
        "2025-01-02T10:02:00Z",
        1,
    )
    assert zero is not None and zero.target == 0
    assert unresolved is None


def test_candidate_label_split_purges_cross_boundary_and_censors_late_validation() -> None:
    proposal = _proposal(proposal_id="cp1-example")
    in_fit = candidate_supervised_label(proposal, _outcome())
    crossing = candidate_supervised_label(
        _proposal(
            proposal_id="cp2-crossing",
            source_event_id="event-crossing",
            signal_confirmed_at="2025-01-02T10:00:00Z",
            quote_observed_at="2025-01-02T10:00:59Z",
            valid_from="2025-01-02T10:01:00Z",
        ),
        _outcome(
            proposal_id="cp2-crossing",
            evaluated_until="2025-01-02T10:05:00Z",
            exit_time="2025-01-02T10:05:00Z",
        ),
    )
    validation = candidate_supervised_label(
        _proposal(
            proposal_id="cp2-validation",
            source_event_id="event-validation",
            signal_confirmed_at="2025-01-02T10:10:00Z",
            quote_observed_at="2025-01-02T10:10:59Z",
            valid_from="2025-01-02T10:11:00Z",
            expires_at="2025-01-02T11:11:00Z",
        ),
        _outcome(
            proposal_id="cp2-validation",
            evaluated_until="2025-01-02T10:13:00Z",
            order_expires_at="2025-01-02T11:11:00Z",
            fill_time="2025-01-02T10:12:00Z",
            exit_time="2025-01-02T10:13:00Z",
        ),
    )
    late_validation = candidate_supervised_label(
        _proposal(
            proposal_id="cp2-late",
            source_event_id="event-late",
            signal_confirmed_at="2025-01-02T10:11:00Z",
            quote_observed_at="2025-01-02T10:11:59Z",
            valid_from="2025-01-02T10:12:00Z",
            expires_at="2025-01-02T11:12:00Z",
        ),
        _outcome(
            proposal_id="cp2-late",
            evaluated_until="2025-01-02T10:17:00Z",
            order_expires_at="2025-01-02T11:12:00Z",
            fill_time="2025-01-02T10:16:00Z",
            exit_time="2025-01-02T10:17:00Z",
        ),
    )
    assert in_fit is not None and crossing is not None
    assert validation is not None and late_validation is not None

    split = partition_candidate_labels(
        (in_fit, crossing, validation, late_validation),
        training_start="2025-01-02T00:00:00Z",
        training_end="2025-01-02T10:02:00Z",
        validation_start="2025-01-02T10:10:00Z",
        validation_end="2025-01-02T10:13:00Z",
    )

    assert tuple(row.proposal_id for row in split.training) == (in_fit.proposal_id,)
    assert tuple(row.proposal_id for row in split.validation) == (validation.proposal_id,)
    assert tuple(row.proposal_id for row in split.purged_training) == (crossing.proposal_id,)
    assert tuple(row.proposal_id for row in split.purged_validation) == (
        late_validation.proposal_id,
    )
    manifest = cast(dict[str, Any], split.interval_manifest)
    assert [assignment["sample_id"] for assignment in manifest["assignments"]] == [
        row.proposal_id for row in (in_fit, crossing, validation, late_validation)
    ]
    assert len(manifest["content_sha256"]) == 64


def test_candidate_label_split_rejects_nonchronological_windows() -> None:
    with pytest.raises(ValueError, match="training_end must precede validation_start"):
        partition_candidate_labels(
            (),
            training_start="2025-01-02T00:00:00Z",
            training_end="2025-01-02T10:00:00Z",
            validation_start="2025-01-02T09:00:00Z",
            validation_end="2025-01-02T11:00:00Z",
        )


def test_candidate_label_split_preserves_submicrosecond_boundaries() -> None:
    boundary = "2025-01-02T10:02:00.000000000Z"
    labels = (
        CandidateBinaryLabel(
            proposal_id="ends-at-boundary",
            decision_at="2025-01-02T10:00:00Z",
            outcome_end_at=boundary,
            target=1,
            net_r=0.5,
        ),
        CandidateBinaryLabel(
            proposal_id="ends-after-boundary",
            decision_at="2025-01-02T10:00:00Z",
            outcome_end_at="2025-01-02T10:02:00.000000001Z",
            target=0,
            net_r=-0.5,
        ),
        CandidateBinaryLabel(
            proposal_id="decision-after-boundary",
            decision_at="2025-01-02T10:02:00.000000001Z",
            outcome_end_at="2025-01-02T10:02:00.000000001Z",
            target=1,
            net_r=0.5,
        ),
    )

    split = partition_candidate_labels(
        labels,
        training_start="2025-01-02T00:00:00Z",
        training_end=boundary,
        validation_start="2025-01-02T10:10:00Z",
        validation_end="2025-01-02T10:13:00Z",
    )

    assert tuple(row.proposal_id for row in split.training) == ("ends-at-boundary",)
    assert tuple(row.proposal_id for row in split.purged_training) == ("ends-after-boundary",)
    assert tuple(row.proposal_id for row in split.outside_window) == ("decision-after-boundary",)


def test_candidate_label_split_preserves_submicrosecond_role_start() -> None:
    label = CandidateBinaryLabel(
        proposal_id="before-fit-start",
        decision_at="2025-01-02T00:00:00Z",
        outcome_end_at="2025-01-02T00:00:00Z",
        target=0,
        net_r=0.0,
    )

    split = partition_candidate_labels(
        (label,),
        training_start="2025-01-02T00:00:00.000000001Z",
        training_end="2025-01-02T01:00:00Z",
        validation_start="2025-01-02T02:00:00Z",
        validation_end="2025-01-02T03:00:00Z",
    )

    assert split.outside_window == (label,)


def test_candidate_label_rejects_outcome_ending_before_decision_by_one_nanosecond() -> None:
    with pytest.raises(ValueError, match="outcome_end_at must not precede decision_at"):
        CandidateBinaryLabel(
            proposal_id="crossing-nanosecond",
            decision_at="2025-01-02T10:00:00.000000001Z",
            outcome_end_at="2025-01-02T10:00:00Z",
            target=0,
            net_r=0.0,
        )


def test_candidate_interval_uniqueness_preserves_nanosecond_overlap() -> None:
    labels = (
        CandidateBinaryLabel(
            proposal_id="two-nanoseconds",
            decision_at="2025-01-02T10:00:00.000000000Z",
            outcome_end_at="2025-01-02T10:00:00.000000002Z",
            target=0,
            net_r=0.0,
        ),
        CandidateBinaryLabel(
            proposal_id="one-nanosecond-overlap",
            decision_at="2025-01-02T10:00:00.000000001Z",
            outcome_end_at="2025-01-02T10:00:00.000000002Z",
            target=0,
            net_r=0.0,
        ),
    )

    weights = candidate_interval_uniqueness_weights(labels, strata=("all", "all"))

    assert weights == pytest.approx((0.75, 0.5))


def test_candidate_interval_uniqueness_weights_measure_overlap_duration() -> None:
    from evaluation.candidate_outcomes import candidate_interval_uniqueness_weights

    labels = (
        CandidateBinaryLabel(
            proposal_id="first",
            decision_at="2025-01-02T10:00:00Z",
            outcome_end_at="2025-01-02T10:10:00Z",
            target=1,
            net_r=0.5,
        ),
        CandidateBinaryLabel(
            proposal_id="second",
            decision_at="2025-01-02T10:05:00Z",
            outcome_end_at="2025-01-02T10:15:00Z",
            target=0,
            net_r=-0.5,
        ),
    )

    weights = candidate_interval_uniqueness_weights(labels, strata=("ifvg/M1/Jan",) * 2)

    assert weights == pytest.approx((0.75, 0.75))


def test_candidate_interval_uniqueness_weights_do_not_cross_strata() -> None:
    from evaluation.candidate_outcomes import candidate_interval_uniqueness_weights

    labels = (
        CandidateBinaryLabel(
            proposal_id="first",
            decision_at="2025-01-02T10:00:00Z",
            outcome_end_at="2025-01-02T10:10:00Z",
            target=1,
            net_r=0.5,
        ),
        CandidateBinaryLabel(
            proposal_id="second",
            decision_at="2025-01-02T10:05:00Z",
            outcome_end_at="2025-01-02T10:15:00Z",
            target=0,
            net_r=-0.5,
        ),
    )

    weights = candidate_interval_uniqueness_weights(labels, strata=("family-A", "family-B"))

    assert weights == (1.0, 1.0)


def test_candidate_interval_uniqueness_weights_validate_strata_and_empty_intervals() -> None:
    from evaluation.candidate_outcomes import candidate_interval_uniqueness_weights

    zero_duration = CandidateBinaryLabel(
        proposal_id="instant",
        decision_at="2025-01-02T10:00:00Z",
        outcome_end_at="2025-01-02T10:00:00Z",
        target=0,
        net_r=0.0,
    )
    assert candidate_interval_uniqueness_weights((zero_duration,), strata=("ifvg",)) == (1.0,)
    with pytest.raises(ValueError, match="one non-empty stratum per label"):
        candidate_interval_uniqueness_weights((zero_duration,), strata=())


def test_candidate_binary_label_rejects_target_that_disagrees_with_net_return() -> None:
    with pytest.raises(ValueError, match="must match the resolved net return sign"):
        CandidateBinaryLabel(
            proposal_id="cp1-example",
            decision_at="2025-01-02T10:01:00Z",
            outcome_end_at="2025-01-02T10:02:00Z",
            target=1,
            net_r=0.0,
        )


def test_candidate_supervised_label_rejects_outcome_for_another_proposal() -> None:
    with pytest.raises(ValueError, match="identities do not match"):
        candidate_supervised_label(
            _proposal(proposal_id="cp1-example"),
            _outcome(proposal_id="cp2-other"),
        )


def test_rq1_common_replay_dedup_lift_and_unresolved_bounds() -> None:
    from evaluation.candidate_outcomes import (
        CandidateEpisodeSelectionRecord,
        summarize_common_replay_by_stratum,
        summarize_common_replay_selection,
    )

    records = (
        CandidateEpisodeSelectionRecord(
            symbol="US100.cash",
            setup_family="ifvg_retest",
            direction=1,
            source_timeframe="M5",
            source_event_id="evt-1",
            decision_timestamp="2026-01-05T14:30:00Z",
            disposition="selected",
            outcome_status="filled_resolved",
            net_r=1.5,
        ),
        # Duplicate reactivation of evt-1 should collapse to first eligible decision
        CandidateEpisodeSelectionRecord(
            symbol="US100.cash",
            setup_family="ifvg_retest",
            direction=1,
            source_timeframe="M5",
            source_event_id="evt-1",
            decision_timestamp="2026-01-05T14:31:00Z",
            disposition="skipped_voluntary",
            outcome_status="filled_resolved",
            net_r=-1.0,
        ),
        CandidateEpisodeSelectionRecord(
            symbol="US100.cash",
            setup_family="ifvg_retest",
            direction=-1,
            source_timeframe="M5",
            source_event_id="evt-2",
            decision_timestamp="2026-01-05T15:00:00Z",
            disposition="skipped_voluntary",
            outcome_status="filled_resolved",
            net_r=-0.5,
        ),
        CandidateEpisodeSelectionRecord(
            symbol="US100.cash",
            setup_family="order_block",
            direction=1,
            source_timeframe="M15",
            source_event_id="evt-3",
            decision_timestamp="2026-01-05T15:10:00Z",
            disposition="selected",
            outcome_status="unresolved_data",
            net_r=None,
        ),
        CandidateEpisodeSelectionRecord(
            symbol="US100.cash",
            setup_family="order_block",
            direction=1,
            source_timeframe="M15",
            source_event_id="evt-4",
            decision_timestamp="2026-01-05T15:20:00Z",
            disposition="unavailable",
            outcome_status="unfilled_expired",
            net_r=None,
        ),
    )

    summary = summarize_common_replay_selection(records)
    assert summary["n_input_records"] == 5
    assert summary["n_dedup_episodes"] == 4
    assert summary["n_collapsed_reactivations"] == 1
    assert summary["n_eligible"] == 3
    assert summary["n_unavailable"] == 1
    assert summary["selected"]["n_resolved"] == 1
    assert summary["selected"]["n_unresolved_data"] == 1
    assert summary["skipped_voluntary"]["n_resolved"] == 1
    assert summary["d_sel"] == pytest.approx(2.0)
    bounds = summary["d_sel_sensitivity_bounds"]
    assert bounds["worst_case"] == pytest.approx(0.75)
    assert bounds["best_case"] == pytest.approx(1.75)
    assert bounds["worst_case"] < bounds["best_case"]

    strata = summarize_common_replay_by_stratum(records)
    assert [(row["setup_family"], row["source_timeframe"]) for row in strata] == [
        ("ifvg_retest", "M5"),
        ("order_block", "M15"),
    ]
    assert strata[1]["d_sel"] is None


def _pool_row(family: str, timeframe: str, decision_at: str, net_r: float) -> dict[str, Any]:
    return {
        "setup_family": family,
        "source_timeframe": timeframe,
        "direction": 1,
        "source_event_id": f"{family}:{timeframe}:{decision_at}",
        "decision_at": decision_at,
        "outcome_status": "filled_resolved",
        "net_r": net_r,
        "outcome_end_at": None,
    }


def test_policy_selection_marks_the_latest_pooled_candidate_inside_the_lag_window() -> None:
    from evaluation.candidate_outcomes import (
        policy_selection_records,
        summarize_common_replay_selection,
    )

    pool = [
        _pool_row("po3", "M5", "2026-01-02T10:00:00+00:00", 1.0),
        _pool_row("po3", "M5", "2026-01-02T10:02:00+00:00", -1.0),
        _pool_row("po3", "M5", "2026-01-02T11:00:00.080000+00:00", -1.0),
        _pool_row("fvg_retest", "M1", "2026-01-02T10:00:00+00:00", 3.0),
    ]
    chosen = [
        {
            "setup_family": "po3",
            "source_timeframe": "m5",
            "direction": 1,
            "decision_at": "2026-01-02T10:04:00+00:00",
        },
        {
            "setup_family": "po3",
            "source_timeframe": "M5",
            "direction": 1,
            "decision_at": "2026-01-02T11:00:00+00:00",
        },
        {
            "setup_family": "po3",
            "source_timeframe": "M5",
            "direction": 1,
            "decision_at": "2026-01-02T12:00:00+00:00",
        },
    ]

    records, unmatched = policy_selection_records(pool, chosen, symbol="US100.cash")

    assert unmatched == 1
    assert [r.disposition for r in records] == [
        "skipped_voluntary",
        "selected",
        "selected",
        "skipped_voluntary",
    ]
    summary = summarize_common_replay_selection(records, deduplicate=False)
    assert summary["selected"]["mean_net_r"] == pytest.approx(-1.0)
    assert summary["skipped_voluntary"]["mean_net_r"] == pytest.approx(2.0)


def test_policy_selection_restricts_the_pool_to_the_policy_menu() -> None:
    from evaluation.candidate_outcomes import policy_selection_records

    pool = [
        _pool_row("po3", "M5", "2026-01-02T10:00:00+00:00", 1.0),
        _pool_row("po3", "M1", "2026-01-02T10:00:00+00:00", 2.0),
    ]

    records, unmatched = policy_selection_records(pool, [], symbol="US100.cash", timeframes=["M1"])

    assert unmatched == 0
    assert [r.source_timeframe for r in records] == ["M1"]
