"""Contracts for the pure operability watchdog evaluator."""

from datetime import UTC, datetime, timedelta, tzinfo

import pytest

from live.contract.value_objects import DispatchAction
from live.operability.watchdog import (
    DriftStatus,
    HealthEvidenceSupervisor,
    HealthSnapshot,
    TimedEvidence,
    WatchdogDecision,
    WatchdogPolicy,
    evaluate_watchdog,
    watchdog_blocks_dispatch,
)

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
POLICY = WatchdogPolicy(10, 20, 30)


class _EvidenceSource:
    def __init__(self, source_id: str, evidence: TimedEvidence | None) -> None:
        self.source_id = source_id
        self.evidence = evidence
        self.read_count = 0

    def latest_evidence(self) -> TimedEvidence | None:
        self.read_count += 1
        return self.evidence


def healthy_snapshot(**changes: object) -> HealthSnapshot:
    values: dict[str, object] = {
        "evaluated_at": NOW,
        "heartbeat": TimedEvidence("broker/test", True, NOW - timedelta(seconds=10)),
        "market_data": TimedEvidence("feed/test", True, NOW - timedelta(seconds=20)),
        "oms_ready": TimedEvidence("oms/test", True, NOW - timedelta(seconds=30)),
        "hard_latch_active": False,
        "drift_status": DriftStatus.HEALTHY,
    }
    values.update(changes)
    return HealthSnapshot(**values)  # type: ignore[arg-type]


def test_freshness_boundary_is_inclusive_and_decision_is_repeatable() -> None:
    snapshot = healthy_snapshot()

    first = evaluate_watchdog(snapshot, POLICY)

    assert first.entry_dispatch_allowed
    assert first.heartbeat_age_seconds == 10
    assert first.market_data_age_seconds == 20
    assert first.oms_age_seconds == 30
    assert evaluate_watchdog(snapshot, POLICY) == first


@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ("heartbeat", "heartbeat_missing"),
        ("market_data", "market_data_missing"),
        ("oms_ready", "oms_missing"),
    ],
)
def test_missing_required_observation_fails_closed(field: str, reason: str) -> None:
    decision = evaluate_watchdog(healthy_snapshot(**{field: None}), POLICY)

    assert not decision.entry_dispatch_allowed
    assert reason in decision.reasons


def test_future_timestamp_fails_closed() -> None:
    decision = evaluate_watchdog(
        healthy_snapshot(
            heartbeat=TimedEvidence("broker/test", True, NOW + timedelta(microseconds=1))
        ),
        POLICY,
    )

    assert not decision.entry_dispatch_allowed
    assert "future_evidence" in decision.reasons
    assert decision.heartbeat_age_seconds is not None
    assert decision.heartbeat_age_seconds < 0
    assert watchdog_blocks_dispatch(DispatchAction.ENTRY, decision)


def test_unhealthy_observation_and_hard_latch_block_recovery() -> None:
    unhealthy = evaluate_watchdog(
        healthy_snapshot(market_data=TimedEvidence("feed/test", False, NOW)), POLICY
    )
    latched = evaluate_watchdog(healthy_snapshot(hard_latch_active=True), POLICY)

    assert "unhealthy_evidence" in unhealthy.reasons
    assert not unhealthy.entry_dispatch_allowed
    assert "hard_latch_active" in latched.reasons
    assert not latched.entry_dispatch_allowed


@pytest.mark.parametrize("drift", [DriftStatus.WARMUP, DriftStatus.NO_SAMPLE, DriftStatus.DEGRADED])
def test_drift_warmup_no_sample_and_degraded_state_block(drift: DriftStatus) -> None:
    decision = evaluate_watchdog(healthy_snapshot(drift_status=drift), POLICY)

    assert not decision.entry_dispatch_allowed
    assert f"drift_{drift.value}" in decision.reasons


def test_unavailable_drift_and_stale_observation_fail_closed() -> None:
    missing_drift = evaluate_watchdog(healthy_snapshot(drift_status=None), POLICY)
    stale = evaluate_watchdog(
        healthy_snapshot(heartbeat=TimedEvidence("broker/test", True, NOW - timedelta(seconds=11))),
        POLICY,
    )

    assert "drift_unavailable" in missing_drift.reasons
    assert "stale_evidence" in stale.reasons
    assert not missing_drift.entry_dispatch_allowed
    assert not stale.entry_dispatch_allowed


def test_missing_health_evidence_blocks_entry_dispatch() -> None:
    decision = evaluate_watchdog(healthy_snapshot(heartbeat=None), POLICY)

    assert watchdog_blocks_dispatch(DispatchAction.ENTRY, decision)


@pytest.mark.parametrize(
    "action",
    [
        DispatchAction.EXIT,
        DispatchAction.REDUCE_ONLY,
        DispatchAction.CANCEL,
        DispatchAction.PROTECTION,
    ],
)
def test_stale_health_blocks_entries_without_blocking_safety_actions(
    action: DispatchAction,
) -> None:
    decision = evaluate_watchdog(
        healthy_snapshot(market_data=TimedEvidence("feed/test", True, NOW - timedelta(seconds=21))),
        POLICY,
    )

    assert watchdog_blocks_dispatch(DispatchAction.ENTRY, decision)
    assert not watchdog_blocks_dispatch(action, decision)


def test_watchdog_dispatch_boundary_fails_closed_for_unknown_types() -> None:
    decision = evaluate_watchdog(healthy_snapshot(), POLICY)

    assert watchdog_blocks_dispatch("entry", decision)  # type: ignore[arg-type]
    assert watchdog_blocks_dispatch(DispatchAction.ENTRY, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="entry_dispatch_allowed must be boolean"):
        WatchdogDecision(1, (), None, None, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="failure reason"):
        WatchdogDecision(True, ("stale_evidence",), None, None, None)
    with pytest.raises(ValueError, match="causally explained"):
        WatchdogDecision(True, (), -1.0, None, None)


def test_malformed_and_non_finite_evidence_fail_closed() -> None:
    malformed = evaluate_watchdog(healthy_snapshot(heartbeat=object()), POLICY)
    unidentified = evaluate_watchdog(
        healthy_snapshot(heartbeat=TimedEvidence("", True, NOW)), POLICY
    )
    non_finite_policy = None
    with pytest.raises(ValueError):
        non_finite_policy = WatchdogPolicy(float("nan"), 1, 1)

    assert not malformed.entry_dispatch_allowed
    assert "malformed_evidence" in malformed.reasons
    assert not unidentified.entry_dispatch_allowed
    assert "malformed_evidence" in unidentified.reasons
    assert non_finite_policy is None


def test_timezone_without_offset_fails_closed_for_evidence() -> None:
    class MissingOffset(tzinfo):
        def utcoffset(self, dt: datetime | None) -> None:
            return None

        def dst(self, dt: datetime | None) -> timedelta | None:
            return None

        def tzname(self, dt: datetime | None) -> str | None:
            return "missing-offset"

    malformed = datetime(2026, 12, 20, 12, tzinfo=MissingOffset())
    decision = evaluate_watchdog(
        healthy_snapshot(heartbeat=TimedEvidence("broker/test", True, malformed)), POLICY
    )

    assert not decision.entry_dispatch_allowed
    assert "malformed_evidence" in decision.reasons


def test_timezone_without_offset_fails_closed_for_evaluation_time() -> None:
    class MissingOffset(tzinfo):
        def utcoffset(self, dt: datetime | None) -> None:
            return None

        def dst(self, dt: datetime | None) -> timedelta | None:
            return None

        def tzname(self, dt: datetime | None) -> str | None:
            return "missing-offset"

    malformed = datetime(2026, 12, 20, 12, tzinfo=MissingOffset())
    decision = evaluate_watchdog(healthy_snapshot(evaluated_at=malformed), POLICY)

    assert not decision.entry_dispatch_allowed
    assert decision.reasons == ("malformed_snapshot",)


@pytest.mark.parametrize("threshold", [True, 10**10000], ids=["boolean", "oversized_integer"])
def test_policy_rejects_boolean_and_oversized_integer_thresholds(threshold: int | bool) -> None:
    with pytest.raises(ValueError):
        WatchdogPolicy(threshold, 1, 1)


def test_evidence_supervisor_preserves_source_identity_and_observation_time() -> None:
    heartbeat = TimedEvidence("broker/account-1", True, NOW - timedelta(seconds=1))
    market_data = TimedEvidence("feed/us100-primary", True, NOW - timedelta(seconds=2))
    oms_ready = TimedEvidence("oms/venue-account-1", True, NOW - timedelta(seconds=3))
    supervisor = HealthEvidenceSupervisor(
        policy=POLICY,
        heartbeat_source=_EvidenceSource(heartbeat.source_id, heartbeat),
        market_data_source=_EvidenceSource(market_data.source_id, market_data),
        oms_source=_EvidenceSource(oms_ready.source_id, oms_ready),
    )

    snapshot = supervisor.snapshot(
        evaluated_at=NOW,
        hard_latch_active=False,
        drift_status=DriftStatus.HEALTHY,
    )

    assert snapshot.heartbeat == heartbeat
    assert snapshot.market_data == market_data
    assert snapshot.oms_ready == oms_ready
    assert supervisor.evaluate(
        evaluated_at=NOW,
        hard_latch_active=False,
        drift_status=DriftStatus.HEALTHY,
    ).entry_dispatch_allowed


def test_supervisor_treats_missing_or_mismatched_evidence_as_unavailable() -> None:
    heartbeat_source = _EvidenceSource(
        "broker/account-1", TimedEvidence("broker/other-account", True, NOW)
    )
    supervisor = HealthEvidenceSupervisor(POLICY, heartbeat_source=heartbeat_source)

    decision = supervisor.evaluate(
        evaluated_at=NOW,
        hard_latch_active=False,
        drift_status=DriftStatus.HEALTHY,
    )

    assert not decision.entry_dispatch_allowed
    assert "heartbeat_missing" in decision.reasons
    assert "market_data_missing" in decision.reasons
    assert "oms_missing" in decision.reasons


@pytest.mark.parametrize(
    "action",
    [
        DispatchAction.EXIT,
        DispatchAction.REDUCE_ONLY,
        DispatchAction.CANCEL,
        DispatchAction.PROTECTION,
    ],
)
def test_supervisor_blocks_unknown_latch_and_skips_non_entry_evidence_reads(
    action: DispatchAction,
) -> None:
    source = _EvidenceSource("broker/account-1", TimedEvidence("broker/account-1", True, NOW))
    supervisor = HealthEvidenceSupervisor(POLICY, heartbeat_source=source)

    decision = supervisor.evaluate(
        evaluated_at=NOW,
        hard_latch_active=None,
        drift_status=DriftStatus.HEALTHY,
    )

    assert not decision.entry_dispatch_allowed
    assert "hard_latch_unavailable" in decision.reasons
    assert not supervisor.blocks_dispatch(
        action,
        evaluated_at=NOW,
        hard_latch_active=None,
        drift_status=None,
    )
    assert source.read_count == 1
