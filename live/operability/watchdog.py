"""Pure entry-dispatch watchdog evaluation over injected runtime evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol

from live.contract.value_objects import DispatchAction


class DriftStatus(StrEnum):
    """Finite states for an already-computed drift observation."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    WARMUP = "warmup"
    NO_SAMPLE = "no_sample"


@dataclass(frozen=True, slots=True)
class TimedEvidence:
    """A health value with explicit source identity and observation time."""

    source_id: str
    value: bool
    observed_at: datetime


class HealthEvidenceSource(Protocol):
    """A named source that returns its latest observation without retiming it."""

    @property
    def source_id(self) -> str:
        """Return the stable identity configured by the owning health source.

        Returns:
            The configured source ID used to bind health evidence to watchdog policy.
        """

    def latest_evidence(self) -> TimedEvidence | None:
        """Return the latest source-timestamped observation without retiming it.

        Returns:
            The latest timed evidence, or ``None`` when the source has no observation.
        """


@dataclass(frozen=True, slots=True)
class WatchdogPolicy:
    """Explicit maximum evidence ages for each required health source."""

    heartbeat_max_age_seconds: float
    market_data_max_age_seconds: float
    oms_max_age_seconds: float

    def __post_init__(self) -> None:
        """Reject negative or non-finite freshness thresholds."""
        for value in (
            self.heartbeat_max_age_seconds,
            self.market_data_max_age_seconds,
            self.oms_max_age_seconds,
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("freshness thresholds must be finite non-negative numbers")
            try:
                valid = math.isfinite(value) and value >= 0
            except (OverflowError, TypeError):
                valid = False
            if not valid:
                raise ValueError("freshness thresholds must be finite non-negative numbers")


@dataclass(frozen=True, slots=True)
class HealthSnapshot:
    """Injected heartbeat, market-data, OMS, hard-latch, and drift evidence."""

    evaluated_at: datetime
    heartbeat: TimedEvidence | None
    market_data: TimedEvidence | None
    oms_ready: TimedEvidence | None
    hard_latch_active: bool | None
    drift_status: DriftStatus | None = None


@dataclass(frozen=True, slots=True)
class WatchdogDecision:
    """Fail-closed entry dispatch decision and bounded diagnostic values."""

    entry_dispatch_allowed: bool
    reasons: tuple[str, ...]
    heartbeat_age_seconds: float | None
    market_data_age_seconds: float | None
    oms_age_seconds: float | None

    def __post_init__(self) -> None:
        """Reject decisions whose diagnostics conflict with entry admission."""
        if type(self.entry_dispatch_allowed) is not bool:
            raise ValueError("entry_dispatch_allowed must be boolean")
        if not isinstance(self.reasons, tuple) or any(
            not isinstance(reason, str) or not reason.strip() for reason in self.reasons
        ):
            raise ValueError("watchdog reasons must be a tuple of non-empty strings")
        if self.entry_dispatch_allowed == bool(self.reasons):
            raise ValueError("watchdog admission must agree with its failure reasons")
        for value in (
            self.heartbeat_age_seconds,
            self.market_data_age_seconds,
            self.oms_age_seconds,
        ):
            if value is None:
                continue
            try:
                valid = (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(value)
                    and (
                        value >= 0
                        or (not self.entry_dispatch_allowed and "future_evidence" in self.reasons)
                    )
                )
            except (OverflowError, TypeError):
                valid = False
            if not valid:
                raise ValueError("watchdog evidence ages must be finite and causally explained")


def watchdog_blocks_dispatch(action: DispatchAction, decision: WatchdogDecision) -> bool:
    """Return whether the entry watchdog blocks this explicitly typed action.

    The watchdog only blocks new entries. A ``False`` result for an exit,
    reduce-only, cancellation, or protection action means only that this entry
    policy does not block it; the action still requires its own admission checks.
    Unknown action or malformed decision types fail closed.

    Args:
        action: Explicit class of the proposed live dispatch.
        decision: Pure watchdog result evaluated from current health evidence.

    Returns:
        ``True`` when this policy blocks the action; ``False`` when it does not.
    """
    if not isinstance(action, DispatchAction) or not isinstance(decision, WatchdogDecision):
        return True
    if action is not DispatchAction.ENTRY:
        return False
    if type(decision.entry_dispatch_allowed) is not bool:
        return True
    if not isinstance(decision.reasons, tuple) or decision.reasons:
        return True
    return not decision.entry_dispatch_allowed


def _age(
    evidence: TimedEvidence | None, now: datetime, maximum: float, missing: str
) -> tuple[float | None, str | None]:
    """Return validated observation age and a bounded failure reason, if any.

    Args:
        evidence: Required health observation, or ``None`` when the source is unavailable.
        now: Aware timestamp at which the watchdog evaluates the observation.
        maximum: Explicit maximum accepted age in seconds.
        missing: Fixed reason to use when ``evidence`` is absent.

    Returns:
        Observation age in seconds and a bounded reason; malformed inputs return no age.
    """
    if evidence is None:
        return None, missing
    if not isinstance(evidence, TimedEvidence) or not isinstance(evidence.value, bool):
        return None, "malformed_evidence"
    if not isinstance(evidence.source_id, str) or not evidence.source_id.strip():
        return None, "malformed_evidence"
    if not isinstance(evidence.observed_at, datetime):
        return None, "malformed_evidence"
    if not _is_aware(evidence.observed_at) or not _is_aware(now):
        return None, "malformed_evidence"
    try:
        age = (now - evidence.observed_at).total_seconds()
    except Exception:
        return None, "malformed_evidence"
    if not math.isfinite(age):
        return None, "malformed_evidence"
    if age < 0:
        return age, "future_evidence"
    if age > maximum:
        return age, "stale_evidence"
    if not evidence.value:
        return age, "unhealthy_evidence"
    return age, None


def _is_aware(value: datetime) -> bool:
    """Return whether ``value`` has a usable UTC offset for timestamp comparison.

    Args:
        value: Datetime whose timezone implementation is checked.

    Returns:
        ``True`` only when the timezone supplies a concrete ``timedelta`` offset.
    """
    try:
        offset = value.utcoffset()
    except Exception:
        return False
    return value.tzinfo is not None and isinstance(offset, timedelta)


def evaluate_watchdog(snapshot: HealthSnapshot, policy: WatchdogPolicy) -> WatchdogDecision:
    """Evaluate injected health evidence without performing external actions.

    Args:
        snapshot: Current timestamped health evidence and existing hard-latch state.
        policy: Explicit maximum accepted ages for each required observation.

    Returns:
        A deterministic decision that can only allow or block new entry dispatch.
    """
    reasons: list[str] = []
    if not isinstance(snapshot, HealthSnapshot) or not isinstance(policy, WatchdogPolicy):
        return WatchdogDecision(False, ("malformed_snapshot",), None, None, None)
    now = snapshot.evaluated_at
    if not isinstance(now, datetime) or not _is_aware(now):
        return WatchdogDecision(False, ("malformed_snapshot",), None, None, None)
    heartbeat_age, heartbeat_reason = _age(
        snapshot.heartbeat, now, policy.heartbeat_max_age_seconds, "heartbeat_missing"
    )
    data_age, data_reason = _age(
        snapshot.market_data, now, policy.market_data_max_age_seconds, "market_data_missing"
    )
    oms_age, oms_reason = _age(snapshot.oms_ready, now, policy.oms_max_age_seconds, "oms_missing")
    reasons.extend(reason for reason in (heartbeat_reason, data_reason, oms_reason) if reason)
    if snapshot.hard_latch_active is None:
        reasons.append("hard_latch_unavailable")
    elif type(snapshot.hard_latch_active) is not bool:
        reasons.append("malformed_evidence")
    elif snapshot.hard_latch_active:
        reasons.append("hard_latch_active")
    if snapshot.drift_status is None:
        reasons.append("drift_unavailable")
    elif not isinstance(snapshot.drift_status, DriftStatus):
        reasons.append("drift_malformed")
    elif snapshot.drift_status is not DriftStatus.HEALTHY:
        reasons.append(f"drift_{snapshot.drift_status.value}")
    return WatchdogDecision(not reasons, tuple(reasons), heartbeat_age, data_age, oms_age)


@dataclass(frozen=True, slots=True)
class HealthEvidenceSupervisor:
    """Collect source-timestamped health evidence for the existing watchdog policy.

    A reading is accepted only when its identity matches the bound source's
    declared ID. Missing, failing, or mismatched sources remain unavailable; this
    supervisor never supplies health, source timestamps, or policy thresholds.
    """

    policy: WatchdogPolicy
    heartbeat_source: HealthEvidenceSource | None = None
    market_data_source: HealthEvidenceSource | None = None
    oms_source: HealthEvidenceSource | None = None

    def snapshot(
        self,
        *,
        evaluated_at: datetime,
        hard_latch_active: bool | None,
        drift_status: DriftStatus | None,
    ) -> HealthSnapshot:
        """Build a snapshot from the latest typed source observations.

        Args:
            evaluated_at: Caller-supplied aware time for evaluating the collected evidence.
            hard_latch_active: Current hard-latch state, or ``None`` when its state is unknown.
            drift_status: Current drift state, or ``None`` when no state is available.

        Returns:
            A snapshot preserving each source's identity and observation timestamp.
        """
        return HealthSnapshot(
            evaluated_at=evaluated_at,
            heartbeat=_read_source(self.heartbeat_source),
            market_data=_read_source(self.market_data_source),
            oms_ready=_read_source(self.oms_source),
            hard_latch_active=hard_latch_active,
            drift_status=drift_status,
        )

    def evaluate(
        self,
        *,
        evaluated_at: datetime,
        hard_latch_active: bool | None,
        drift_status: DriftStatus | None,
    ) -> WatchdogDecision:
        """Evaluate one collected snapshot under the configured watchdog policy.

        Args:
            evaluated_at: Caller-supplied aware time for evaluating the evidence.
            hard_latch_active: Current hard-latch state, or ``None`` when unknown.
            drift_status: Current drift state, or ``None`` when unavailable.

        Returns:
            The entry-dispatch decision from the existing watchdog evaluator.
        """
        return evaluate_watchdog(
            self.snapshot(
                evaluated_at=evaluated_at,
                hard_latch_active=hard_latch_active,
                drift_status=drift_status,
            ),
            self.policy,
        )

    def blocks_dispatch(
        self,
        action: DispatchAction,
        *,
        evaluated_at: datetime,
        hard_latch_active: bool | None,
        drift_status: DriftStatus | None,
    ) -> bool:
        """Apply watchdog supervision only to explicitly classified entry actions.

        Args:
            action: Explicit classification of the proposed action.
            evaluated_at: Caller-supplied aware evaluation time.
            hard_latch_active: Current hard-latch state, or ``None`` when unknown.
            drift_status: Current drift state, or ``None`` when unavailable.

        Returns:
            ``True`` when entry dispatch is blocked or the action type is unknown;
            non-entry actions are left to their independent admission checks.
        """
        if not isinstance(action, DispatchAction):
            return True
        if action is not DispatchAction.ENTRY:
            return False
        return watchdog_blocks_dispatch(
            action,
            self.evaluate(
                evaluated_at=evaluated_at,
                hard_latch_active=hard_latch_active,
                drift_status=drift_status,
            ),
        )


def _read_source(source: HealthEvidenceSource | None) -> TimedEvidence | None:
    """Return an observation only when its explicit source identity matches the binding.

    Args:
        source: Bound source, or ``None`` when no source is configured.

    Returns:
        The latest source observation, or ``None`` when the source is missing,
        failing, unidentified, or reports another source's identity.
    """
    if source is None:
        return None
    try:
        source_id = source.source_id
        evidence = source.latest_evidence()
    except Exception:
        return None
    if not isinstance(source_id, str) or not source_id.strip():
        return None
    if not isinstance(evidence, TimedEvidence) or evidence.source_id != source_id:
        return None
    return evidence
