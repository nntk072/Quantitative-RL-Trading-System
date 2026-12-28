"""Versioned outcomes for conditional candidate-proposal replay."""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal

import pandas as pd

from evaluation.candidate_proposals import CandidateProposal
from market_data.splits import ChronologicalRole, split_chronological_intervals

CONDITIONAL_OUTCOME_SCHEMA_VERSION = "candidate-conditional-outcome-v3"
ENTRY_MATCH_LAG = pd.Timedelta(minutes=5)

OutcomeStatus = Literal[
    "filled_resolved",
    "unfilled_expired",
    "censored_order_horizon",
    "censored_exit_horizon",
    "unresolved_data",
]


def _timestamp(value: str, field: str) -> datetime:
    """Parse a non-empty ISO timestamp with an explicit timezone.

    Args:
        value: ISO 8601 timestamp text.
        field: Field name used in validation errors.

    Returns:
        Parsed timezone-aware timestamp.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def _timestamp_ns(value: str, field: str) -> pd.Timestamp:
    """Parse an ISO timestamp without discarding sub-microsecond precision.

    Args:
        value: ISO 8601 timestamp text.
        field: Field name used in validation errors.

    Returns:
        Timezone-aware timestamp with nanosecond precision.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO timestamp")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO timestamp") from exc
    if pd.isna(parsed) or parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def _finite(value: float | None, field: str) -> float | None:
    """Return a finite optional number or reject invalid evidence.

    Args:
        value: Optional number recorded in the candidate outcome.
        field: Field name used in validation errors.

    Returns:
        Finite float, or ``None`` when the value is absent.
    """
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite")
    return numeric


def _integrated_interval_uniqueness(
    times: Sequence[int],
    cumulative_area: Sequence[float],
    active_counts: Sequence[int],
    until: int,
) -> float:
    """Integrate inverse interval concurrency through one timestamp.

    Args:
        times: Ordered event timestamps for active-label count changes.
        cumulative_area: Integrated inverse concurrency before each event.
        active_counts: Active interval counts immediately after each event.
        until: Timestamp through which interval uniqueness is integrated.

    Returns:
        Integrated inverse concurrency through ``until``.
    """
    event_index = bisect_right(times, until) - 1
    if event_index < 0:
        return 0.0
    result = cumulative_area[event_index]
    active = active_counts[event_index]
    if active > 0:
        result += (until - times[event_index]) / active
    return result


@dataclass(frozen=True, slots=True)
class CandidateConditionalOutcome:
    """One fixed-proposal, fixed-bracket outcome with explicit missingness."""

    proposal_id: str
    status: OutcomeStatus
    evaluated_until: str
    order_expires_at: str
    stop_choice: str
    target_choice: str
    fill_time: str | None = None
    fill_price: float | None = None
    exit_time: str | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    net_r: float | None = None
    unresolved_reason: str | None = None
    horizon_mapping_id: str = ""
    horizon_cutoff_at: str = ""
    horizon_bar_grid_sha256: str = ""
    outcome_id: str = ""
    schema_version: str = CONDITIONAL_OUTCOME_SCHEMA_VERSION
    estimand: str = "conditional_fixed_entry"

    def __post_init__(self) -> None:
        """Validate outcome identity, chronology, and status-specific fields.

        Raises:
            ValueError: If the schema version, identity, or status is unsupported, the fill, exit,
                and unresolved fields do not match the status, or a timestamp is out of order.
        """
        if self.schema_version != CONDITIONAL_OUTCOME_SCHEMA_VERSION:
            raise ValueError("unsupported conditional outcome schema version")
        if not self.proposal_id.strip():
            raise ValueError("proposal_id is required")
        if not self.horizon_mapping_id.strip():
            raise ValueError("horizon_mapping_id is required")
        _timestamp(self.horizon_cutoff_at, "horizon_cutoff_at")
        if len(self.horizon_bar_grid_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.horizon_bar_grid_sha256
        ):
            raise ValueError("horizon_bar_grid_sha256 must be a lowercase SHA-256 digest")
        if not self.stop_choice.strip() or not self.target_choice.strip():
            raise ValueError("outcome requires explicit stop and target choices")
        if self.estimand != "conditional_fixed_entry":
            raise ValueError("outcome must declare the conditional_fixed_entry estimand")
        if self.status not in {
            "filled_resolved",
            "unfilled_expired",
            "censored_order_horizon",
            "censored_exit_horizon",
            "unresolved_data",
        }:
            raise ValueError("unsupported conditional outcome status")

        evaluated = _timestamp(self.evaluated_until, "evaluated_until")
        expires = _timestamp(self.order_expires_at, "order_expires_at")
        fill_time = _timestamp(self.fill_time, "fill_time") if self.fill_time else None
        exit_time = _timestamp(self.exit_time, "exit_time") if self.exit_time else None
        fill_price = _finite(self.fill_price, "fill_price")
        exit_price = _finite(self.exit_price, "exit_price")
        net_r = _finite(self.net_r, "net_r")

        if self.status == "filled_resolved":
            if any(
                value is None for value in (fill_time, fill_price, exit_time, exit_price, net_r)
            ):
                raise ValueError("resolved outcome requires fill, exit, and net R")
            if not self.exit_reason or self.unresolved_reason:
                raise ValueError("resolved outcome requires only an exit reason")
            assert fill_time is not None and exit_time is not None
            if fill_time > expires or fill_time > evaluated:
                raise ValueError("resolved fill chronology is invalid")
            if exit_time < fill_time or exit_time > evaluated:
                raise ValueError("resolved exit chronology is invalid")
        elif self.status == "censored_exit_horizon":
            if (
                fill_time is None
                or fill_price is None
                or any(
                    value is not None for value in (exit_time, exit_price, net_r, self.exit_reason)
                )
            ):
                raise ValueError("censored exit requires a fill and no realized exit label")
            if self.unresolved_reason:
                raise ValueError("censored exit cannot carry an unresolved-data reason")
            if fill_time > expires or fill_time > evaluated:
                raise ValueError("censored fill chronology is invalid")
        elif self.status == "unresolved_data":
            if not self.unresolved_reason or any(
                value is not None for value in (exit_time, exit_price, net_r, self.exit_reason)
            ):
                raise ValueError("unresolved outcome requires a reason and cannot carry returns")
            if (fill_time is None) != (fill_price is None):
                raise ValueError("known unresolved fill requires both time and price")
            if fill_time is not None and (fill_time > expires or fill_time > evaluated):
                raise ValueError("unresolved fill chronology is invalid")
        else:
            if any(
                value is not None
                for value in (
                    fill_time,
                    fill_price,
                    exit_time,
                    exit_price,
                    net_r,
                    self.exit_reason,
                    self.unresolved_reason,
                )
            ):
                raise ValueError("unfilled and order-censored outcomes cannot carry execution")
            if self.status == "unfilled_expired" and evaluated < expires:
                raise ValueError("unfilled outcome cannot be final before expiry")
            if self.status == "censored_order_horizon" and evaluated >= expires:
                raise ValueError("order censoring must end before expiry")

        if not self.outcome_id:
            identity = {
                "proposal_id": self.proposal_id,
                "stop_choice": self.stop_choice,
                "target_choice": self.target_choice,
                "horizon_mapping_id": self.horizon_mapping_id,
                "horizon_cutoff_at": self.horizon_cutoff_at,
                "horizon_bar_grid_sha256": self.horizon_bar_grid_sha256,
                "schema_version": self.schema_version,
            }
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            object.__setattr__(self, "outcome_id", f"co3-{digest[:24]}")

    def to_record(self) -> dict[str, object]:
        """Return a JSON-compatible, versioned outcome record.

        Returns:
            Outcome fields as a mapping suitable for JSON serialization.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CandidateOutcomeHorizonMapping:
    """Registry-resolved horizon cutoff tied to one proposal and complete M1 grid."""

    mapping_id: str
    proposal_id: str
    anchor_at: str
    cutoff_at: str
    bar_grid_sha256: str

    def __post_init__(self) -> None:
        """Validate mapping identities, cutoff ordering, and grid digest format.

        Raises:
            ValueError: If an identity is blank, the cutoff precedes its anchor, or the grid
                digest is not a lowercase SHA-256 value.
        """
        if not self.mapping_id.strip() or not self.proposal_id.strip():
            raise ValueError("registered horizon mapping and proposal identities are required")
        anchor = _timestamp_ns(self.anchor_at, "horizon anchor")
        cutoff = _timestamp_ns(self.cutoff_at, "horizon cutoff")
        if cutoff < anchor:
            raise ValueError("horizon cutoff cannot precede its anchor")
        if len(self.bar_grid_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.bar_grid_sha256
        ):
            raise ValueError("bar_grid_sha256 must be a lowercase SHA-256 digest")

    def validate(self, proposal: CandidateProposal, bar_grid: pd.DatetimeIndex) -> pd.Timestamp:
        """Bind this mapping to a proposal and return its UTC cutoff.

        Args:
            proposal: Candidate proposal whose action time anchors the mapping.
            bar_grid: Complete, sorted, unique timezone-aware M1 open-time grid.

        Returns:
            The registered cutoff as a UTC timestamp on ``bar_grid``.

        Raises:
            ValueError: If the proposal, anchor, cutoff, grid alignment, or grid digest differs
                from the registered mapping.
        """
        if self.proposal_id != proposal.proposal_id:
            raise ValueError("horizon mapping belongs to another proposal")
        grid = pd.DatetimeIndex(bar_grid)
        if (
            grid.tz is None
            or grid.hasnans
            or not grid.is_monotonic_increasing
            or not grid.is_unique
        ):
            raise ValueError("complete bar grid must be timezone-aware, sorted, and unique")
        grid = grid.tz_convert("UTC")
        if any((grid.second != 0) | (grid.microsecond != 0) | (grid.nanosecond != 0)):
            raise ValueError("complete bar grid must contain minute-open timestamps")
        expected_anchor = _timestamp_ns(
            proposal.eligible_action_fill_time or proposal.valid_from, "proposal horizon anchor"
        )
        anchor = _timestamp_ns(self.anchor_at, "horizon anchor")
        cutoff = _timestamp_ns(self.cutoff_at, "horizon cutoff")
        if anchor != expected_anchor:
            raise ValueError("horizon mapping anchor does not match the proposal action time")
        if cutoff < expected_anchor or cutoff not in grid:
            raise ValueError("horizon cutoff must be on the complete bar grid after the anchor")
        grid_ns = grid.to_numpy(dtype="datetime64[ns]").view("i8")
        if hashlib.sha256(grid_ns.tobytes()).hexdigest() != self.bar_grid_sha256:
            raise ValueError("horizon mapping does not match the complete bar grid")
        return cutoff

    @classmethod
    def from_registry_record(
        cls,
        record: Mapping[str, object],
        proposal: CandidateProposal,
        bar_grid: pd.DatetimeIndex,
    ) -> CandidateOutcomeHorizonMapping:
        """Convert a verified registry row and bind it to its proposal and full grid.

        Args:
            record: Concrete row returned by the registered horizon mapping resolver.
            proposal: Proposal whose identity and action-time anchor must match the row.
            bar_grid: Complete M1 timestamp grid whose digest and cutoff are verified.

        Returns:
            A proposal-bound concrete mapping validated against ``bar_grid``.

        Raises:
            KeyError: If a required mapping field is absent.
            TypeError: If a mapping field is not a string.
            ValueError: If proposal identity, anchor, cutoff, or grid validation fails.
        """
        fields = ("mapping_id", "proposal_id", "anchor_at", "cutoff_at", "bar_grid_sha256")
        values = {field: record[field] for field in fields}
        if any(not isinstance(value, str) for value in values.values()):
            raise TypeError("registered horizon mapping fields must be strings")
        mapping = cls(**values)  # type: ignore[arg-type]
        mapping.validate(proposal, bar_grid)
        return mapping


@dataclass(frozen=True, slots=True)
class CandidateLabelCriterion:
    """Registered evaluator for a resolved net-return input and its declared unit.

    Attributes:
        criterion_id: Stable identity of the registered decision rule.
        input_unit: Unit used to interpret the resolved net-return value.
        evaluator: Caller-supplied rule that returns a binary class.
    """

    criterion_id: str
    input_unit: str
    evaluator: Callable[[float, str], bool | int]

    def __post_init__(self) -> None:
        """Reject absent identities, units, or evaluator callables."""
        if not isinstance(self.criterion_id, str) or not self.criterion_id.strip():
            raise ValueError("criterion_id is required")
        if not isinstance(self.input_unit, str) or not self.input_unit.strip():
            raise ValueError("criterion input unit is required")
        if self.input_unit != "R":
            raise ValueError("candidate net-return criteria must declare input_unit='R'")
        if not callable(self.evaluator):
            raise ValueError("criterion evaluator is required")

    def evaluate(self, value: float) -> int:
        """Evaluate one resolved net return and require a binary result.

        Args:
            value: Resolved outcome value in ``input_unit``.

        Returns:
            Binary class returned by the registered evaluator.

        Raises:
            ValueError: If the value is non-finite or the evaluator returns a non-binary value.
        """
        numeric_value = _finite(value, "criterion_input")
        assert numeric_value is not None
        result = self.evaluator(numeric_value, self.input_unit)
        if type(result) not in (bool, int) or result not in (False, True, 0, 1):
            raise ValueError("criterion evaluator must return a binary result")
        return int(result)


@dataclass(frozen=True, slots=True)
class CandidateBinaryLabel:
    """Binary label for one resolved candidate outcome.

    The label retains ``outcome_id`` as a stable link to its resolved source
    record and stores the realized ``net_r`` used by the caller-supplied
    criterion. Generated ``label_id`` values hash the criterion identity and
    unit together with the source outcome and realized label provenance.

    Attributes:
        proposal_id: Identity of the candidate proposal being labeled.
        decision_at: Time when the proposal became actionable.
        outcome_end_at: Resolved outcome exit time when the label became available.
        target: Binary result returned by the supplied criterion evaluator.
        net_r: Present, finite realized net return in ``criterion_input_unit``.
        criterion_id: Caller-supplied identity for the criterion that produced ``target``.
        criterion_input_unit: Declared unit for the realized criterion input; candidate returns
            use ``R``.
        outcome_id: Stable identity of the resolved outcome record used for this label.
        label_id: Optional externally supplied label identity, or a generated provenance hash.
    """

    proposal_id: str
    decision_at: str
    outcome_end_at: str
    target: int
    net_r: float
    criterion_id: str
    criterion_input_unit: str
    outcome_id: str
    label_id: str = ""

    def __post_init__(self) -> None:
        """Reject labels with invalid identity, chronology, or target semantics.

        Raises:
            ValueError: If proposal, outcome, or criterion identity is missing; the unit is not
                ``R``; either timestamp is invalid or the outcome ends before the decision;
                ``target`` is not binary; or realized ``net_r`` is absent or non-finite.
        """
        if not self.proposal_id.strip():
            raise ValueError("proposal_id is required")
        if not isinstance(self.outcome_id, str) or not self.outcome_id.strip():
            raise ValueError("outcome_id is required")
        if not isinstance(self.criterion_id, str) or not self.criterion_id.strip():
            raise ValueError("criterion_id is required")
        if not isinstance(self.criterion_input_unit, str) or not self.criterion_input_unit.strip():
            raise ValueError("criterion_input_unit is required")
        if self.criterion_input_unit != "R":
            raise ValueError("candidate binary labels must declare criterion_input_unit='R'")
        decision_at = _timestamp_ns(self.decision_at, "decision_at")
        outcome_end_at = _timestamp_ns(self.outcome_end_at, "outcome_end_at")
        if outcome_end_at < decision_at:
            raise ValueError("outcome_end_at must not precede decision_at")
        if isinstance(self.target, bool) or self.target not in (0, 1):
            raise ValueError("target must be binary")
        net_r = _finite(self.net_r, "net_r")
        if net_r is None:
            raise ValueError("net_r is required for a resolved binary label")
        if not self.label_id:
            identity = {
                "proposal_id": self.proposal_id,
                "decision_at": self.decision_at,
                "outcome_end_at": self.outcome_end_at,
                "outcome_id": self.outcome_id,
                "target": self.target,
                "net_r": net_r,
                "criterion_id": self.criterion_id,
                "criterion_input_unit": self.criterion_input_unit,
            }
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            object.__setattr__(self, "label_id", f"cbl1-{digest[:24]}")


@dataclass(frozen=True, slots=True)
class CandidateLabelSplit:
    """Chronological candidate labels, retaining rows excluded by outcome timing."""

    training: tuple[CandidateBinaryLabel, ...]
    validation: tuple[CandidateBinaryLabel, ...]
    purged_training: tuple[CandidateBinaryLabel, ...]
    purged_validation: tuple[CandidateBinaryLabel, ...]
    outside_window: tuple[CandidateBinaryLabel, ...]
    interval_manifest: dict[str, object]


def candidate_supervised_label(
    proposal: CandidateProposal,
    outcome: CandidateConditionalOutcome,
    criterion: CandidateLabelCriterion | None,
) -> CandidateBinaryLabel | None:
    """Create a label only when the fixed replay outcome is fully resolved.

    Decision time is the earliest actionable proposal time. The label becomes
    available only at the resolved exit; unfilled, censored, and unresolved
    outcomes remain separate from the binary target.

    Args:
        proposal: Causal proposal whose features are observed at ``valid_from``.
        outcome: Fixed-bracket replay outcome for that proposal.
        criterion: Explicit registered criterion applied to resolved net return. ``None`` is
            rejected so callers cannot silently create labels without a criterion.

    Returns:
        A binary label for a resolved outcome, or ``None`` for other statuses.

    Raises:
        ValueError: If the criterion is absent, identities differ, the outcome ends too early, or
            its evaluator does not return a binary result.
    """
    if not isinstance(criterion, CandidateLabelCriterion):
        raise ValueError("a registered candidate-label criterion is required")
    if proposal.proposal_id != outcome.proposal_id:
        raise ValueError("proposal and outcome identities do not match")
    if outcome.status != "filled_resolved":
        return None
    assert outcome.exit_time is not None and outcome.net_r is not None
    decision_at = _timestamp_ns(proposal.valid_from, "valid_from")
    outcome_end_at = _timestamp_ns(outcome.exit_time, "exit_time")
    if outcome_end_at < decision_at:
        raise ValueError("outcome cannot end before the proposal decision")
    return CandidateBinaryLabel(
        proposal_id=proposal.proposal_id,
        decision_at=proposal.valid_from,
        outcome_end_at=outcome.exit_time,
        target=criterion.evaluate(outcome.net_r),
        net_r=outcome.net_r,
        criterion_id=criterion.criterion_id,
        criterion_input_unit=criterion.input_unit,
        outcome_id=outcome.outcome_id,
    )


def partition_candidate_labels(
    labels: tuple[CandidateBinaryLabel, ...],
    *,
    training_start: str,
    training_end: str,
    validation_start: str,
    validation_end: str,
) -> CandidateLabelSplit:
    """Split resolved labels by decision time and purge any label ending past its horizon.

    Args:
        labels: Resolved candidate labels with decision and outcome-end times.
        training_start: Inclusive training decision boundary.
        training_end: Inclusive last time a training outcome may become available.
        validation_start: Inclusive first validation decision boundary.
        validation_end: Inclusive last time a validation outcome may become available.

    Returns:
        Split labels, including cross-boundary rows kept in explicit purge groups.

    Raises:
        ValueError: If a training or validation boundary is out of order: training starts after it
            ends, training ends at or after validation starts, validation starts after it ends, or
            labels mix criterion IDs or input units.
    """
    criterion_contracts = {(label.criterion_id, label.criterion_input_unit) for label in labels}
    if len(criterion_contracts) > 1:
        raise ValueError("all labels in a split must share one criterion ID and input unit")
    train_start = _timestamp_ns(training_start, "training_start")
    train_end = _timestamp_ns(training_end, "training_end")
    valid_start = _timestamp_ns(validation_start, "validation_start")
    valid_end = _timestamp_ns(validation_end, "validation_end")
    if train_start > train_end:
        raise ValueError("training_start must not follow training_end")
    if train_end >= valid_start:
        raise ValueError("training_end must precede validation_start")
    if valid_start > valid_end:
        raise ValueError("validation_start must not follow validation_end")

    interval_split = split_chronological_intervals(
        [label.decision_at for label in labels],
        [label.outcome_end_at for label in labels],
        (
            ChronologicalRole(
                "training",
                train_start,
                pd.Timestamp(training_end) + pd.Timedelta(nanoseconds=1),
            ),
            ChronologicalRole(
                "validation",
                valid_start,
                pd.Timestamp(validation_end) + pd.Timedelta(nanoseconds=1),
            ),
        ),
    )
    training: list[CandidateBinaryLabel] = []
    validation: list[CandidateBinaryLabel] = []
    purged_training: list[CandidateBinaryLabel] = []
    purged_validation: list[CandidateBinaryLabel] = []
    outside_window: list[CandidateBinaryLabel] = []
    for label, assignment in zip(labels, interval_split.assignments, strict=True):
        if assignment.role == "training":
            destination = training if assignment.status == "included" else purged_training
        elif assignment.role == "validation":
            destination = validation if assignment.status == "included" else purged_validation
        else:
            destination = outside_window
        destination.append(label)

    return CandidateLabelSplit(
        training=tuple(training),
        validation=tuple(validation),
        purged_training=tuple(purged_training),
        purged_validation=tuple(purged_validation),
        outside_window=tuple(outside_window),
        interval_manifest=interval_split.to_manifest(
            sample_ids=[label.proposal_id for label in labels]
        ),
    )


def candidate_interval_uniqueness_weights(
    labels: Sequence[CandidateBinaryLabel], *, strata: Sequence[str]
) -> tuple[float, ...]:
    """Measure each label's inverse-concurrency share within caller-frozen strata.

    Each outcome interval is treated as half-open ``[decision_at, outcome_end_at)``.
    The weight is the time-average of ``1 / concurrent_labels`` over that interval.
    A zero-duration interval receives weight 1.0. Labels, including those with
    identical intervals, remain present; this function returns weights only and
    does not inspect targets or returns.

    Args:
        labels: Resolved labels carrying decision and outcome-end timestamps.
        strata: Non-empty caller-defined stratum for each label, in matching order.

    Returns:
        Uniqueness weights aligned with ``labels``.

    Raises:
        ValueError: If the strata do not give one non-empty stratum per label, an outcome ends
            before it starts, or the concurrency sweep goes negative.
    """
    if len(labels) != len(strata) or any(
        not isinstance(value, str) or not value.strip() for value in strata
    ):
        raise ValueError("provide one non-empty stratum per label")

    def utc_nanoseconds(value: str, field: str) -> int:
        """Convert a validated timestamp to UTC epoch nanoseconds.

        Args:
            value: Timezone-aware ISO timestamp.
            field: Field name used in any validation error.

        Returns:
            Timestamp represented as UTC nanoseconds since the Unix epoch.
        """
        return int(_timestamp_ns(value, field).tz_convert("UTC").value)

    groups: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for index, (label, stratum) in enumerate(zip(labels, strata, strict=True)):
        start = utc_nanoseconds(label.decision_at, "decision_at")
        end = utc_nanoseconds(label.outcome_end_at, "outcome_end_at")
        if end < start:
            raise ValueError("outcome_end_at must not precede decision_at")
        groups[stratum].append((index, start, end))

    weights = [1.0] * len(labels)
    for intervals in groups.values():
        events: dict[int, int] = defaultdict(int)
        for _, start, end in intervals:
            if end > start:
                events[start] += 1
                events[end] -= 1
        times = sorted(events)
        if not times:
            continue

        active_counts: list[int] = []
        cumulative_area: list[float] = []
        active = 0
        area = 0.0
        for event_index, current in enumerate(times):
            active += events[current]
            if active < 0:
                raise ValueError("candidate label interval sweep produced negative concurrency")
            active_counts.append(active)
            cumulative_area.append(area)
            if event_index + 1 < len(times) and active > 0:
                area += (times[event_index + 1] - current) / active

        for index, start, end in intervals:
            if end > start:
                weights[index] = min(
                    1.0,
                    max(
                        0.0,
                        (
                            _integrated_interval_uniqueness(
                                times, cumulative_area, active_counts, end
                            )
                            - _integrated_interval_uniqueness(
                                times, cumulative_area, active_counts, start
                            )
                        )
                        / (end - start),
                    ),
                )

    return tuple(weights)


SelectionDisposition = Literal["selected", "skipped_voluntary", "unavailable", "rejected"]


@dataclass(frozen=True, slots=True)
class CandidateEpisodeSelectionRecord:
    """One deduplicated candidate episode joined with policy choice and replay outcome."""

    symbol: str
    setup_family: str
    direction: int
    source_timeframe: str
    source_event_id: str
    decision_timestamp: str
    disposition: SelectionDisposition
    outcome_status: OutcomeStatus
    net_r: float | None = None
    outcome_end_at: str | None = None

    def __post_init__(self) -> None:
        """Validate episode identity, disposition, and outcome-status invariants.

        Raises:
            ValueError: If a required identity field is blank, ``direction`` is not -1 or 1, or
                ``net_r`` is present or missing contrary to the outcome status.
        """
        if (
            not self.symbol.strip()
            or not self.setup_family.strip()
            or not self.source_timeframe.strip()
        ):
            raise ValueError("symbol, setup_family, and source_timeframe are required")
        if not self.source_event_id.strip():
            raise ValueError("source_event_id is required")
        if int(self.direction) not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        _timestamp_ns(self.decision_timestamp, "decision_timestamp")
        if self.outcome_end_at is not None:
            _timestamp_ns(self.outcome_end_at, "outcome_end_at")
        if self.outcome_status == "filled_resolved":
            if _finite(self.net_r, "net_r") is None:
                raise ValueError("filled_resolved outcomes require net_r")
        elif self.net_r is not None:
            raise ValueError("only filled_resolved outcomes may carry net_r")

    @property
    def event_key(self) -> tuple[str, str, int, str, str]:
        """Stable event identity used for first-eligible deduplication.

        Returns:
            Tuple of ``(symbol, setup_family, direction, source_timeframe, source_event_id)``.
        """
        return (
            self.symbol,
            self.setup_family,
            int(self.direction),
            self.source_timeframe,
            self.source_event_id,
        )


def deduplicate_first_eligible_episodes(
    records: Sequence[CandidateEpisodeSelectionRecord],
) -> tuple[tuple[CandidateEpisodeSelectionRecord, ...], int]:
    """Keep the first eligible decision per distinct candidate event in chronological order.

    Args:
        records: Candidate episode selection records to deduplicate.

    Returns:
        Tuple of ``(kept_records, collapsed_count)``.
    """
    ordered = sorted(
        records,
        key=lambda rec: (
            _timestamp_ns(rec.decision_timestamp, "decision_timestamp"),
            rec.symbol,
            rec.setup_family,
            int(rec.direction),
            rec.source_timeframe,
            rec.source_event_id,
        ),
    )
    seen: set[tuple[str, str, int, str, str]] = set()
    kept: list[CandidateEpisodeSelectionRecord] = []
    collapsed = 0
    for rec in ordered:
        key = rec.event_key
        if key in seen:
            collapsed += 1
            continue
        seen.add(key)
        kept.append(rec)
    return tuple(kept), collapsed


def match_entries_to_candidates(
    pool: pd.DataFrame,
    opens: pd.DataFrame,
    *,
    max_lag: pd.Timedelta = ENTRY_MATCH_LAG,
) -> tuple[pd.Series, int]:
    """Mark the pool candidate behind each entry of a replayed policy.

    An entry takes the latest unused candidate of the same setup family, source timeframe and
    direction whose decision minute is at most ``max_lag`` before the entry's decision minute.

    Args:
        pool: Candidate pool with ``setup_family``, ``source_timeframe``, ``direction`` and
            ``decision_at`` columns.
        opens: Opening fills with ``primary_idea``, ``primary_setup_timeframe``,
            ``primary_direction`` and ``trade_setup_decision_time`` columns, in fill order.
        max_lag: Longest delay between the candidate and the entry decision.

    Returns:
        A boolean mask over ``pool`` rows that were entered, and the number of unmatched entries.
    """
    selected = pd.Series(False, index=pool.index)
    if opens.empty:
        return selected, 0
    minutes = pd.to_datetime(pool["decision_at"], utc=True, format="ISO8601").dt.floor("min")
    by_setup: dict[tuple[str, str, int], list[tuple[pd.Timestamp, int]]] = defaultdict(list)
    for position, (family, timeframe, direction) in enumerate(
        zip(pool["setup_family"], pool["source_timeframe"], pool["direction"], strict=True)
    ):
        by_setup[(str(family), str(timeframe).upper(), int(direction))].append(
            (minutes.iloc[position], position)
        )
    for candidates in by_setup.values():
        candidates.sort()
    used: set[int] = set()
    unmatched = 0
    for family, timeframe, direction, decided_at in zip(
        opens["primary_idea"],
        opens["primary_setup_timeframe"],
        opens["primary_direction"],
        opens["trade_setup_decision_time"],
        strict=True,
    ):
        decided = pd.Timestamp(decided_at).tz_convert("UTC").floor("min")
        group = by_setup.get((str(family), str(timeframe).upper(), int(direction)), [])
        eligible = [
            position
            for minute, position in group
            if minute <= decided and decided - minute <= max_lag and position not in used
        ]
        if eligible:
            used.add(eligible[-1])
        else:
            unmatched += 1
    selected.iloc[sorted(used)] = True
    return selected, unmatched


def summarize_common_replay_selection(
    records: Sequence[CandidateEpisodeSelectionRecord],
    *,
    deduplicate: bool = True,
    unresolved_lower_r: float = -1.0,
    unresolved_upper_r: float = 1.0,
) -> dict[str, Any]:
    """Compute RQ1 common-replay selection lift D_sel and explicit denominators.

    Preserves voluntary abstention, unavailable, rejected, unfilled, censored,
    and unresolved counts separately. Returns ``d_sel=None`` when either resolved
    group is empty rather than fabricating zero.

    Args:
        records: Candidate episode selection records.
        deduplicate: Whether to deduplicate by first eligible decision per event.
        unresolved_lower_r: Lower bound for unresolved outcome sensitivity.
        unresolved_upper_r: Upper bound for unresolved outcome sensitivity.

    Returns:
        Summary dictionary of counts, D_sel, and sensitivity bounds.
    """
    dedup_records, collapsed = (
        deduplicate_first_eligible_episodes(records) if deduplicate else (tuple(records), 0)
    )

    def _summarize_group(items: Sequence[CandidateEpisodeSelectionRecord]) -> dict[str, Any]:
        """Summarize outcome counts and net R metrics for a group of candidate records.

        Args:
            items: Subset of candidate episode records.

        Returns:
            Dictionary of resolved/unfilled/censored/unresolved counts and R stats.
        """
        n_total = len(items)
        resolved = [
            float(item.net_r)
            for item in items
            if item.outcome_status == "filled_resolved" and item.net_r is not None
        ]
        n_resolved = len(resolved)
        n_unfilled = sum(item.outcome_status == "unfilled_expired" for item in items)
        n_censored = sum(
            item.outcome_status in ("censored_order_horizon", "censored_exit_horizon")
            for item in items
        )
        n_unresolved = sum(item.outcome_status == "unresolved_data" for item in items)
        mean_r = sum(resolved) / n_resolved if n_resolved > 0 else None
        win_rate = (sum(val > 0.0 for val in resolved) / n_resolved) if n_resolved > 0 else None
        return {
            "n_total": n_total,
            "n_resolved": n_resolved,
            "n_unfilled": n_unfilled,
            "n_censored": n_censored,
            "n_unresolved_data": n_unresolved,
            "mean_net_r": mean_r,
            "win_rate": win_rate,
        }

    selected = [rec for rec in dedup_records if rec.disposition == "selected"]
    skipped = [rec for rec in dedup_records if rec.disposition == "skipped_voluntary"]
    unavailable = [rec for rec in dedup_records if rec.disposition == "unavailable"]
    rejected = [rec for rec in dedup_records if rec.disposition == "rejected"]
    eligible = selected + skipped

    sel_stats = _summarize_group(selected)
    skip_stats = _summarize_group(skipped)
    all_stats = _summarize_group(eligible)

    mean_sel = sel_stats["mean_net_r"]
    mean_skip = skip_stats["mean_net_r"]
    d_sel = (mean_sel - mean_skip) if (mean_sel is not None and mean_skip is not None) else None

    # Sensitivity bounds when unresolved/censored episodes take adverse vs favorable outcomes.
    sel_resolved_sum = sum(
        float(rec.net_r)
        for rec in selected
        if rec.outcome_status == "filled_resolved" and rec.net_r is not None
    )
    skip_resolved_sum = sum(
        float(rec.net_r)
        for rec in skipped
        if rec.outcome_status == "filled_resolved" and rec.net_r is not None
    )
    sel_missing = sel_stats["n_censored"] + sel_stats["n_unresolved_data"]
    skip_missing = skip_stats["n_censored"] + skip_stats["n_unresolved_data"]
    sel_denom = sel_stats["n_resolved"] + sel_missing
    skip_denom = skip_stats["n_resolved"] + skip_missing
    if sel_denom > 0 and skip_denom > 0:
        d_sel_worst = (sel_resolved_sum + sel_missing * unresolved_lower_r) / sel_denom - (
            skip_resolved_sum + skip_missing * unresolved_upper_r
        ) / skip_denom
        d_sel_best = (sel_resolved_sum + sel_missing * unresolved_upper_r) / sel_denom - (
            skip_resolved_sum + skip_missing * unresolved_lower_r
        ) / skip_denom
    else:
        d_sel_worst = None
        d_sel_best = None

    return {
        "n_input_records": len(records),
        "n_dedup_episodes": len(dedup_records),
        "n_collapsed_reactivations": collapsed,
        "n_eligible": len(eligible),
        "n_unavailable": len(unavailable),
        "n_rejected": len(rejected),
        "selection_rate": (len(selected) / len(eligible)) if eligible else None,
        "selected": sel_stats,
        "skipped_voluntary": skip_stats,
        "all_eligible": all_stats,
        "d_sel": d_sel,
        "d_sel_defined": d_sel is not None,
        "d_sel_sensitivity_bounds": {
            "worst_case": d_sel_worst,
            "best_case": d_sel_best,
            "unresolved_lower_r": unresolved_lower_r,
            "unresolved_upper_r": unresolved_upper_r,
        },
    }


def summarize_common_replay_by_stratum(
    records: Sequence[CandidateEpisodeSelectionRecord],
    *,
    deduplicate: bool = True,
) -> list[dict[str, Any]]:
    """Compute RQ1 common-replay selection metrics stratified by setup family and timeframe.

    Args:
        records: Candidate episode selection records.
        deduplicate: Whether to deduplicate by first eligible decision per event.

    Returns:
        List of per-stratum summary dictionaries.
    """
    dedup_records, _ = (
        deduplicate_first_eligible_episodes(records) if deduplicate else (tuple(records), 0)
    )
    strata: dict[tuple[str, str], list[CandidateEpisodeSelectionRecord]] = defaultdict(list)
    for rec in dedup_records:
        strata[(rec.setup_family, rec.source_timeframe)].append(rec)
    rows: list[dict[str, Any]] = []
    for (family, tf), items in sorted(strata.items()):
        summary = summarize_common_replay_selection(items, deduplicate=False)
        rows.append(
            {
                "setup_family": family,
                "source_timeframe": tf,
                **summary,
            }
        )
    return rows


def policy_selection_records(
    pool: Sequence[Mapping[str, Any]],
    chosen: Sequence[Mapping[str, Any]],
    *,
    symbol: str,
    max_lag_minutes: float = 5.0,
    timeframes: Collection[str] | None = None,
) -> tuple[list[CandidateEpisodeSelectionRecord], int]:
    """Mark which pooled candidates a policy chose, so it is scored on the common outcomes.

    A policy decides at a bar after a setup appears and while it stays eligible, so a chosen entry
    is matched to the latest pooled candidate of the same family, timeframe and direction whose
    decision minute is at or before the entry's decision minute and no more than
    ``max_lag_minutes`` earlier. Times are compared at minute resolution, because decisions are
    taken on completed one-minute bars while a pooled candidate's time carries the quote offset
    of its first fill. Pooled candidates that no entry matches are ``skipped_voluntary``. Each pooled
    candidate is selected at most once.

    Args:
        pool: Candidate rows with ``setup_family``, ``source_timeframe``, ``direction``,
            ``source_event_id``, ``decision_at``, ``outcome_status``, ``net_r`` and
            ``outcome_end_at``.
        chosen: Entries the policy took, with ``setup_family``, ``source_timeframe``,
            ``direction`` and ``decision_at``.
        symbol: Instrument name recorded on each record.
        max_lag_minutes: Longest time from a candidate's decision time to the policy's entry.
        timeframes: When given, only pooled candidates of these timeframes are eligible, for a
            policy whose menu does not contain the others.

    Returns:
        The selection records, and the number of chosen entries with no matching pooled candidate.
    """
    allowed = {tf.upper() for tf in timeframes} if timeframes is not None else None
    candidates: list[tuple[tuple[str, str, int], pd.Timestamp, int]] = []
    for index, row in enumerate(pool):
        timeframe = str(row["source_timeframe"]).upper()
        if allowed is not None and timeframe not in allowed:
            continue
        key = (str(row["setup_family"]), timeframe, int(row["direction"]))
        candidates.append(
            (key, _timestamp_ns(str(row["decision_at"]), "decision_at").floor("min"), index)
        )
    by_key: dict[tuple[str, str, int], list[tuple[pd.Timestamp, int]]] = defaultdict(list)
    for key, when, index in sorted(candidates, key=lambda item: item[1]):
        by_key[key].append((when, index))
    selected: set[int] = set()
    unmatched = 0
    lag = pd.Timedelta(minutes=max_lag_minutes)
    for row in chosen:
        key = (
            str(row["setup_family"]),
            str(row["source_timeframe"]).upper(),
            int(row["direction"]),
        )
        decided = _timestamp_ns(str(row["decision_at"]), "decision_at").floor("min")
        match = next(
            (
                index
                for when, index in reversed(by_key.get(key, []))
                if when <= decided and decided - when <= lag and index not in selected
            ),
            None,
        )
        if match is None:
            unmatched += 1
        else:
            selected.add(match)
    records: list[CandidateEpisodeSelectionRecord] = []
    for _, _, index in candidates:
        row = pool[index]
        status: Any = str(row["outcome_status"])
        net_r = row.get("net_r")
        records.append(
            CandidateEpisodeSelectionRecord(
                symbol=symbol,
                setup_family=str(row["setup_family"]),
                direction=int(row["direction"]),
                source_timeframe=str(row["source_timeframe"]).upper(),
                source_event_id=str(row["source_event_id"]),
                decision_timestamp=str(row["decision_at"]),
                disposition="selected" if index in selected else "skipped_voluntary",
                outcome_status=status,
                net_r=float(net_r) if status == "filled_resolved" and net_r is not None else None,
                outcome_end_at=str(row["outcome_end_at"])
                if pd.notna(row.get("outcome_end_at"))
                else None,
            )
        )
    return records, unmatched


__all__ = [
    "CONDITIONAL_OUTCOME_SCHEMA_VERSION",
    "CandidateConditionalOutcome",
    "CandidateOutcomeHorizonMapping",
    "CandidateBinaryLabel",
    "CandidateEpisodeSelectionRecord",
    "CandidateLabelSplit",
    "SelectionDisposition",
    "candidate_interval_uniqueness_weights",
    "candidate_supervised_label",
    "deduplicate_first_eligible_episodes",
    "policy_selection_records",
    "partition_candidate_labels",
    "summarize_common_replay_by_stratum",
    "summarize_common_replay_selection",
    "OutcomeStatus",
    "match_entries_to_candidates",
]
