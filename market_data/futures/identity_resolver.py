"""Resolve futures feature identities from causal calendar and roll evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from market_data.futures.calendar import ResolvedVenueSession, VenueCalendar
from market_data.futures.rollover import (
    CalendarRollRule,
    CompletedSessionVolume,
    FuturesFeatureIdentity,
    RollContractEvidence,
    RollDecision,
    RollOpportunityCompletenessWitness,
    RollOverlap,
    contract_mapping_content_sha256,
    decide_calendar_roll,
    roll_ledger_content_sha256,
    roll_opportunity_witness_set_sha256,
)
from market_data.futures.specs import InstrumentMaster
from market_data.partitioned_bars import ResolvedDataset, SessionCoverageReceipt


@dataclass(frozen=True, slots=True)
class CalendarRollEvidence:
    """Inputs needed to reproduce one as-of calendar roll decision."""

    decision: RollDecision
    volume_evidence: tuple[CompletedSessionVolume, ...] = ()
    expected_volume_session_dates: tuple[str, ...] | None = None
    expected_opportunity_session_dates: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Freeze volume rows and validate any required-session list."""
        if not isinstance(self.decision, RollDecision):
            raise TypeError("decision must be a RollDecision")
        object.__setattr__(self, "volume_evidence", tuple(self.volume_evidence))
        if not all(isinstance(row, CompletedSessionVolume) for row in self.volume_evidence):
            raise TypeError("volume_evidence must contain CompletedSessionVolume values")
        if self.expected_volume_session_dates is not None:
            object.__setattr__(
                self, "expected_volume_session_dates", tuple(self.expected_volume_session_dates)
            )
            if not all(isinstance(day, str) for day in self.expected_volume_session_dates):
                raise TypeError("expected volume session dates must be strings")
        if self.expected_opportunity_session_dates is not None:
            object.__setattr__(
                self,
                "expected_opportunity_session_dates",
                tuple(self.expected_opportunity_session_dates),
            )
            if not all(isinstance(day, str) for day in self.expected_opportunity_session_dates):
                raise TypeError("expected opportunity session dates must be strings")


def resolve_futures_source_state(
    *,
    venue_calendar: VenueCalendar,
    instrument_master: InstrumentMaster,
    input_timestamp_ns: int,
    knowledge_cutoff_ns: int,
    session_date: str,
    mapping_start_ns: int,
    initial_contract: RollContractEvidence,
    contract_evidence: Sequence[RollContractEvidence],
    roll_rule: CalendarRollRule,
    roll_evidence: Sequence[CalendarRollEvidence],
    overlaps: Sequence[RollOverlap],
    coverage_dataset: ResolvedDataset | None = None,
) -> tuple[FuturesFeatureIdentity, tuple[RollOpportunityCompletenessWitness, ...]]:
    """Resolve feature identity and roll-opportunity witnesses from causal evidence.

    The resolver selects as-of sources and replays every declared roll decision.

    Args:
        venue_calendar: Published calendar revisions.
        instrument_master: Effective-dated instrument definitions.
        input_timestamp_ns: Timestamp being identified.
        knowledge_cutoff_ns: Latest allowed source-publication time.
        session_date: Expected venue trading date.
        mapping_start_ns: Initial mapping activation time.
        initial_contract: Initial contract publication evidence.
        contract_evidence: Published definitions used to reproduce rolls.
        roll_rule: Explicit roll trigger and delivery buffer.
        roll_evidence: Ordered inputs used to reproduce each decision.
        overlaps: One exact pre-decision observation pair for each selected roll.
        coverage_dataset: Verified roll-ledger dataset with manifest-bound session coverage.

    Returns:
        Composite feature identity and the ordered witness for each resolved roll.

    Raises:
        KeyError: If an as-of calendar or instrument revision is unavailable.
        ValueError: If session, timing, roll, or overlap evidence is invalid.
    """
    _validate_input_types(
        venue_calendar=venue_calendar,
        instrument_master=instrument_master,
        initial_contract=initial_contract,
        contract_evidence=contract_evidence,
        roll_rule=roll_rule,
        roll_evidence=roll_evidence,
        overlaps=overlaps,
        coverage_dataset=coverage_dataset,
    )
    resolved_session, decisions, receipt = _resolve_evidence(
        venue_calendar=venue_calendar,
        instrument_master=instrument_master,
        input_timestamp_ns=input_timestamp_ns,
        knowledge_cutoff_ns=knowledge_cutoff_ns,
        session_date=session_date,
        mapping_start_ns=mapping_start_ns,
        initial_contract=initial_contract,
        contract_evidence=contract_evidence,
        roll_rule=roll_rule,
        roll_evidence=roll_evidence,
        overlaps=overlaps,
        coverage_dataset=coverage_dataset,
    )
    witnesses = _build_roll_opportunity_witnesses(
        venue_calendar=venue_calendar,
        roll_evidence=roll_evidence,
        decisions=decisions,
        receipt=receipt,
        coverage_dataset=coverage_dataset,
    )
    if any(witness.status != "complete" for witness in witnesses):
        raise ValueError("roll-opportunity completeness witness is incomplete or unknown")
    identity = _build_identity(
        initial_contract=initial_contract,
        mapping_start_ns=mapping_start_ns,
        decisions=decisions,
        overlaps=overlaps,
        roll_rule=roll_rule,
        resolved_session=resolved_session,
        roll_opportunity_witness_sha256=roll_opportunity_witness_set_sha256(witnesses),
    )
    return identity, witnesses


def resolve_futures_feature_identity(
    *,
    venue_calendar: VenueCalendar,
    instrument_master: InstrumentMaster,
    input_timestamp_ns: int,
    knowledge_cutoff_ns: int,
    session_date: str,
    mapping_start_ns: int,
    initial_contract: RollContractEvidence,
    contract_evidence: Sequence[RollContractEvidence],
    roll_rule: CalendarRollRule,
    roll_evidence: Sequence[CalendarRollEvidence],
    overlaps: Sequence[RollOverlap],
    coverage_dataset: ResolvedDataset | None = None,
) -> FuturesFeatureIdentity:
    """Resolve the contract and roll identity for one futures feature input.

    The result binds the as-of venue session, effective contract mapping, applied
    roll evidence, overlap prices, and roll-opportunity completeness witness.
    The witness proves structural row coverage; it does not authenticate the
    provider or upgrade the source provenance from ``unknown``.

    Args:
        venue_calendar: Versioned venue calendar used to resolve session boundaries.
        instrument_master: Effective-dated futures contract definitions for the venue.
        input_timestamp_ns: Input row event time in UTC nanoseconds.
        knowledge_cutoff_ns: Latest source-availability time allowed, in UTC nanoseconds.
        session_date: Venue session date associated with the input row, in ISO format.
        mapping_start_ns: UTC nanosecond time when the initial contract mapping became active.
        initial_contract: Evidence for the contract active at ``mapping_start_ns``.
        contract_evidence: Effective-dated contract records used to replay roll decisions.
        roll_rule: Frozen calendar rule used to select each roll decision.
        roll_evidence: Ordered source evidence for the roll decisions in the mapping.
        overlaps: Exact old/new contract price observations for applied rolls.
        coverage_dataset: Manifest-verified roll-ledger dataset needed to prove expected
            session coverage. Missing coverage fails closed during witness construction.

    Returns:
        The immutable futures feature identity with the witness-set digest bound into it.

    Raises:
        TypeError: If an input does not implement its declared evidence contract.
        ValueError: If source timing, contract mapping, overlap evidence, or witnessed
            roll-session coverage is invalid or incomplete.
    """
    identity, _ = resolve_futures_source_state(
        venue_calendar=venue_calendar,
        instrument_master=instrument_master,
        input_timestamp_ns=input_timestamp_ns,
        knowledge_cutoff_ns=knowledge_cutoff_ns,
        session_date=session_date,
        mapping_start_ns=mapping_start_ns,
        initial_contract=initial_contract,
        contract_evidence=contract_evidence,
        roll_rule=roll_rule,
        roll_evidence=roll_evidence,
        overlaps=overlaps,
        coverage_dataset=coverage_dataset,
    )
    return identity


def _validate_input_types(
    *,
    venue_calendar: VenueCalendar,
    instrument_master: InstrumentMaster,
    initial_contract: RollContractEvidence,
    contract_evidence: Sequence[RollContractEvidence],
    roll_rule: CalendarRollRule,
    roll_evidence: Sequence[CalendarRollEvidence],
    overlaps: Sequence[RollOverlap],
    coverage_dataset: ResolvedDataset | None,
) -> None:
    """Reject values that do not implement the explicit evidence contract.

    Args:
        venue_calendar: Published venue calendar to use for session resolution.
        instrument_master: Effective-dated futures instrument definitions.
        initial_contract: Published contract active at mapping start.
        contract_evidence: Published definitions available to roll replay.
        roll_rule: Calendar roll policy applied to each decision.
        roll_evidence: Ordered roll decisions and their source inputs.
        overlaps: Price observations required for each applied roll.
        coverage_dataset: Optional resolved dataset; if present, must be a verified roll ledger.
    """
    if not isinstance(venue_calendar, VenueCalendar):
        raise TypeError("venue_calendar must be a VenueCalendar")
    if not isinstance(instrument_master, InstrumentMaster):
        raise TypeError("instrument_master must be an InstrumentMaster")
    if not isinstance(initial_contract, RollContractEvidence):
        raise TypeError("initial_contract must be RollContractEvidence")
    if not isinstance(roll_rule, CalendarRollRule):
        raise TypeError("roll_rule must be a CalendarRollRule")
    if not all(isinstance(item, RollContractEvidence) for item in contract_evidence):
        raise TypeError("contract_evidence must contain RollContractEvidence values")
    if not all(isinstance(item, CalendarRollEvidence) for item in roll_evidence):
        raise TypeError("roll_evidence must contain CalendarRollEvidence values")
    if not all(isinstance(item, RollOverlap) for item in overlaps):
        raise TypeError("overlaps must contain RollOverlap values")
    if coverage_dataset is not None and not isinstance(coverage_dataset, ResolvedDataset):
        raise TypeError("coverage_dataset must be a ResolvedDataset")


def _resolve_evidence(
    *,
    venue_calendar: VenueCalendar,
    instrument_master: InstrumentMaster,
    input_timestamp_ns: int,
    knowledge_cutoff_ns: int,
    session_date: str,
    mapping_start_ns: int,
    initial_contract: RollContractEvidence,
    contract_evidence: Sequence[RollContractEvidence],
    roll_rule: CalendarRollRule,
    roll_evidence: Sequence[CalendarRollEvidence],
    overlaps: Sequence[RollOverlap],
    coverage_dataset: ResolvedDataset | None,
) -> tuple[ResolvedVenueSession, list[RollDecision], SessionCoverageReceipt]:
    """Resolve and validate every as-of source row before identity hashing.

    Args:
        venue_calendar: Published venue calendar revisions.
        instrument_master: Effective-dated contract definitions.
        input_timestamp_ns: Input time being identified, in Unix nanoseconds.
        knowledge_cutoff_ns: Latest source-publication time allowed, in Unix nanoseconds.
        session_date: Expected venue session date in ISO format.
        mapping_start_ns: Contract mapping activation time, in Unix nanoseconds.
        initial_contract: Contract publication evidence active at mapping start.
        contract_evidence: Published definitions used to replay roll decisions.
        roll_rule: Explicit calendar roll policy.
        roll_evidence: Ordered decision evidence to replay.
        overlaps: Pre-decision price pairs for applied rolls.
        coverage_dataset: Verified roll-ledger data used to prove complete session coverage.

    Returns:
        The resolved session and ordered replayed roll decisions.
    """
    resolved_session = _resolve_session(
        venue_calendar,
        input_timestamp_ns=input_timestamp_ns,
        knowledge_cutoff_ns=knowledge_cutoff_ns,
        session_date=session_date,
        mapping_start_ns=mapping_start_ns,
    )
    _validate_initial_contract(
        instrument_master,
        initial_contract=initial_contract,
        contract_evidence=contract_evidence,
        mapping_start_ns=mapping_start_ns,
        calendar_id=resolved_session.revision.calendar_id,
    )
    decisions = _replay_rolls(
        venue_calendar,
        instrument_master,
        roll_rule=roll_rule,
        initial_contract=initial_contract,
        contract_evidence=contract_evidence,
        roll_evidence=roll_evidence,
        mapping_start_ns=mapping_start_ns,
        input_timestamp_ns=input_timestamp_ns,
        knowledge_cutoff_ns=knowledge_cutoff_ns,
    )
    _validate_overlaps(decisions, overlaps)
    receipt = _require_roll_coverage(
        venue_calendar,
        coverage_dataset,
        mapping_start_ns=mapping_start_ns,
        session_date=session_date,
        knowledge_cutoff_ns=knowledge_cutoff_ns,
    )
    return resolved_session, decisions, receipt


def _require_roll_coverage(
    calendar: VenueCalendar,
    dataset: ResolvedDataset | None,
    *,
    mapping_start_ns: int,
    session_date: str,
    knowledge_cutoff_ns: int,
) -> SessionCoverageReceipt:
    """Require manifest-bound observed coverage for each open session in the roll window.

    Args:
        calendar: As-of venue calendar used to enumerate open sessions.
        dataset: Resolved roll-ledger dataset carrying a verified coverage receipt.
        mapping_start_ns: Start of the contract mapping interval in Unix nanoseconds.
        session_date: End date of the decision window in ISO format.
        knowledge_cutoff_ns: Latest source-publication time allowed, in Unix nanoseconds.

    Returns:
        ``None`` when the receipt covers the complete window.

    Raises:
        ValueError: If the receipt binding, observed-session coverage, or calendar revision is invalid.
    """
    from datetime import date, timedelta

    if dataset is None or dataset.session_coverage is None:
        raise ValueError("verified roll-ledger session coverage receipt is required")
    if dataset.event_kind != "futures_roll_ledger":
        raise ValueError("coverage receipt dataset is not a roll-ledger dataset")
    receipt = dataset.session_coverage
    from market_data.partitioned_bars import resolve_dataset

    verified = resolve_dataset(dataset.root)
    if verified.identity != dataset.identity or verified.session_coverage != receipt:
        raise ValueError("coverage receipt is not bound to the verified manifest")
    start = date.fromisoformat(
        calendar.session_for_timestamp_date(
            mapping_start_ns, knowledge_cutoff_ns
        ).session.session_date
    )
    end = date.fromisoformat(session_date)
    if (
        date.fromisoformat(receipt.requested_start_date) > start
        or date.fromisoformat(receipt.requested_end_date_exclusive) <= end
    ):
        raise ValueError("coverage receipt does not span the roll decision window")
    if receipt.calendar_id != calendar.calendar_id:
        raise ValueError("coverage receipt calendar identity differs")
    expected: list[str] = []
    day = start
    while day <= end:
        resolved = calendar.resolve_session(day.isoformat(), knowledge_cutoff_ns)
        if resolved.session.open_ns is not None:
            expected.append(day.isoformat())
        day += timedelta(days=1)
    supplied = dict(receipt.session_status)
    if any(supplied.get(day) != "observed" for day in expected):
        raise ValueError("roll-ledger coverage has a missing or gap session")
    revisions = {
        calendar.resolve_session(day, knowledge_cutoff_ns).revision.content_sha256
        for day in expected
    }
    if len(revisions) != 1 or receipt.calendar_revision_sha256 not in revisions:
        raise ValueError("coverage receipt calendar revision identity differs")
    return receipt


def _build_roll_opportunity_witnesses(
    *,
    venue_calendar: VenueCalendar,
    roll_evidence: Sequence[CalendarRollEvidence],
    decisions: Sequence[RollDecision],
    receipt: SessionCoverageReceipt,
    coverage_dataset: ResolvedDataset | None,
) -> tuple[RollOpportunityCompletenessWitness, ...]:
    """Bind complete paired session rows to each replayed decision and calendar window.

    Select the latest causal old/new contract volume row for every expected open
    session. A row is eligible only when its session close matches the as-of
    calendar and its availability time is no later than the roll decision.

    Args:
        venue_calendar: As-of calendar used to verify every expected session close.
        roll_evidence: Ordered evidence records carrying expected dates and volume rows.
        decisions: Replayed decisions paired positionally with ``roll_evidence``.
        receipt: Manifest-bound receipt listing observed roll-ledger sessions.
        coverage_dataset: Resolved roll-ledger dataset whose manifest identity is stored
            in every witness.

    Returns:
        One completeness witness per replayed decision, in decision order.

    Raises:
        ValueError: If decision counts differ, the dataset is missing, expected dates are
            invalid, coverage is incomplete, or conflicting causal rows are present.
    """
    if len(roll_evidence) != len(decisions):
        raise ValueError("roll evidence and replayed decision counts differ")
    if coverage_dataset is None:
        raise ValueError("verified roll-ledger dataset is required for opportunity witness")
    witnesses: list[RollOpportunityCompletenessWitness] = []
    for evidence, decision in zip(roll_evidence, decisions, strict=True):
        expected = evidence.expected_opportunity_session_dates
        if expected is not None:
            ordered = tuple(expected)
            if ordered != tuple(sorted(set(ordered))) or not ordered:
                raise ValueError("expected opportunity sessions must be sorted and unique")
            cursor = date.fromisoformat(ordered[0])
            end = date.fromisoformat(ordered[-1])
            open_dates: list[str] = []
            sessions = {}
            while cursor <= end:
                day = cursor.isoformat()
                resolved = venue_calendar.resolve_session(day, decision.decision_ns)
                sessions[day] = resolved
                if resolved.session.open_ns is not None:
                    open_dates.append(day)
                cursor += timedelta(days=1)
            if tuple(open_dates) != ordered:
                raise ValueError(
                    "expected opportunity dates omit or include a closed venue session"
                )
            status_by_date = dict(receipt.session_status)
            if any(status_by_date.get(day) != "observed" for day in ordered):
                raise ValueError("roll-ledger receipt has a missing expected opportunity session")
            latest: dict[tuple[str, str], CompletedSessionVolume] = {}
            expected_pair = {decision.old_id, decision.new_id}
            for row in evidence.volume_evidence:
                if (
                    row.instrument_id not in expected_pair
                    or row.session_date not in ordered
                    or row.available_at_ns > decision.decision_ns
                ):
                    continue
                resolved = sessions[row.session_date]
                if row.session_close_ns != resolved.session.close_ns:
                    raise ValueError("opportunity row close differs from as-of calendar session")
                key = (row.instrument_id, row.session_date)
                previous = latest.get(key)
                if previous is None or row.available_at_ns > previous.available_at_ns:
                    latest[key] = row
                elif row.available_at_ns == previous.available_at_ns and row != previous:
                    raise ValueError("conflicting opportunity rows share an availability time")
            selected = tuple(
                latest[key]
                for day in ordered
                for instrument in (decision.old_id, decision.new_id)
                if (key := (instrument, day)) in latest
            )
            calendar_revisions = {sessions[day].revision.content_sha256 for day in ordered}
            if len(calendar_revisions) != 1:
                raise ValueError("roll-opportunity window spans multiple calendar revisions")
            calendar_revision_sha256 = next(iter(calendar_revisions))
        else:
            selected = ()
            calendar_revision_sha256 = receipt.calendar_revision_sha256
        witnesses.append(
            RollOpportunityCompletenessWitness(
                decision=decision,
                expected_session_dates=expected,
                volume_rows=selected,
                calendar_id=receipt.calendar_id,
                calendar_revision_sha256=calendar_revision_sha256,
                roll_ledger_manifest_sha256=coverage_dataset.identity,
                coverage_receipt_sha256=str(receipt.to_metadata()["receipt_sha256"]),
                source_scope=receipt.source_scope,
            )
        )
    return tuple(witnesses)


def _build_identity(
    *,
    initial_contract: RollContractEvidence,
    mapping_start_ns: int,
    decisions: Sequence[RollDecision],
    overlaps: Sequence[RollOverlap],
    roll_rule: CalendarRollRule,
    resolved_session: ResolvedVenueSession,
    roll_opportunity_witness_sha256: str,
) -> FuturesFeatureIdentity:
    """Hash the validated mapping and overlap evidence into one identity.

    Args:
        initial_contract: Published contract active at mapping start.
        mapping_start_ns: Contract mapping activation time, in Unix nanoseconds.
        decisions: Replayed calendar roll decisions in mapping order.
        overlaps: Validated overlap observations for those decisions.
        roll_rule: Roll policy whose content is part of the identity.
        resolved_session: Calendar session and revision selected for the input.
        roll_opportunity_witness_sha256: Digest of complete paired session coverage.

    Returns:
        Composite identity of the mapping, calendar revision, roll rule, and ledger.
    """
    mapping_sha256 = contract_mapping_content_sha256(
        initial_contract.spec.instrument_id,
        mapping_start_ns,
        initial_contract.source_snapshot_sha256,
        decisions,
    )
    ledger_sha256 = roll_ledger_content_sha256(decisions, overlaps)
    return FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256=mapping_sha256,
        resolved_session=resolved_session,
        roll_rule=roll_rule,
        roll_ledger_sha256=ledger_sha256,
        roll_opportunity_witness_sha256=roll_opportunity_witness_sha256,
    )


def _resolve_session(
    venue_calendar: VenueCalendar,
    *,
    input_timestamp_ns: int,
    knowledge_cutoff_ns: int,
    session_date: str,
    mapping_start_ns: int,
) -> ResolvedVenueSession:
    """Resolve one open session and validate its causal cutoff.

    Args:
        venue_calendar: Published calendar revisions to resolve against.
        input_timestamp_ns: Input time being identified, in Unix nanoseconds.
        knowledge_cutoff_ns: Latest calendar publication time allowed, in Unix nanoseconds.
        session_date: Expected venue session date in ISO format.
        mapping_start_ns: Contract mapping activation time, in Unix nanoseconds.

    Returns:
        The matching session together with the calendar revision known by the cutoff.
    """
    if knowledge_cutoff_ns > input_timestamp_ns:
        raise ValueError("knowledge cutoff cannot follow the input timestamp")
    if mapping_start_ns > knowledge_cutoff_ns:
        raise ValueError("knowledge cutoff cannot precede contract mapping start")
    if mapping_start_ns > input_timestamp_ns:
        raise ValueError("contract mapping cannot start after the input timestamp")
    resolved = venue_calendar.resolve_timestamp(input_timestamp_ns, knowledge_cutoff_ns)
    if resolved.session.session_date != session_date:
        raise ValueError("resolved venue session does not match the requested session date")
    return resolved


def _validate_initial_contract(
    instrument_master: InstrumentMaster,
    *,
    initial_contract: RollContractEvidence,
    contract_evidence: Sequence[RollContractEvidence],
    mapping_start_ns: int,
    calendar_id: str,
) -> None:
    """Require initial contract provenance to match the effective master row.

    Args:
        instrument_master: Effective-dated instrument definitions.
        initial_contract: Published initial contract evidence to validate.
        contract_evidence: Evidence set that must contain the initial contract.
        mapping_start_ns: Mapping activation time, in Unix nanoseconds.
        calendar_id: Calendar identity required by the selected session.
    """
    if initial_contract.spec.session_calendar_id != calendar_id:
        raise ValueError("initial contract and resolved calendar have different identities")
    if initial_contract.published_at_ns > mapping_start_ns:
        raise ValueError("initial contract evidence was not published by mapping start")
    effective_initial = instrument_master.resolve(
        initial_contract.spec.instrument_id, mapping_start_ns
    )
    if effective_initial != initial_contract.spec:
        raise ValueError("initial contract evidence differs from the effective instrument master")
    if initial_contract not in contract_evidence:
        raise ValueError("initial contract evidence is absent from the roll evidence set")


def _replay_rolls(
    venue_calendar: VenueCalendar,
    instrument_master: InstrumentMaster,
    *,
    roll_rule: CalendarRollRule,
    initial_contract: RollContractEvidence,
    contract_evidence: Sequence[RollContractEvidence],
    roll_evidence: Sequence[CalendarRollEvidence],
    mapping_start_ns: int,
    input_timestamp_ns: int,
    knowledge_cutoff_ns: int,
) -> list[RollDecision]:
    """Recompute ordered roll decisions from their published inputs.

    Args:
        venue_calendar: Calendar used to validate roll decision sessions.
        instrument_master: Effective-dated definitions for old and new contracts.
        roll_rule: Policy that each supplied decision must follow.
        initial_contract: Contract active before the first supplied roll.
        contract_evidence: Published definitions available for replay.
        roll_evidence: Ordered decisions and evidence used to reproduce them.
        mapping_start_ns: Mapping activation time, in Unix nanoseconds.
        input_timestamp_ns: Identified input time, in Unix nanoseconds.
        knowledge_cutoff_ns: Latest allowed publication time, in Unix nanoseconds.

    Returns:
        Reproduced roll decisions in the same order as ``roll_evidence``.
    """
    decisions: list[RollDecision] = []
    active_id = initial_contract.spec.instrument_id
    previous_effective_ns = mapping_start_ns
    for item in roll_evidence:
        decision = item.decision
        if decision.decision_ns < previous_effective_ns:
            raise ValueError("each roll decision must follow the prior mapping activation")
        if decision.decision_ns > knowledge_cutoff_ns or decision.effective_ns > input_timestamp_ns:
            raise ValueError("roll decision is not available for the identified input timestamp")
        if decision.old_id != active_id or decision.rule_id != roll_rule.rule_id:
            raise ValueError("roll decisions do not continue the selected contract mapping")
        reproduced = decide_calendar_roll(
            instrument_master,
            active_id,
            contract_evidence,
            decision.decision_ns,
            decision.effective_ns,
            roll_rule,
            volume_evidence=item.volume_evidence,
            expected_volume_session_dates=item.expected_volume_session_dates,
            venue_calendar=venue_calendar,
        )
        if reproduced != decision:
            raise ValueError("roll decision does not match its published source evidence")
        decisions.append(decision)
        active_id = decision.new_id
        previous_effective_ns = decision.effective_ns
    return decisions


def _validate_overlaps(decisions: Sequence[RollDecision], overlaps: Sequence[RollOverlap]) -> None:
    """Require one unique, pre-decision overlap per selected contract roll.

    Args:
        decisions: Replayed contract transitions requiring overlap observations.
        overlaps: Supplied old/new price observations to validate against transitions.
    """
    decision_by_pair = {(item.old_id, item.new_id): item for item in decisions}
    overlap_pairs = [(item.old_id, item.new_id) for item in overlaps]
    if len(set(overlap_pairs)) != len(overlap_pairs) or set(overlap_pairs) != set(decision_by_pair):
        raise ValueError("each applied roll requires one unique overlap record")
    for overlap in overlaps:
        decision = decision_by_pair[(overlap.old_id, overlap.new_id)]
        if max(overlap.old_available_at_ns, overlap.new_available_at_ns) > decision.decision_ns:
            raise ValueError("roll overlap evidence was not available by the roll decision")


__all__ = [
    "CalendarRollEvidence",
    "resolve_futures_feature_identity",
    "resolve_futures_source_state",
]
