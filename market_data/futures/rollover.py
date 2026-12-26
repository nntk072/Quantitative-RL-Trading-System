"""Causal futures roll decisions and forward-linked feature prices."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Final

from market_data.futures.calendar import ResolvedVenueSession, VenueCalendar, VenueSession
from market_data.futures.specs import InstrumentMaster, InstrumentSpec

_I64_MAX: Final = 2**63 - 1


@dataclass(frozen=True, slots=True)
class RollContractEvidence:
    """An instrument definition and the source publication that made it knowable."""

    spec: InstrumentSpec
    published_at_ns: int
    source_snapshot_sha256: str

    def __post_init__(self) -> None:
        """Validate publication time and source snapshot identity.

        Raises:
            ValueError: If the publication time or source snapshot digest is invalid.
        """
        _validate_ns("published_at_ns", self.published_at_ns)
        _validate_sha256("source_snapshot_sha256", self.source_snapshot_sha256)


@dataclass(frozen=True, slots=True)
class VolumeCrossoverRule:
    """Optional threshold over a run of completed, paired trading sessions."""

    consecutive_sessions: int
    minimum_ratio: Fraction = Fraction(1, 1)

    def __post_init__(self) -> None:
        """Require a positive session count and an exact ratio of at least one.

        Raises:
            TypeError: If ``minimum_ratio`` is neither an integer nor a Fraction.
            ValueError: If the session count is not positive or the ratio is below one.
        """
        if type(self.consecutive_sessions) is not int or self.consecutive_sessions < 1:
            raise ValueError("consecutive_sessions must be a positive integer")
        if isinstance(self.minimum_ratio, int) and not isinstance(self.minimum_ratio, bool):
            object.__setattr__(self, "minimum_ratio", Fraction(self.minimum_ratio))
        elif not isinstance(self.minimum_ratio, Fraction):
            raise TypeError("minimum_ratio must be an exact Fraction or integer")
        if self.minimum_ratio < 1:
            raise ValueError("minimum_ratio must be at least one")


@dataclass(frozen=True, slots=True)
class CalendarRollRule:
    """Deterministic product rule with a mandatory delivery-risk buffer."""

    rule_id: str
    decision_lead_ns: int
    delivery_buffer_ns: int
    volume_crossover: VolumeCrossoverRule | None = None

    def __post_init__(self) -> None:
        """Validate the canonical rule ID and nanosecond lead and buffer.

        Raises:
            ValueError: If the rule ID or timestamp values are invalid, or the decision
                lead does not exceed the delivery-risk buffer.
        """
        if not self.rule_id or self.rule_id.strip() != self.rule_id:
            raise ValueError("rule_id must be a non-empty canonical string")
        _validate_ns("decision_lead_ns", self.decision_lead_ns)
        _validate_ns("delivery_buffer_ns", self.delivery_buffer_ns)
        if self.decision_lead_ns <= self.delivery_buffer_ns:
            raise ValueError("decision lead must exceed the delivery-risk buffer")

    @property
    def content_sha256(self) -> str:
        """Return the content identity of all roll-trigger settings.

        Returns:
            Lowercase SHA-256 digest of the rule ID, timing settings, and optional
            exact volume-crossover threshold.
        """
        payload = {
            "rule_id": self.rule_id,
            "decision_lead_ns": self.decision_lead_ns,
            "delivery_buffer_ns": self.delivery_buffer_ns,
            "volume_crossover": (
                None
                if self.volume_crossover is None
                else {
                    "consecutive_sessions": self.volume_crossover.consecutive_sessions,
                    "minimum_ratio": [
                        self.volume_crossover.minimum_ratio.numerator,
                        self.volume_crossover.minimum_ratio.denominator,
                    ],
                }
            ),
        }
        return _canonical_sha256(payload)


@dataclass(frozen=True, slots=True)
class FuturesFeatureIdentity:
    """Mapping, selected calendar revision, roll rule, and ledger identity for futures features."""

    contract_mapping_sha256: str
    calendar_revision_sha256: str
    roll_rule_id: str
    roll_rule_sha256: str
    roll_ledger_sha256: str
    roll_opportunity_witness_sha256: str | None = None

    @classmethod
    def from_resolved_session(
        cls,
        *,
        contract_mapping_sha256: str,
        resolved_session: ResolvedVenueSession,
        roll_rule: CalendarRollRule,
        roll_ledger_sha256: str,
        roll_opportunity_witness_sha256: str | None = None,
    ) -> FuturesFeatureIdentity:
        """Build identity from the exact published calendar revision used by a futures input.

        Args:
            contract_mapping_sha256: Digest of the effective contract mapping.
            resolved_session: Session and publication-aware revision selected for the input.
            roll_rule: Roll policy used to create the linked feature prices.
            roll_ledger_sha256: Digest of the resolved roll decisions and overlap evidence.
            roll_opportunity_witness_sha256: Optional digest of paired opportunity coverage.

        Returns:
            Identity covering the mapping, selected calendar revision, rule, and roll ledger.

        Raises:
            ValueError: If any supplied identity component is invalid.
        """
        return cls(
            contract_mapping_sha256=contract_mapping_sha256,
            calendar_revision_sha256=resolved_session.revision.content_sha256,
            roll_rule_id=roll_rule.rule_id,
            roll_rule_sha256=roll_rule.content_sha256,
            roll_ledger_sha256=roll_ledger_sha256,
            roll_opportunity_witness_sha256=roll_opportunity_witness_sha256,
        )

    def __post_init__(self) -> None:
        """Require lowercase SHA-256 identities and a canonical roll rule ID."""
        for field_name in (
            "contract_mapping_sha256",
            "calendar_revision_sha256",
            "roll_rule_sha256",
            "roll_ledger_sha256",
        ):
            value = getattr(self, field_name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
        if self.roll_opportunity_witness_sha256 is not None:
            _validate_sha256(
                "roll_opportunity_witness_sha256", self.roll_opportunity_witness_sha256
            )
        if not self.roll_rule_id or self.roll_rule_id.strip() != self.roll_rule_id:
            raise ValueError("roll_rule_id must be a non-empty canonical string")

    @property
    def content_sha256(self) -> str:
        """Return a stable hash of contract mapping, calendar, rule, and roll ledger.

        Returns:
            Lowercase SHA-256 digest of the canonical identity payload.
        """
        payload = {
            "contract_mapping_sha256": self.contract_mapping_sha256,
            "calendar_revision_sha256": self.calendar_revision_sha256,
            "roll_rule_id": self.roll_rule_id,
            "roll_rule_sha256": self.roll_rule_sha256,
            "roll_ledger_sha256": self.roll_ledger_sha256,
        }
        if self.roll_opportunity_witness_sha256 is not None:
            payload["roll_opportunity_witness_sha256"] = self.roll_opportunity_witness_sha256
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_metadata(self) -> dict[str, str]:
        """Return the component payload persisted with feature fit metadata.

        Returns:
            Mapping, selected calendar revision, rule, ledger, and composite SHA-256 values.
        """
        metadata = {
            "contract_mapping_sha256": self.contract_mapping_sha256,
            "calendar_revision_sha256": self.calendar_revision_sha256,
            "roll_rule_id": self.roll_rule_id,
            "roll_rule_sha256": self.roll_rule_sha256,
            "roll_ledger_sha256": self.roll_ledger_sha256,
            "content_sha256": self.content_sha256,
        }
        if self.roll_opportunity_witness_sha256 is not None:
            metadata["roll_opportunity_witness_sha256"] = self.roll_opportunity_witness_sha256
        return metadata


@dataclass(frozen=True, slots=True)
class RollDecision:
    """Auditable roll instruction whose evidence was available at decision time."""

    old_id: str
    new_id: str
    decision_ns: int
    effective_ns: int
    rule_id: str
    evidence_hash: str

    def __post_init__(self) -> None:
        """Require distinct contracts and a valid, non-reversed decision interval.

        Raises:
            ValueError: If contract IDs, timestamps, rule ID, or evidence digest are
                invalid, or the effective time precedes the decision.
        """
        if not self.old_id or not self.new_id or self.old_id == self.new_id:
            raise ValueError("roll decision must identify two different contracts")
        if not self.rule_id:
            raise ValueError("roll decision must identify its rule")
        _validate_ns("decision_ns", self.decision_ns)
        _validate_ns("effective_ns", self.effective_ns)
        if self.effective_ns < self.decision_ns:
            raise ValueError("roll effective time cannot precede its decision")
        _validate_sha256("evidence_hash", self.evidence_hash)


@dataclass(frozen=True, slots=True)
class CompletedSessionVolume:
    """One contract's executed volume after the session is complete and published."""

    instrument_id: str
    session_date: str
    session_close_ns: int
    available_at_ns: int
    volume: int
    source_sha256: str

    def __post_init__(self) -> None:
        """Validate session volume evidence and ensure it is available after close.

        Raises:
            ValueError: If the contract/date, timestamps, volume, or source digest is
                invalid, or the data is published before the session closes.
        """
        if not self.instrument_id or not self.session_date:
            raise ValueError("volume evidence must identify contract and session")
        try:
            parsed_date = date.fromisoformat(self.session_date)
        except ValueError as exc:
            raise ValueError("session_date must use YYYY-MM-DD") from exc
        if parsed_date.isoformat() != self.session_date:
            raise ValueError("session_date must use YYYY-MM-DD")
        _validate_ns("session_close_ns", self.session_close_ns)
        _validate_ns("available_at_ns", self.available_at_ns)
        if self.available_at_ns < self.session_close_ns:
            raise ValueError("session volume cannot be available before the session closes")
        if type(self.volume) is not int or self.volume < 0:
            raise ValueError("completed session volume must be a non-negative integer")
        _validate_sha256("source_sha256", self.source_sha256)


@dataclass(frozen=True, slots=True)
class RollOpportunityCompletenessWitness:
    """Versioned evidence of old/new contract rows for each expected roll session."""

    decision: RollDecision
    expected_session_dates: tuple[str, ...] | None
    volume_rows: tuple[CompletedSessionVolume, ...]
    calendar_id: str
    calendar_revision_sha256: str
    roll_ledger_manifest_sha256: str
    coverage_receipt_sha256: str
    source_scope: str
    schema_version: str = "roll-opportunity-completeness.v1"
    provenance: str = "unknown"

    def __post_init__(self) -> None:
        """Validate the decision window, source binding, and causal row availability."""
        if not isinstance(self.decision, RollDecision):
            raise TypeError("decision must be a RollDecision")
        if self.schema_version != "roll-opportunity-completeness.v1":
            raise ValueError("unsupported roll-opportunity witness schema version")
        if self.provenance != "unknown":
            raise ValueError("source provenance must remain unknown until authenticated")
        if not self.calendar_id or not self.source_scope:
            raise ValueError("calendar_id and source_scope are required")
        for field in (
            "calendar_revision_sha256",
            "roll_ledger_manifest_sha256",
            "coverage_receipt_sha256",
        ):
            _validate_sha256(field, getattr(self, field))
        rows = tuple(self.volume_rows)
        if not all(isinstance(row, CompletedSessionVolume) for row in rows):
            raise TypeError("volume_rows must contain CompletedSessionVolume values")
        object.__setattr__(self, "volume_rows", rows)
        if self.expected_session_dates is not None:
            dates = tuple(self.expected_session_dates)
            if not dates or dates != tuple(sorted(set(dates))):
                raise ValueError("expected session dates must be non-empty, sorted, and unique")
            object.__setattr__(self, "expected_session_dates", dates)
            if any(row.session_date not in dates for row in rows):
                raise ValueError("volume rows must belong to the expected session set")
        elif rows:
            raise ValueError("unknown expected sessions cannot carry volume rows")
        if any(
            row.instrument_id not in {self.decision.old_id, self.decision.new_id}
            or row.available_at_ns > self.decision.decision_ns
            for row in rows
        ):
            raise ValueError(
                "volume rows must be for the decision pair and available as of decision"
            )
        keys = [(row.instrument_id, row.session_date) for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("roll-opportunity witness contains duplicate contract/session rows")

    @property
    def status(self) -> str:
        """Classify the old/new contract row coverage for the expected session set.

        Returns:
            ``unknown`` when expected sessions were not supplied, ``complete`` when both
            contracts have a row for every expected session, and ``incomplete`` otherwise.
        """
        if self.expected_session_dates is None:
            return "unknown"
        required = {
            (instrument_id, session_date)
            for session_date in self.expected_session_dates
            for instrument_id in (self.decision.old_id, self.decision.new_id)
        }
        present = {(row.instrument_id, row.session_date) for row in self.volume_rows}
        return "complete" if present == required else "incomplete"

    def to_metadata(self) -> dict[str, object]:
        """Serialize the witness fields and bind their canonical content hash.

        Returns:
            A JSON-compatible mapping containing the versioned witness, derived status,
            and SHA-256 digest of its canonical content.
        """
        value: dict[str, object] = {
            "schema_version": self.schema_version,
            "decision": {
                "old_id": self.decision.old_id,
                "new_id": self.decision.new_id,
                "decision_ns": self.decision.decision_ns,
                "effective_ns": self.decision.effective_ns,
                "rule_id": self.decision.rule_id,
                "evidence_hash": self.decision.evidence_hash,
            },
            "expected_session_dates": (
                None if self.expected_session_dates is None else list(self.expected_session_dates)
            ),
            "volume_rows": [
                {
                    "instrument_id": row.instrument_id,
                    "session_date": row.session_date,
                    "session_close_ns": row.session_close_ns,
                    "available_at_ns": row.available_at_ns,
                    "volume": row.volume,
                    "source_sha256": row.source_sha256,
                }
                for row in self.volume_rows
            ],
            "calendar_id": self.calendar_id,
            "calendar_revision_sha256": self.calendar_revision_sha256,
            "roll_ledger_manifest_sha256": self.roll_ledger_manifest_sha256,
            "coverage_receipt_sha256": self.coverage_receipt_sha256,
            "source_scope": self.source_scope,
            "provenance": self.provenance,
            "effective_from_ns": self.decision.decision_ns,
            "effective_to_ns": self.decision.effective_ns,
            "status": self.status,
        }
        value["content_sha256"] = _canonical_sha256(value)
        return value

    @classmethod
    def from_metadata(cls, value: object) -> RollOpportunityCompletenessWitness:
        """Parse and verify a versioned witness stored in a dataset manifest.

        Args:
            value: Decoded metadata mapping emitted by :meth:`to_metadata`.

        Returns:
            A validated immutable witness whose digest and derived fields match ``value``.

        Raises:
            ValueError: If the metadata shape, schema, content digest, or derived fields
                do not match the witness reconstructed from the serialized values.
        """
        if not isinstance(value, dict):
            raise ValueError("roll-opportunity witness must be an object")
        if not isinstance(value.get("decision"), dict) or not isinstance(
            value.get("volume_rows"), list
        ):
            raise ValueError("roll-opportunity witness fields are incomplete")
        decision = RollDecision(**value["decision"])
        raw_dates = value.get("expected_session_dates")
        if raw_dates is not None and not isinstance(raw_dates, list):
            raise ValueError("expected_session_dates must be a list or null")
        witness = cls(
            decision=decision,
            expected_session_dates=None if raw_dates is None else tuple(raw_dates),
            volume_rows=tuple(CompletedSessionVolume(**row) for row in value["volume_rows"]),
            calendar_id=value["calendar_id"],
            calendar_revision_sha256=value["calendar_revision_sha256"],
            roll_ledger_manifest_sha256=value["roll_ledger_manifest_sha256"],
            coverage_receipt_sha256=value["coverage_receipt_sha256"],
            source_scope=value["source_scope"],
            schema_version=value["schema_version"],
            provenance=value["provenance"],
        )
        if witness.to_metadata() != value:
            raise ValueError("roll-opportunity witness content hash or derived fields differ")
        return witness


def roll_opportunity_witness_set_sha256(
    witnesses: Sequence[RollOpportunityCompletenessWitness],
) -> str:
    """Hash an ordered set of roll-decision completeness witnesses.

    Args:
        witnesses: Witnesses in the same order as the replayed roll decisions.

    Returns:
        The lowercase SHA-256 hex digest of their canonical serialized set.
    """
    return _canonical_sha256(
        {
            "schema_version": "roll-opportunity-completeness-set.v1",
            "witnesses": [witness.to_metadata() for witness in witnesses],
        }
    )


@dataclass(frozen=True, slots=True)
class PriceObservation:
    """One raw contract price with event and availability clocks in UTC nanoseconds."""

    instrument_id: str
    event_ns: int
    available_at_ns: int
    price: Fraction

    def __post_init__(self) -> None:
        """Validate quote clocks and normalize exact integer or decimal prices.

        Raises:
            TypeError: If ``price`` is not an integer, Decimal, or Fraction.
            ValueError: If the contract ID or event/availability timestamps are invalid.
        """
        if not self.instrument_id:
            raise ValueError("price observation must identify its contract")
        _validate_ns("event_ns", self.event_ns)
        _validate_ns("available_at_ns", self.available_at_ns)
        if self.available_at_ns < self.event_ns:
            raise ValueError("price cannot be available before its event")
        if (isinstance(self.price, int) and not isinstance(self.price, bool)) or isinstance(
            self.price, Decimal
        ):
            object.__setattr__(self, "price", Fraction(self.price))
        elif not isinstance(self.price, Fraction):
            raise TypeError("price observations require exact integer, Decimal, or Fraction prices")


@dataclass(frozen=True, slots=True)
class RollOverlap:
    """Contemporaneous old/new prices published before a roll decision."""

    old_id: str
    new_id: str
    old_price: Fraction
    new_price: Fraction
    old_event_ns: int
    new_event_ns: int
    old_available_at_ns: int
    new_available_at_ns: int
    source_ref: str
    source_sha256: str

    def __post_init__(self) -> None:
        """Validate distinct contracts, quote clocks, source identity, and exact prices.

        Raises:
            TypeError: If either price is not an integer, Decimal, or Fraction.
            ValueError: If contract IDs, timestamps, source identity, or digest are
                invalid, or a quote is available before its event.
        """
        if not self.old_id or not self.new_id or self.old_id == self.new_id:
            raise ValueError("overlap must identify two different contracts")
        if not self.source_ref or self.source_ref.strip() != self.source_ref:
            raise ValueError("overlap source_ref must be a non-empty canonical string")
        _validate_sha256("source_sha256", self.source_sha256)
        for field in ("old_event_ns", "new_event_ns", "old_available_at_ns", "new_available_at_ns"):
            _validate_ns(field, getattr(self, field))
        if self.old_available_at_ns < self.old_event_ns:
            raise ValueError("old overlap quote cannot be available before its event")
        if self.new_available_at_ns < self.new_event_ns:
            raise ValueError("new overlap quote cannot be available before its event")
        if (isinstance(self.old_price, int) and not isinstance(self.old_price, bool)) or isinstance(
            self.old_price, Decimal
        ):
            object.__setattr__(self, "old_price", Fraction(self.old_price))
        elif not isinstance(self.old_price, Fraction):
            raise TypeError("overlap prices require exact integer, Decimal, or Fraction values")
        if (isinstance(self.new_price, int) and not isinstance(self.new_price, bool)) or isinstance(
            self.new_price, Decimal
        ):
            object.__setattr__(self, "new_price", Fraction(self.new_price))
        elif not isinstance(self.new_price, Fraction):
            raise TypeError("overlap prices require exact integer, Decimal, or Fraction values")


@dataclass(frozen=True, slots=True)
class LinkedPrice:
    """Raw execution price and its separately identified causal feature value."""

    instrument_id: str
    event_ns: int
    available_at_ns: int
    raw_price: Fraction
    feature_price: Fraction | None
    scale: Fraction
    segment_id: int
    structural_reset: bool
    warmup: bool


def volume_crossover_evidence(
    old_id: str,
    new_id: str,
    observations: Sequence[CompletedSessionVolume],
    as_of_ns: int,
    rule: VolumeCrossoverRule,
    *,
    expected_session_dates: Sequence[str],
    venue_calendar: VenueCalendar,
) -> tuple[bool, str]:
    """Evaluate a calendar-resolved window of sessions already published by ``as_of_ns``.

    Args:
        old_id: Instrument identifier for the currently active contract.
        new_id: Instrument identifier for the candidate next contract.
        observations: Completed, publication-timestamped session volumes.
        as_of_ns: UTC nanosecond decision time that bounds usable evidence.
        rule: Required consecutive sessions and exact volume ratio.
        expected_session_dates: Sorted, unique calendar session dates required by the
            crossover rule, in ``YYYY-MM-DD`` form.
        venue_calendar: Published venue sessions used to verify the consecutive window.

    Returns:
        Pair of the crossover decision and a lowercase SHA-256 digest of the selected
        rule, expected dates, and eligible evidence rows. Incomplete evidence returns
        ``False`` with a digest of the available rows.

    Raises:
        ValueError: If the expected dates do not match the rule, are invalid or
            unordered, or conflicting revisions share an availability time.
    """
    _validate_ns("as_of_ns", as_of_ns)
    expected_sessions = tuple(expected_session_dates)
    if len(expected_sessions) != rule.consecutive_sessions:
        raise ValueError("expected session dates must match the volume crossover window")
    for session_date in expected_sessions:
        try:
            parsed_date = date.fromisoformat(session_date)
        except (TypeError, ValueError) as exc:
            raise ValueError("expected session dates must use YYYY-MM-DD") from exc
        if parsed_date.isoformat() != session_date:
            raise ValueError("expected session dates must use YYYY-MM-DD")
    if expected_sessions != tuple(sorted(set(expected_sessions))):
        raise ValueError("expected session dates must be sorted and unique")
    open_dates: list[str] = []
    calendar_provenance: list[dict[str, str]] = []
    resolved_sessions: dict[str, VenueSession] = {}
    date_cursor = date.fromisoformat(expected_sessions[0])
    last_date = date.fromisoformat(expected_sessions[-1])
    while date_cursor <= last_date:
        session_date = date_cursor.isoformat()
        try:
            resolved = venue_calendar.resolve_session(session_date, as_of_ns)
        except KeyError as exc:
            raise ValueError(f"venue calendar lacks a published row for {session_date}") from exc
        is_open = resolved.session.open_ns is not None
        resolved_sessions[session_date] = resolved.session
        calendar_provenance.append(
            {
                "session_date": session_date,
                "revision_id": resolved.revision.revision_id,
                "revision_sha256": resolved.revision.content_sha256,
                "status": "open" if is_open else "closed",
            }
        )
        if is_open:
            open_dates.append(session_date)
        date_cursor += timedelta(days=1)
    if tuple(open_dates) != expected_sessions:
        raise ValueError("expected session dates must contain every consecutive open venue session")
    latest: dict[tuple[str, str], CompletedSessionVolume] = {}
    for row in observations:
        if row.instrument_id not in {old_id, new_id} or row.available_at_ns > as_of_ns:
            continue
        if row.session_date in expected_sessions:
            calendar_session = resolved_sessions[row.session_date]
            if row.session_close_ns != calendar_session.close_ns:
                raise ValueError(
                    "volume evidence close does not match resolved venue session "
                    f"for {row.session_date}"
                )
        key = (row.instrument_id, row.session_date)
        previous = latest.get(key)
        if previous is None or row.available_at_ns > previous.available_at_ns:
            latest[key] = row
        elif row.available_at_ns == previous.available_at_ns and row != previous:
            raise ValueError("conflicting volume revisions share an availability timestamp")
    selected_rows = [
        asdict(latest[(instrument, session)])
        for session in expected_sessions
        for instrument in (old_id, new_id)
        if (instrument, session) in latest
    ]
    complete = len(selected_rows) == 2 * len(expected_sessions)
    passed = complete and all(
        latest[(new_id, session)].volume * rule.minimum_ratio.denominator
        > latest[(old_id, session)].volume * rule.minimum_ratio.numerator
        for session in expected_sessions
    )
    evidence = {
        "rule": {
            "consecutive_sessions": rule.consecutive_sessions,
            "ratio": [rule.minimum_ratio.numerator, rule.minimum_ratio.denominator],
        },
        "expected_session_dates": expected_sessions,
        "calendar": {
            "calendar_id": venue_calendar.calendar_id,
            "sessions": calendar_provenance,
        },
        "rows": selected_rows,
    }
    return passed, _canonical_sha256(evidence)


def decide_calendar_roll(
    master: InstrumentMaster,
    active_id: str,
    contract_evidence: Sequence[RollContractEvidence],
    decision_ns: int,
    effective_ns: int,
    rule: CalendarRollRule,
    *,
    volume_evidence: Sequence[CompletedSessionVolume] = (),
    expected_volume_session_dates: Sequence[str] | None = None,
    venue_calendar: VenueCalendar | None = None,
) -> RollDecision | None:
    """Select the next eligible contract using only definitions published by decision time.

    Returns ``None`` before the calendar cutoff or an optional volume crossover. A missing
    next contract, unknown expiry, or missed delivery-risk deadline fails closed.

    Args:
        master: Effective-dated instrument master used to verify published definitions.
        active_id: Identifier of the currently held contract.
        contract_evidence: Versioned contract definitions and their publication times.
        decision_ns: UTC nanosecond time at which the roll decision is made.
        effective_ns: UTC nanosecond time at which the new contract becomes active.
        rule: Calendar lead, delivery buffer, and optional volume-crossover rule.
        volume_evidence: Completed session volumes available for optional crossover
            evaluation; defaults to no evidence.
        expected_volume_session_dates: Calendar-resolved dates required by the volume
            rule; required when ``rule.volume_crossover`` is configured.
        venue_calendar: Published venue calendar for effective-time and volume-window
            validation.

    Returns:
        A roll instruction when a configured trigger is met, or ``None`` while no
        trigger is due.

    Raises:
        KeyError: If the active contract has no definition published by decision time.
        ValueError: If timestamps, evidence, expiries, the next-contract choice, or the
            delivery-risk deadline violate the roll contract.
    """
    _validate_ns("decision_ns", decision_ns)
    _validate_ns("effective_ns", effective_ns)
    if effective_ns < decision_ns:
        raise ValueError("roll effective time cannot precede its decision")
    if venue_calendar is None:
        raise ValueError("roll decision requires a published venue calendar")
    try:
        venue_calendar.resolve_timestamp(effective_ns, decision_ns)
    except KeyError as exc:
        raise ValueError("roll effective time must be inside an open venue session") from exc
    active = _known_contract(master, active_id, decision_ns, decision_ns, contract_evidence)
    active_cutoff = _delivery_cutoff(active.spec)
    if decision_ns >= active_cutoff - rule.delivery_buffer_ns:
        raise ValueError("active contract has reached its delivery-risk cutoff")
    due_by_calendar = decision_ns >= active_cutoff - rule.decision_lead_ns
    candidates = _eligible_next_contracts(
        master, active.spec, decision_ns, effective_ns, contract_evidence, rule
    )
    if not candidates:
        if due_by_calendar:
            raise ValueError("no published, eligible next contract is available before cutoff")
        return None
    earliest_expiry = min(_require_expiry(item.spec) for item in candidates)
    next_contracts = [item for item in candidates if item.spec.expiry_ns == earliest_expiry]
    if len(next_contracts) != 1:
        raise ValueError("multiple published contracts share the next expiry")
    candidate = next_contracts[0]
    volume_hash = ""
    due_by_volume = False
    if rule.volume_crossover is not None:
        if expected_volume_session_dates is None:
            raise ValueError("volume crossover requires calendar-resolved expected session dates")
        due_by_volume, volume_hash = volume_crossover_evidence(
            active_id,
            candidate.spec.instrument_id,
            volume_evidence,
            decision_ns,
            rule.volume_crossover,
            expected_session_dates=expected_volume_session_dates,
            venue_calendar=venue_calendar,
        )
    if not due_by_calendar and not due_by_volume:
        return None
    if effective_ns >= active_cutoff - rule.delivery_buffer_ns:
        raise ValueError("roll would enter the active contract's delivery-risk buffer")
    evidence_hash = _roll_evidence_hash(
        active,
        candidate,
        rule,
        decision_ns,
        effective_ns,
        volume_hash,
    )
    return RollDecision(
        old_id=active_id,
        new_id=candidate.spec.instrument_id,
        decision_ns=decision_ns,
        effective_ns=effective_ns,
        rule_id=rule.rule_id,
        evidence_hash=evidence_hash,
    )


def forward_link_prices(
    observations: Sequence[PriceObservation],
    decisions: Sequence[RollDecision],
    overlaps: Sequence[RollOverlap],
    *,
    max_overlap_age_ns: int,
    max_overlap_skew_ns: int,
    warmup_observations: int = 0,
) -> tuple[LinkedPrice, ...]:
    """Build a causal feature-price series while retaining every raw price unchanged.

    Valid overlap scales only prices after the roll. Missing, stale, unavailable,
    zero-denominator, or non-positive-scale overlap starts a new structural segment and
    applies the requested warm-up, without manufacturing a cross-contract price adjustment.

    Args:
        observations: Strictly event-ordered raw contract prices.
        decisions: Connected roll ledger ordered by effective time.
        overlaps: Contemporaneous old/new quote pairs keyed by contract transition.
        max_overlap_age_ns: Maximum decision-to-quote age, in UTC nanoseconds.
        max_overlap_skew_ns: Maximum event-time difference between paired quotes, in
            UTC nanoseconds.
        warmup_observations: Number of observations without a feature price after a
            structural reset; defaults to zero.

    Returns:
        Linked prices in input order. Each item preserves its raw price and records the
        exact causal feature scale, segment identifier, reset state, and warm-up state.

    Raises:
        ValueError: If limits are invalid, inputs are not strictly ordered, overlap pairs
            are duplicated, or observations do not follow the roll ledger.
    """
    _validate_ns("max_overlap_age_ns", max_overlap_age_ns)
    _validate_ns("max_overlap_skew_ns", max_overlap_skew_ns)
    if type(warmup_observations) is not int or warmup_observations < 0:
        raise ValueError("warmup_observations must be a non-negative integer")
    _validate_ordered_observations(observations)
    _validate_ordered_decisions(decisions)
    overlap_map = {(item.old_id, item.new_id): item for item in overlaps}
    if len(overlap_map) != len(overlaps):
        raise ValueError("overlap pairs must be unique")
    scale = Fraction(1, 1)
    segment_id = 0
    warmup_remaining = 0
    active_id = observations[0].instrument_id if observations else None
    decision_position = 0
    output: list[LinkedPrice] = []
    for point in observations:
        reset = False
        while (
            decision_position < len(decisions)
            and decisions[decision_position].effective_ns <= point.event_ns
        ):
            decision = decisions[decision_position]
            if active_id != decision.old_id:
                raise ValueError("roll ledger does not continue the observed contract sequence")
            if point.instrument_id != decision.new_id:
                raise ValueError("first observation at or after roll must use the new contract")
            overlap = overlap_map.get((decision.old_id, decision.new_id))
            ratio = _overlap_ratio(
                overlap,
                decision,
                max_overlap_age_ns=max_overlap_age_ns,
                max_overlap_skew_ns=max_overlap_skew_ns,
            )
            segment_id += 1
            if ratio is None:
                scale = Fraction(1, 1)
                warmup_remaining = warmup_observations
                reset = True
            else:
                scale *= ratio
                warmup_remaining = 0
            active_id = decision.new_id
            decision_position += 1
        if point.instrument_id != active_id:
            raise ValueError("price observations do not follow the selected active contract")
        warming = warmup_remaining > 0
        feature_price = None if warming else point.price * scale
        output.append(
            LinkedPrice(
                instrument_id=point.instrument_id,
                event_ns=point.event_ns,
                available_at_ns=point.available_at_ns,
                raw_price=point.price,
                feature_price=feature_price,
                scale=scale,
                segment_id=segment_id,
                structural_reset=reset,
                warmup=warming,
            )
        )
        if warming:
            warmup_remaining -= 1
    if decision_position != len(decisions):
        raise ValueError("roll ledger extends beyond supplied price observations")
    return tuple(output)


def roll_ledger_content_sha256(
    decisions: Sequence[RollDecision],
    overlaps: Sequence[RollOverlap],
) -> str:
    """Hash the resolved decisions and exact overlap evidence used by feature linking.

    Args:
        decisions: Ordered roll decisions whose contract pairs define the ledger.
        overlaps: Exact old/new quote evidence associated with decisions.

    Returns:
        Lowercase SHA-256 digest of the decisions and canonically ordered overlap rows.

    Raises:
        ValueError: If overlap pairs are duplicated or do not appear in the ledger.
    """
    decision_pairs = {(item.old_id, item.new_id) for item in decisions}
    overlap_pairs = [(item.old_id, item.new_id) for item in overlaps]
    if len(set(overlap_pairs)) != len(overlap_pairs) or any(
        pair not in decision_pairs for pair in overlap_pairs
    ):
        raise ValueError("roll overlaps must uniquely match a decision in the ledger")
    payload = {
        "decisions": [asdict(item) for item in decisions],
        "overlaps": [
            asdict(item)
            for item in sorted(overlaps, key=lambda value: (value.old_id, value.new_id))
        ],
    }
    return _canonical_sha256(payload)


def contract_mapping_content_sha256(
    initial_instrument_id: str,
    mapping_start_ns: int,
    initial_evidence_sha256: str,
    decisions: Sequence[RollDecision],
) -> str:
    """Hash the effective contract selection derived from an ordered roll ledger.

    Args:
        initial_instrument_id: Contract active at the start of the mapping.
        mapping_start_ns: UTC nanosecond start time for that initial selection.
        initial_evidence_sha256: Source digest that establishes the initial contract.
        decisions: Connected roll decisions that change the selected contract.

    Returns:
        Lowercase SHA-256 digest of the ordered effective-time contract mapping.

    Raises:
        ValueError: If the initial identity or evidence digest is invalid, or decisions
            do not form a strictly ordered continuation of the initial mapping.
    """
    if not initial_instrument_id:
        raise ValueError("initial contract mapping requires an instrument id")
    _validate_ns("mapping_start_ns", mapping_start_ns)
    _validate_sha256("initial_evidence_sha256", initial_evidence_sha256)
    _validate_ordered_decisions(decisions)
    active_id = initial_instrument_id
    mapping = [
        {
            "effective_ns": mapping_start_ns,
            "instrument_id": initial_instrument_id,
            "evidence_sha256": initial_evidence_sha256,
        }
    ]
    last_effective_ns = mapping_start_ns
    for decision in decisions:
        if decision.old_id != active_id:
            raise ValueError("roll ledger does not continue the contract mapping")
        if decision.effective_ns <= last_effective_ns:
            raise ValueError("roll effective times must follow the mapping start")
        mapping.append(
            {
                "effective_ns": decision.effective_ns,
                "instrument_id": decision.new_id,
                "evidence_sha256": decision.evidence_hash,
            }
        )
        active_id = decision.new_id
        last_effective_ns = decision.effective_ns
    return _canonical_sha256({"mapping": mapping})


def _known_contract(
    master: InstrumentMaster,
    instrument_id: str,
    valid_at_ns: int,
    as_of_ns: int,
    evidence: Sequence[RollContractEvidence],
) -> RollContractEvidence:
    """Resolve one effective spec from expiry evidence already published as of the decision.

    Args:
        master: Effective-dated instrument master used to cross-check the evidence.
        instrument_id: Contract identifier to resolve.
        valid_at_ns: UTC nanosecond time for which the contract definition is effective.
        as_of_ns: UTC nanosecond publication cutoff for eligible evidence.
        evidence: Available published instrument-definition snapshots.

    Returns:
        The unique latest published evidence row effective at ``valid_at_ns``.

    Raises:
        KeyError: If no matching definition was published by ``as_of_ns``.
        ValueError: If equally recent evidence is ambiguous or disagrees with ``master``.
    """
    eligible = [
        item
        for item in evidence
        if item.spec.instrument_id == instrument_id
        and item.published_at_ns <= as_of_ns
        and item.spec.effective_from_ns <= valid_at_ns
        and (item.spec.effective_to_ns is None or valid_at_ns < item.spec.effective_to_ns)
    ]
    if not eligible:
        raise KeyError(f"no contract definition for {instrument_id!r} was known at {as_of_ns}")
    latest_publication = max(item.published_at_ns for item in eligible)
    latest = [item for item in eligible if item.published_at_ns == latest_publication]
    if len(latest) != 1:
        raise ValueError(f"ambiguous contract evidence for {instrument_id!r}")
    selected = latest[0]
    if master.resolve(instrument_id, valid_at_ns) != selected.spec:
        raise ValueError("roll evidence does not match the effective instrument master")
    return selected


def _eligible_next_contracts(
    master: InstrumentMaster,
    active: InstrumentSpec,
    decision_ns: int,
    effective_ns: int,
    evidence: Sequence[RollContractEvidence],
    rule: CalendarRollRule,
) -> list[RollContractEvidence]:
    """Return published later-expiry contracts safe at the effective roll instant.

    Args:
        master: Effective-dated instrument master used to check candidate definitions.
        active: Current instrument specification whose venue and root must be retained.
        decision_ns: UTC nanosecond publication cutoff for candidate evidence.
        effective_ns: UTC nanosecond time at which a candidate would become active.
        evidence: Published contract-definition snapshots.
        rule: Delivery buffer applied to each candidate at ``effective_ns``.

    Returns:
        Eligible later-expiry contract evidence, ordered by instrument identifier.

    Raises:
        ValueError: If the active contract has no known expiry.
    """
    if active.expiry_ns is None:
        raise ValueError("calendar roll requires a known active-contract expiry")
    candidates: list[RollContractEvidence] = []
    for instrument_id in sorted({item.spec.instrument_id for item in evidence}):
        try:
            known = _known_contract(master, instrument_id, effective_ns, decision_ns, evidence)
        except KeyError:
            continue
        spec = known.spec
        if spec.venue != active.venue or spec.root != active.root or spec.expiry_ns is None:
            continue
        if spec.expiry_ns <= active.expiry_ns:
            continue
        if _delivery_cutoff(spec) <= effective_ns + rule.delivery_buffer_ns:
            continue
        candidates.append(known)
    return candidates


def _delivery_cutoff(spec: InstrumentSpec) -> int:
    """Return the earliest known delivery, last-trade, or expiry boundary.

    Args:
        spec: Effective contract specification to inspect.

    Returns:
        Earliest available first-notice, last-trade, or expiry timestamp in UTC
        nanoseconds.

    Raises:
        ValueError: If the contract has no known delivery boundary.
    """
    dates = [
        value
        for value in (spec.first_notice_ns, spec.last_trade_ns, spec.expiry_ns)
        if value is not None
    ]
    if not dates:
        raise ValueError(f"contract {spec.instrument_id!r} has no known delivery cutoff")
    return min(dates)


def _require_expiry(spec: InstrumentSpec) -> int:
    """Return a contract expiry or fail closed when it is unknown.

    Args:
        spec: Contract specification to inspect.

    Returns:
        Expiry timestamp in UTC nanoseconds.

    Raises:
        ValueError: If the contract expiry is unknown.
    """
    if spec.expiry_ns is None:
        raise ValueError(f"contract {spec.instrument_id!r} has no known expiry")
    return spec.expiry_ns


def _overlap_ratio(
    overlap: RollOverlap | None,
    decision: RollDecision,
    *,
    max_overlap_age_ns: int,
    max_overlap_skew_ns: int,
) -> Fraction | None:
    """Return an exact feature scale only for contemporaneous known overlap quotes.

    Args:
        overlap: Candidate old/new quote pair, or ``None`` if no pair was published.
        decision: Roll decision whose publication time bounds usable quotes.
        max_overlap_age_ns: Maximum quote age at decision time, in nanoseconds.
        max_overlap_skew_ns: Maximum event-time difference between quotes, in
            nanoseconds.

    Returns:
        Exact old-price/new-price Fraction when the pair is eligible and positive;
        otherwise ``None`` to trigger a structural reset.
    """
    if overlap is None or overlap.old_price == 0 or overlap.new_price == 0:
        return None
    if (
        overlap.old_available_at_ns > decision.decision_ns
        or overlap.new_available_at_ns > decision.decision_ns
    ):
        return None
    if decision.decision_ns - min(overlap.old_event_ns, overlap.new_event_ns) > max_overlap_age_ns:
        return None
    if abs(overlap.old_event_ns - overlap.new_event_ns) > max_overlap_skew_ns:
        return None
    ratio = overlap.old_price / overlap.new_price
    return ratio if ratio > 0 else None


def _roll_evidence_hash(
    old: RollContractEvidence,
    new: RollContractEvidence,
    rule: CalendarRollRule,
    decision_ns: int,
    effective_ns: int,
    volume_hash: str,
) -> str:
    """Hash only the inputs available to this decision, not a future master snapshot.

    Args:
        old: Published evidence for the contract being replaced.
        new: Published evidence for the selected next contract.
        rule: Roll rule that produced the decision.
        decision_ns: UTC nanosecond time at which the decision was made.
        effective_ns: UTC nanosecond time at which the new contract becomes active.
        volume_hash: Digest of the volume evidence, or an empty string when unused.

    Returns:
        Lowercase SHA-256 digest of the decision-time evidence payload.
    """
    payload = {
        "old": {
            "instrument_id": old.spec.instrument_id,
            "source_sha256": old.source_snapshot_sha256,
            "published_at_ns": old.published_at_ns,
            "spec": asdict(old.spec),
        },
        "new": {
            "instrument_id": new.spec.instrument_id,
            "source_sha256": new.source_snapshot_sha256,
            "published_at_ns": new.published_at_ns,
            "spec": asdict(new.spec),
        },
        "rule_sha256": rule.content_sha256,
        "decision_ns": decision_ns,
        "effective_ns": effective_ns,
        "volume_evidence_sha256": volume_hash,
    }
    return _canonical_sha256(payload)


def _validate_ordered_observations(observations: Sequence[PriceObservation]) -> None:
    """Require strict event-time order for the forward state machine.

    Args:
        observations: Price rows expected to have strictly increasing event times.

    Raises:
        ValueError: If any event time is not greater than its predecessor.
    """
    previous = -1
    for item in observations:
        if item.event_ns <= previous:
            raise ValueError("price observations must have strictly increasing event times")
        previous = item.event_ns


def _validate_ordered_decisions(decisions: Sequence[RollDecision]) -> None:
    """Require a connected, strictly ordered roll ledger.

    Args:
        decisions: Roll decisions expected to have unique old contracts and increasing
            effective timestamps.

    Raises:
        ValueError: If effective times are unordered or a contract is rolled from twice.
    """
    previous_effective = -1
    seen_old_ids: set[str] = set()
    for item in decisions:
        if item.effective_ns <= previous_effective:
            raise ValueError("roll decisions must have strictly increasing effective times")
        if item.old_id in seen_old_ids:
            raise ValueError("a contract cannot be rolled from twice in one ledger")
        seen_old_ids.add(item.old_id)
        previous_effective = item.effective_ns


def _validate_ns(name: str, value: int) -> None:
    """Validate UTC nanoseconds represented by a signed 64-bit integer.

    Args:
        name: Field name included in any error message.
        value: Candidate non-negative UTC nanosecond timestamp.

    Raises:
        ValueError: If ``value`` is not an integer in the supported signed-64-bit range.
    """
    if type(value) is not int or not 0 <= value <= _I64_MAX:
        raise ValueError(f"{name} must be a non-negative signed-64-bit UTC nanosecond value")


def _validate_sha256(name: str, value: str) -> None:
    """Validate a lowercase hexadecimal SHA-256 digest.

    Args:
        name: Field name included in any error message.
        value: Candidate lowercase 64-character hexadecimal digest.

    Raises:
        ValueError: If ``value`` is not a lowercase SHA-256 hex digest.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _canonical_sha256(value: Mapping[str, object] | object) -> str:
    """Hash a deterministic JSON payload with exact rational values represented explicitly.

    Args:
        value: JSON-compatible value; Fractions are encoded as exact numerator/denominator
            pairs by ``_json_value``.

    Returns:
        Lowercase SHA-256 digest of the normalized, canonically encoded JSON value.

    Raises:
        TypeError: If ``value`` contains an unsupported non-JSON object.
    """
    normalized = json.loads(json.dumps(value, default=_json_value, sort_keys=True))
    return hashlib.sha256(
        json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _json_value(value: object) -> object:
    """Encode exact rational values without floating-point conversion.

    Args:
        value: Value passed to ``json.dumps``'s default encoder.

    Returns:
        Mapping with integer ``numerator`` and ``denominator`` fields for a Fraction.

    Raises:
        TypeError: If ``value`` is not a Fraction supported by the canonical encoder.
    """
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    raise TypeError(f"unsupported canonical hash value: {type(value).__name__}")


__all__ = [
    "CalendarRollRule",
    "CompletedSessionVolume",
    "LinkedPrice",
    "PriceObservation",
    "RollContractEvidence",
    "RollDecision",
    "RollOpportunityCompletenessWitness",
    "RollOverlap",
    "VolumeCrossoverRule",
    "contract_mapping_content_sha256",
    "decide_calendar_roll",
    "forward_link_prices",
    "roll_ledger_content_sha256",
    "roll_opportunity_witness_set_sha256",
    "volume_crossover_evidence",
]
