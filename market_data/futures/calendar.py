"""Versioned, publication-aware venue session calendars."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

FUTURES_CALENDAR_SCHEMA: Final = "futures-venue-calendar.v1"
_I64_MAX: Final = 2**63 - 1
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class SessionBreak:
    """One UTC maintenance or non-trading interval inside a venue session."""

    start_ns: int
    end_ns: int

    def __post_init__(self) -> None:
        """Require a positive UTC nanosecond interval for the session break.

        Raises:
            ValueError: If either timestamp is invalid or ``end_ns`` is not after
                ``start_ns``.
        """
        _validate_ns("start_ns", self.start_ns)
        _validate_ns("end_ns", self.end_ns)
        if self.end_ns <= self.start_ns:
            raise ValueError("session break end must be after its start")


@dataclass(frozen=True, slots=True)
class VenueSession:
    """One venue trading date, including an explicit closed-day exception."""

    session_date: str
    open_ns: int | None
    close_ns: int | None
    breaks: tuple[SessionBreak, ...] = ()
    closed_reason: str | None = None

    def __post_init__(self) -> None:
        """Validate the open-session interval or the explicit closed-day exception.

        Raises:
            ValueError: If the date, open/close pair, closed-day reason, or ordered
                break intervals violate the session contract.
        """
        _parse_date(self.session_date)
        if (self.open_ns is None) != (self.close_ns is None):
            raise ValueError("session open and close must both be set or both be absent")
        if self.open_ns is None:
            if self.breaks or not self.closed_reason:
                raise ValueError("closed sessions require a reason and cannot have breaks")
            return
        if self.close_ns is None:
            raise ValueError("open sessions require a close timestamp")
        _validate_ns("open_ns", self.open_ns)
        _validate_ns("close_ns", self.close_ns)
        if self.close_ns <= self.open_ns:
            raise ValueError("session close must be after its open")
        if self.closed_reason is not None:
            raise ValueError("an open session cannot have a closed-day reason")
        ordered = tuple(sorted(self.breaks, key=lambda item: item.start_ns))
        if ordered != self.breaks:
            raise ValueError("session breaks must be sorted")
        previous_end = self.open_ns
        for interval in self.breaks:
            if interval.start_ns < self.open_ns or interval.end_ns > self.close_ns:
                raise ValueError("session breaks must fall inside the session")
            if interval.start_ns < previous_end:
                raise ValueError("session breaks cannot overlap")
            previous_end = interval.end_ns

    def contains(self, timestamp_ns: int) -> bool:
        """Return whether a UTC instant is inside this session and outside breaks.

        Args:
            timestamp_ns: UTC timestamp in integer nanoseconds.

        Returns:
            ``True`` when the instant is in the half-open session interval and outside
            every maintenance break.
        """
        return self.spans(timestamp_ns) and not any(
            interval.start_ns <= timestamp_ns < interval.end_ns for interval in self.breaks
        )

    def spans(self, timestamp_ns: int) -> bool:
        """Return whether an instant lies between the session's open and close.

        Args:
            timestamp_ns: UTC timestamp in integer nanoseconds.

        Returns:
            ``True`` for an open session containing the instant in ``[open, close)``.
        """
        if self.open_ns is None or self.close_ns is None:
            return False
        return self.open_ns <= timestamp_ns < self.close_ns


@dataclass(frozen=True, slots=True)
class VenueCalendarRevision:
    """Immutable calendar snapshot with effective dates and publication provenance.

    Attributes:
        published_at_ns: Timestamp when this revision became locally available.
        source_published_at_ns: Optional source publication timestamp. When present, it cannot
            follow local availability or the optional capture timestamp.
        captured_at_ns: Optional local capture timestamp. When present, local availability cannot
            precede capture.
    """

    calendar_id: str
    timezone_id: str
    revision_id: str
    source_ref: str
    source_sha256: str
    published_at_ns: int
    effective_from_date: str
    effective_to_date: str
    sessions: tuple[VenueSession, ...]
    source_published_at_ns: int | None = None
    captured_at_ns: int | None = None

    def __post_init__(self) -> None:
        """Validate revision provenance, effective dates, and ordered session rows.

        Raises:
            ValueError: If provenance is invalid, the timezone is unknown, or session
                dates are duplicated, unsorted, or outside the effective range.
        """
        for name in ("calendar_id", "timezone_id", "revision_id", "source_ref"):
            if not getattr(self, name) or getattr(self, name).strip() != getattr(self, name):
                raise ValueError(f"{name} must be a non-empty canonical string")
        try:
            ZoneInfo(self.timezone_id)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown calendar timezone: {self.timezone_id!r}") from exc
        _validate_sha256("source_sha256", self.source_sha256)
        _validate_ns("published_at_ns", self.published_at_ns)
        if self.source_published_at_ns is not None:
            _validate_ns("source_published_at_ns", self.source_published_at_ns)
            if self.source_published_at_ns > self.published_at_ns:
                raise ValueError("calendar availability cannot precede source publication")
        if self.captured_at_ns is not None:
            _validate_ns("captured_at_ns", self.captured_at_ns)
        if (
            self.source_published_at_ns is not None
            and self.captured_at_ns is not None
            and self.source_published_at_ns > self.captured_at_ns
        ):
            raise ValueError("source publication cannot be later than local capture")
        if self.captured_at_ns is not None and self.published_at_ns < self.captured_at_ns:
            raise ValueError("calendar availability cannot precede local capture")
        start = _parse_date(self.effective_from_date)
        end = _parse_date(self.effective_to_date)
        if end <= start:
            raise ValueError("calendar effective date range must be non-empty and half-open")
        ordered = tuple(sorted(self.sessions, key=lambda item: item.session_date))
        if ordered != self.sessions:
            raise ValueError("calendar sessions must be sorted by date")
        dates = [item.session_date for item in self.sessions]
        if len(set(dates)) != len(dates):
            raise ValueError("calendar session dates must be unique within a revision")
        if any(not start <= _parse_date(item.session_date) < end for item in self.sessions):
            raise ValueError("calendar sessions must lie in the revision effective date range")

    @property
    def content_sha256(self) -> str:
        """Return a stable digest of this revision and its official-source identity.

        Returns:
            Lowercase SHA-256 hex digest of the canonical revision contents.
        """
        payload = asdict(self)
        if self.source_published_at_ns is None:
            payload.pop("source_published_at_ns")
        if self.captured_at_ns is None:
            payload.pop("captured_at_ns")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def session(self, session_date: str) -> VenueSession:
        """Return the explicitly published session or closed-day exception.

        Args:
            session_date: Trading date in canonical ``YYYY-MM-DD`` form.

        Returns:
            The session row for ``session_date`` in this revision.

        Raises:
            KeyError: If this revision does not contain a row for the date.
        """
        for item in self.sessions:
            if item.session_date == session_date:
                return item
        raise KeyError(f"calendar revision {self.revision_id!r} has no row for {session_date}")

    def validate_source_payload(self, payload: bytes) -> None:
        """Require exact source bytes to match the revision's recorded digest.

        Args:
            payload: Exact immutable source bytes represented by ``source_ref``.

        Raises:
            ValueError: If the payload digest differs from ``source_sha256``.
        """
        if source_payload_sha256(payload) != self.source_sha256:
            raise ValueError("calendar source payload does not match source_sha256")


def source_payload_sha256(payload: bytes) -> str:
    """Return the SHA-256 digest of exact source payload bytes.

    Args:
        payload: Exact source bytes to bind to a calendar revision.

    Returns:
        Lowercase SHA-256 hex digest.
    """
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ResolvedVenueSession:
    """A session together with the calendar revision selected as of publication time."""

    revision: VenueCalendarRevision
    session: VenueSession


@dataclass(frozen=True, slots=True)
class VenueCalendar:
    """Read-only set of official calendar revisions with causal as-of lookup."""

    revisions: tuple[VenueCalendarRevision, ...]

    def __post_init__(self) -> None:
        """Require compatible unique revisions and sort them by publication time.

        The frozen instance's ``revisions`` tuple is replaced with the sorted tuple.

        Raises:
            ValueError: If the calendar is empty or revisions disagree on identity,
                timezone, or revision identifiers.
        """
        if not self.revisions:
            raise ValueError("venue calendar must contain at least one published revision")
        calendar_ids = {revision.calendar_id for revision in self.revisions}
        timezones = {revision.timezone_id for revision in self.revisions}
        if len(calendar_ids) != 1 or len(timezones) != 1:
            raise ValueError("calendar revisions must share one calendar id and timezone")
        revision_ids = [revision.revision_id for revision in self.revisions]
        if len(set(revision_ids)) != len(revision_ids):
            raise ValueError("calendar revision ids must be unique")
        object.__setattr__(
            self,
            "revisions",
            tuple(
                sorted(self.revisions, key=lambda item: (item.published_at_ns, item.revision_id))
            ),
        )

    @property
    def calendar_id(self) -> str:
        """Return the stable calendar identity.

        Returns:
            The shared identifier of every stored revision.
        """
        return self.revisions[0].calendar_id

    @property
    def timezone_id(self) -> str:
        """Return the venue's IANA timezone.

        Returns:
            IANA timezone identifier shared by every stored revision.
        """
        return self.revisions[0].timezone_id

    @property
    def content_sha256(self) -> str:
        """Return the digest over every stored version, including publication history.

        Returns:
            Lowercase SHA-256 hex digest of the ordered revision digests.
        """
        payload = [revision.content_sha256 for revision in self.revisions]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()

    def resolve_session(self, session_date: str, as_of_ns: int) -> ResolvedVenueSession:
        """Resolve one session using only revisions published by ``as_of_ns``.

        A later revision that omits an effective date is treated as incomplete evidence;
        lookup does not fall back to an older snapshot.

        Args:
            session_date: Trading date in canonical ``YYYY-MM-DD`` form.
            as_of_ns: Latest UTC nanosecond publication time allowed in the lookup.

        Returns:
            The matching session and the exact revision selected for the as-of time.

        Raises:
            KeyError: If no eligible published revision or date row exists.
            ValueError: If a timestamp is invalid or eligible revisions are ambiguous.
        """
        _validate_ns("as_of_ns", as_of_ns)
        target_date = _parse_date(session_date)
        eligible = [
            revision
            for revision in self.revisions
            if revision.published_at_ns <= as_of_ns
            and _parse_date(revision.effective_from_date)
            <= target_date
            < _parse_date(revision.effective_to_date)
        ]
        if not eligible:
            raise KeyError(f"no calendar revision for {session_date} was published by {as_of_ns}")
        latest_time = max(item.published_at_ns for item in eligible)
        latest = [item for item in eligible if item.published_at_ns == latest_time]
        if len(latest) != 1:
            raise ValueError(f"ambiguous calendar revisions published at {latest_time}")
        revision = latest[0]
        return ResolvedVenueSession(revision, revision.session(session_date))

    def resolve_timestamp(self, timestamp_ns: int, as_of_ns: int) -> ResolvedVenueSession:
        """Resolve the venue session containing an instant under an as-of snapshot.

        Args:
            timestamp_ns: UTC event time in integer nanoseconds.
            as_of_ns: Latest UTC nanosecond publication time allowed in the lookup.

        Returns:
            The containing session and the revision published by ``as_of_ns``.

        Raises:
            KeyError: If no published session contains ``timestamp_ns``.
            ValueError: If a timestamp is invalid or matching revisions are ambiguous.
        """
        resolved = self.session_for_timestamp_date(timestamp_ns, as_of_ns)
        if not resolved.session.contains(timestamp_ns):
            raise KeyError(f"timestamp {timestamp_ns} is outside a published trading interval")
        return resolved

    def session_for_timestamp_date(self, timestamp_ns: int, as_of_ns: int) -> ResolvedVenueSession:
        """Resolve the published trading-date row containing an instant, including overnight sessions.

        Args:
            timestamp_ns: UTC event time in integer nanoseconds.
            as_of_ns: Latest UTC nanosecond publication time allowed in the lookup.

        Returns:
            The dated session row spanning the instant, even when its local trading date
            differs from the instant's local calendar date.

        Raises:
            KeyError: If the relevant published trading-date row is unavailable.
            ValueError: If timestamps are invalid or published sessions overlap.
        """
        _validate_ns("timestamp_ns", timestamp_ns)
        local_date = utc_ns_to_datetime(timestamp_ns).astimezone(ZoneInfo(self.timezone_id)).date()
        candidates: list[ResolvedVenueSession] = []
        for date_offset in (-1, 0, 1):
            session_date = (local_date + timedelta(days=date_offset)).isoformat()
            try:
                resolved = self.resolve_session(session_date, as_of_ns)
            except KeyError:
                continue
            if resolved.session.spans(timestamp_ns):
                candidates.append(resolved)
        if len(candidates) > 1:
            raise ValueError(f"overlapping published sessions contain timestamp {timestamp_ns}")
        if candidates:
            return candidates[0]
        return self.resolve_session(local_date.isoformat(), as_of_ns)


def load_venue_calendar(path: str | Path) -> VenueCalendar:
    """Load a strict versioned YAML calendar without inventing missing venue data.

    Args:
        path: YAML file containing the calendar schema and published revisions.

    Returns:
        A validated calendar whose revisions are ordered by publication time.

    Raises:
        OSError: If ``path`` cannot be read.
        ValueError: If YAML, schema fields, timestamps, or session records are invalid.
    """
    try:
        document = yaml.safe_load(Path(path).read_bytes())
    except yaml.YAMLError as exc:
        raise ValueError("venue calendar is not valid YAML") from exc
    if not isinstance(document, Mapping):
        raise ValueError("venue calendar must contain only schema, calendar_id, and revisions")
    if "schema" in document and document["schema"] != FUTURES_CALENDAR_SCHEMA:
        raise ValueError(f"unsupported venue-calendar schema: {document['schema']!r}")
    if set(document) != {"schema", "calendar_id", "revisions"}:
        raise ValueError("venue calendar must contain only schema, calendar_id, and revisions")
    records = document["revisions"]
    if not isinstance(records, list):
        raise ValueError("venue calendar revisions must be a list")
    revisions = tuple(
        _parse_revision(str(document["calendar_id"]), record, position)
        for position, record in enumerate(records)
    )
    return VenueCalendar(revisions)


def local_datetime_to_utc_ns(
    value: datetime,
    timezone_id: str,
    *,
    fold: int | None = None,
) -> int:
    """Convert an unambiguous local datetime to integer UTC nanoseconds.

    Ambiguous fall-back times require an explicit ``fold``; nonexistent spring-forward
    times are rejected. Naive inputs are interpreted only in the named IANA timezone.

    Args:
        value: Local datetime to convert; aware values are converted directly to UTC.
        timezone_id: IANA timezone used only when ``value`` is naive.
        fold: ``0`` or ``1`` to select one occurrence of an ambiguous fall-back time.

    Returns:
        UTC timestamp in integer nanoseconds.

    Raises:
        ValueError: If ``timezone_id`` is unknown for a naive input, a local time is
            nonexistent or ambiguous without a valid fold, or the datetime cannot be
            represented.
    """
    if value.tzinfo is not None:
        return datetime_to_utc_ns(value)
    try:
        zone = ZoneInfo(timezone_id)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown local timezone: {timezone_id!r}") from exc
    candidates = [value.replace(tzinfo=zone, fold=part) for part in (0, 1)]
    valid = [
        candidate
        for candidate in candidates
        if candidate.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == value
    ]
    unique = {candidate.utcoffset() for candidate in valid}
    if not valid:
        raise ValueError("local datetime does not exist in the requested timezone")
    if len(unique) > 1:
        if fold not in (0, 1):
            raise ValueError("ambiguous local datetime requires fold=0 or fold=1")
        candidate = candidates[fold]
        if candidate not in valid:
            raise ValueError("selected fold is invalid for this local datetime")
        return datetime_to_utc_ns(candidate)
    if fold not in (None, 0, 1):
        raise ValueError("fold must be 0 or 1")
    return datetime_to_utc_ns(valid[0])


def datetime_to_utc_ns(value: datetime) -> int:
    """Convert an aware datetime to exact integer UTC nanoseconds.

    Args:
        value: Timezone-aware datetime to convert.

    Returns:
        UTC timestamp in integer nanoseconds, preserving microsecond precision.

    Raises:
        ValueError: If ``value`` is naive or its UTC timestamp is outside signed-64-bit
            nanosecond range.
    """
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("UTC nanosecond conversion requires a timezone-aware datetime")
    delta = value.astimezone(UTC) - _EPOCH
    timestamp_ns = (
        delta.days * 86_400 + delta.seconds
    ) * 1_000_000_000 + delta.microseconds * 1_000
    _validate_ns("timestamp_ns", timestamp_ns)
    return timestamp_ns


def utc_ns_to_datetime(value: int) -> datetime:
    """Convert integer UTC nanoseconds to an aware datetime at microsecond precision.

    Args:
        value: Non-negative UTC timestamp in integer nanoseconds.

    Returns:
        Timezone-aware UTC datetime; sub-microsecond remainder is truncated.

    Raises:
        ValueError: If ``value`` is not a non-negative signed-64-bit integer.
    """
    _validate_ns("timestamp_ns", value)
    seconds, remainder = divmod(value, 1_000_000_000)
    return _EPOCH + timedelta(seconds=seconds, microseconds=remainder // 1_000)


def _parse_revision(
    calendar_id: str,
    record: Any,
    position: int,
) -> VenueCalendarRevision:
    """Parse one revision record from the versioned YAML format.

    Args:
        calendar_id: Parent calendar identifier copied into the revision.
        record: Mapping containing the exact required revision fields.
        position: Zero-based revision position used in validation errors.

    Returns:
        Validated immutable calendar revision.

    Raises:
        ValueError: If the record fields or any revision/session value are invalid.
    """
    required = {
        "timezone_id",
        "revision_id",
        "source_ref",
        "source_sha256",
        "published_at_ns",
        "effective_from_date",
        "effective_to_date",
        "sessions",
    }
    optional = {"source_published_at_ns", "captured_at_ns"}
    if (
        not isinstance(record, Mapping)
        or not required.issubset(record)
        or set(record) - required - optional
    ):
        raise ValueError(f"calendar revision {position} must contain every revision field")
    raw_sessions = record["sessions"]
    if not isinstance(raw_sessions, list):
        raise ValueError(f"calendar revision {position} sessions must be a list")
    sessions = tuple(
        _parse_session(session, position, row) for row, session in enumerate(raw_sessions)
    )
    try:
        return VenueCalendarRevision(
            calendar_id=calendar_id,
            timezone_id=str(record["timezone_id"]),
            revision_id=str(record["revision_id"]),
            source_ref=str(record["source_ref"]),
            source_sha256=str(record["source_sha256"]),
            published_at_ns=record["published_at_ns"],
            effective_from_date=str(record["effective_from_date"]),
            effective_to_date=str(record["effective_to_date"]),
            sessions=sessions,
            source_published_at_ns=record.get("source_published_at_ns"),
            captured_at_ns=record.get("captured_at_ns"),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"calendar revision {position} is invalid: {exc}") from exc


def _parse_session(record: Any, revision: int, position: int) -> VenueSession:
    """Parse one open session or explicitly closed date.

    Args:
        record: Mapping containing the exact session fields.
        revision: Zero-based parent revision position for error messages.
        position: Zero-based session position for error messages.

    Returns:
        Validated venue session, including any maintenance intervals.

    Raises:
        ValueError: If the record fields, timestamps, or break intervals are invalid.
    """
    required = {"session_date", "open_ns", "close_ns", "breaks", "closed_reason"}
    if not isinstance(record, Mapping) or set(record) != required:
        raise ValueError(f"calendar revision {revision} session {position} has invalid fields")
    raw_breaks = record["breaks"]
    if not isinstance(raw_breaks, list):
        raise ValueError(f"calendar revision {revision} session {position} breaks must be a list")
    breaks = tuple(_parse_break(item, revision, position) for item in raw_breaks)
    try:
        return VenueSession(
            session_date=str(record["session_date"]),
            open_ns=record["open_ns"],
            close_ns=record["close_ns"],
            breaks=breaks,
            closed_reason=record["closed_reason"],
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"calendar revision {revision} session {position} is invalid: {exc}"
        ) from exc


def _parse_break(record: Any, revision: int, session: int) -> SessionBreak:
    """Parse one strict UTC interval record.

    Args:
        record: Mapping containing ``start_ns`` and ``end_ns``.
        revision: Zero-based parent revision position for error messages.
        session: Zero-based parent session position for error messages.

    Returns:
        Validated UTC session break.

    Raises:
        ValueError: If the record fields or interval bounds are invalid.
    """
    if not isinstance(record, Mapping) or set(record) != {"start_ns", "end_ns"}:
        raise ValueError(f"calendar revision {revision} session {session} has an invalid break")
    try:
        return SessionBreak(start_ns=record["start_ns"], end_ns=record["end_ns"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"calendar revision {revision} session {session} has an invalid break"
        ) from exc


def _parse_date(value: str) -> date:
    """Parse a canonical ISO date string.

    Args:
        value: Date text expected in ``YYYY-MM-DD`` form.

    Returns:
        Parsed calendar date.

    Raises:
        ValueError: If ``value`` is not a canonical ISO date.
    """
    if not isinstance(value, str):
        raise ValueError("calendar date must use YYYY-MM-DD text")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid calendar date: {value!r}") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"calendar date must use YYYY-MM-DD text: {value!r}")
    return parsed


def _validate_ns(name: str, value: int) -> None:
    """Validate a UTC nanosecond field stored in signed 64-bit form.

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


__all__ = [
    "FUTURES_CALENDAR_SCHEMA",
    "ResolvedVenueSession",
    "SessionBreak",
    "VenueCalendar",
    "VenueCalendarRevision",
    "VenueSession",
    "datetime_to_utc_ns",
    "load_venue_calendar",
    "local_datetime_to_utc_ns",
    "utc_ns_to_datetime",
]
