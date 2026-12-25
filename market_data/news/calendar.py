"""USD high-impact release calendar: parse official iCalendar feeds and build a dated CSV.

Release times are published in advance, so a blackout built from them uses only
information known before each release (no outcome values are read). Each CSV row
carries its source file's SHA-256 and the retrieval date for provenance.

Sources: BEA (fetched by URL or read from a file) and BLS (read from a file that
was downloaded by hand, since bls.gov refuses scripted requests). The FOMC dates
come from the Federal Reserve calendar page; that page gives no statement time,
so FOMC rows use 14:00 America/New_York and are marked as assumed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, TypeVar, cast
from zoneinfo import ZoneInfo

import yaml

ET = ZoneInfo("America/New_York")

# Headline releases only, matched on anchored patterns. Regional, state, county and
# annual-benchmark summaries are not matched, so they are never treated as headline releases.
_KEEP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NFP", re.compile(r"^Employment Situation(?! of)")),
    ("CPI", re.compile(r"(^|; )CPI$")),
    ("PPI", re.compile(r"^PPI$")),
    ("JOLTS", re.compile(r"^JOLTS$")),
    ("GDP", re.compile(r"^(GDP \(|Gross Domestic Product,)")),
    ("PCE", re.compile(r"^Personal Income and Outlays")),
)

FOMC_STATEMENT_DATES: tuple[date, ...] = (
    date(2025, 1, 29),
    date(2025, 3, 19),
    date(2025, 5, 7),
    date(2025, 6, 18),
    date(2025, 7, 30),
    date(2025, 9, 17),
    date(2025, 10, 29),
    date(2025, 12, 10),
    date(2026, 1, 28),
    date(2026, 3, 18),
    date(2026, 4, 29),
    date(2026, 6, 17),
    date(2026, 7, 29),
    date(2026, 9, 16),
    date(2026, 10, 28),
    date(2026, 12, 9),
)
FOMC_SOURCE = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_STATEMENT_TIME = "14:00"
FUTURES_RELEASE_CALENDAR_SCHEMA: Final = "futures-release-calendar.v1"
_I64_MAX: Final = 2**63 - 1


@dataclass(frozen=True)
class CalendarEvent:
    """One high-impact USD release."""

    utc_time: datetime
    category: str
    summary: str
    source: str
    source_sha256: str


@dataclass(frozen=True, slots=True)
class ScheduledReleaseTime:
    """One versioned scheduled release and the time its source made it public."""

    release_id: str
    category: str
    effective_date: str
    scheduled_ns: int | None
    published_at_ns: int
    revision_id: str
    source_ref: str
    source_sha256: str

    def __post_init__(self) -> None:
        """Validate scheduled-release identity, dates, timestamps, and source digest.

        Raises:
            ValueError: If identity fields, the effective date, a timestamp, or the
                source digest is invalid.
        """
        _validate_release_identity(
            self.release_id, self.category, self.revision_id, self.source_ref
        )
        _validate_effective_date(self.effective_date)
        _validate_release_ns("published_at_ns", self.published_at_ns)
        if self.scheduled_ns is not None:
            _validate_release_ns("scheduled_ns", self.scheduled_ns)
        _validate_release_sha256(self.source_sha256)


@dataclass(frozen=True, slots=True)
class ObservedReleaseTime:
    """One actual release time with its later observation/publication timestamp."""

    release_id: str
    category: str
    effective_date: str
    actual_ns: int
    observed_at_ns: int
    revision_id: str
    source_ref: str
    source_sha256: str

    def __post_init__(self) -> None:
        """Validate observed-release provenance and require observation after occurrence.

        Raises:
            ValueError: If identity fields, dates, timestamps, or the source digest are
                invalid, or the observation time precedes the actual release.
        """
        _validate_release_identity(
            self.release_id, self.category, self.revision_id, self.source_ref
        )
        _validate_effective_date(self.effective_date)
        _validate_release_ns("actual_ns", self.actual_ns)
        _validate_release_ns("observed_at_ns", self.observed_at_ns)
        if self.observed_at_ns < self.actual_ns:
            raise ValueError("actual release cannot be observed before it occurs")
        _validate_release_sha256(self.source_sha256)


_ReleaseTime = TypeVar("_ReleaseTime", ScheduledReleaseTime, ObservedReleaseTime)


@dataclass(frozen=True, slots=True)
class MacroReleaseCalendar:
    """Versioned scheduled and observed times with point-in-time selection."""

    scheduled: tuple[ScheduledReleaseTime, ...] = ()
    observed: tuple[ObservedReleaseTime, ...] = ()

    def __post_init__(self) -> None:
        """Reject duplicate revision ids within each release-time collection.

        Raises:
            ValueError: If a release has duplicate revision IDs in scheduled or observed
                records.
        """
        scheduled_keys = [(item.release_id, item.revision_id) for item in self.scheduled]
        observed_keys = [(item.release_id, item.revision_id) for item in self.observed]
        if len(set(scheduled_keys)) != len(scheduled_keys):
            raise ValueError("scheduled release revision ids must be unique per release")
        if len(set(observed_keys)) != len(observed_keys):
            raise ValueError("observed release revision ids must be unique per release")

    @property
    def content_sha256(self) -> str:
        """Return the stable digest covering all scheduled and observed revisions.

        Returns:
            Lowercase SHA-256 digest of all rows in canonical order.
        """
        payload = {
            "scheduled": [
                asdict(item)
                for item in sorted(
                    self.scheduled,
                    key=lambda value: (value.release_id, value.published_at_ns, value.revision_id),
                )
            ],
            "observed": [
                asdict(item)
                for item in sorted(
                    self.observed,
                    key=lambda value: (value.release_id, value.observed_at_ns, value.revision_id),
                )
            ],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def scheduled_as_of(self, as_of_ns: int) -> tuple[ScheduledReleaseTime, ...]:
        """Return the latest published schedule revision for each release.

        Args:
            as_of_ns: UTC nanosecond time through which schedule publications are known.

        Returns:
            Latest eligible schedule row for each release, ordered by effective date and
            release identifier. Releases with no published row are omitted.

        Raises:
            ValueError: If ``as_of_ns`` is invalid or equally recent revisions conflict.
        """
        _validate_release_ns("as_of_ns", as_of_ns)
        latest = _latest_revision(
            (item for item in self.scheduled if item.published_at_ns <= as_of_ns),
            publication_time=lambda item: item.published_at_ns,
        )
        return tuple(
            sorted(latest.values(), key=lambda item: (item.effective_date, item.release_id))
        )

    def observed_as_of(self, as_of_ns: int) -> tuple[ObservedReleaseTime, ...]:
        """Return actual release observations available by the requested instant.

        Args:
            as_of_ns: UTC nanosecond time through which observations are known.

        Returns:
            Latest eligible observation row for each release, ordered by effective date
            and release identifier. Releases with no observed row are omitted.

        Raises:
            ValueError: If ``as_of_ns`` is invalid or equally recent revisions conflict.
        """
        _validate_release_ns("as_of_ns", as_of_ns)
        latest = _latest_revision(
            (item for item in self.observed if item.observed_at_ns <= as_of_ns),
            publication_time=lambda item: item.observed_at_ns,
        )
        return tuple(
            sorted(latest.values(), key=lambda item: (item.effective_date, item.release_id))
        )


def load_macro_release_calendar(path: str | Path) -> MacroReleaseCalendar:
    """Load a versioned futures release file without filling unknown event times.

    Args:
        path: YAML file containing scheduled and observed release revisions.

    Returns:
        Validated calendar retaining each row's publication or observation time.

    Raises:
        OSError: If ``path`` cannot be read.
        ValueError: If YAML, schema fields, row fields, timestamps, or provenance are
            invalid.
    """
    try:
        document = yaml.safe_load(Path(path).read_bytes())
    except yaml.YAMLError as exc:
        raise ValueError("futures release calendar is not valid YAML") from exc
    if not isinstance(document, Mapping) or set(document) != {"schema", "scheduled", "observed"}:
        raise ValueError(
            "futures release calendar must contain only schema, scheduled, and observed"
        )
    if document["schema"] != FUTURES_RELEASE_CALENDAR_SCHEMA:
        raise ValueError(f"unsupported futures release-calendar schema: {document['schema']!r}")
    scheduled_fields = {
        "release_id",
        "category",
        "effective_date",
        "scheduled_ns",
        "published_at_ns",
        "revision_id",
        "source_ref",
        "source_sha256",
    }
    observed_fields = {
        "release_id",
        "category",
        "effective_date",
        "actual_ns",
        "observed_at_ns",
        "revision_id",
        "source_ref",
        "source_sha256",
    }
    scheduled = _parse_release_rows(
        document["scheduled"],
        scheduled_fields,
        lambda values: ScheduledReleaseTime(**values),
    )
    observed = _parse_release_rows(
        document["observed"],
        observed_fields,
        lambda values: ObservedReleaseTime(**values),
    )
    return MacroReleaseCalendar(scheduled, observed)


def _parse_release_rows(
    records: Any,
    required_fields: set[str],
    factory: Callable[[dict[str, Any]], _ReleaseTime],
) -> tuple[_ReleaseTime, ...]:
    """Parse strict immutable release rows from the versioned YAML document.

    Args:
        records: Raw sequence of schedule or observation rows from the YAML document.
        required_fields: Exact field names required on every row.
        factory: Constructor that validates a mapping and returns one release record.

    Returns:
        Tuple of validated immutable release records in input order.

    Raises:
        ValueError: If rows are not a list, have the wrong fields, or fail validation.
    """
    if not isinstance(records, list):
        raise ValueError("futures release calendar rows must be lists")
    rows: list[_ReleaseTime] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != required_fields:
            raise ValueError(f"release calendar row {position} has invalid fields")
        try:
            rows.append(factory(cast(dict[str, Any], dict(record))))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"release calendar row {position} is invalid: {exc}") from exc
    return tuple(rows)


def _latest_revision(
    rows: Iterable[_ReleaseTime],
    *,
    publication_time: Callable[[_ReleaseTime], int],
) -> dict[str, _ReleaseTime]:
    """Select a unique latest revision per release id.

    Args:
        rows: Release rows already filtered to their point-in-time availability cutoff.
        publication_time: Accessor for the row's publication or observation timestamp.

    Returns:
        Mapping from release ID to its latest available revision.

    Raises:
        ValueError: If different rows for one release share the latest availability time.
    """
    latest: dict[str, _ReleaseTime] = {}
    for row in rows:
        release_id = row.release_id
        previous = latest.get(release_id)
        if previous is None or publication_time(row) > publication_time(previous):
            latest[release_id] = row
        elif publication_time(row) == publication_time(previous) and row != previous:
            raise ValueError(f"ambiguous release revisions for {release_id!r}")
    return latest


def _validate_release_identity(*values: str) -> None:
    """Validate required calendar identity fields.

    Args:
        *values: Identity and source-reference strings that must be canonical and
            non-empty.

    Raises:
        ValueError: If any string is empty or has surrounding whitespace.
    """
    if any(not value or value.strip() != value for value in values):
        raise ValueError(
            "release identities and source references must be non-empty canonical strings"
        )


def _validate_effective_date(value: str) -> None:
    """Validate one canonical ISO effective date.

    Args:
        value: Date text expected in ``YYYY-MM-DD`` form.

    Raises:
        ValueError: If ``value`` is not a canonical ISO date.
    """
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid release effective date: {value!r}") from exc
    if parsed.isoformat() != value:
        raise ValueError("release effective dates must use YYYY-MM-DD")


def _validate_release_ns(name: str, value: int) -> None:
    """Validate one UTC nanosecond timestamp.

    Args:
        name: Timestamp field name included in any error message.
        value: Candidate non-negative signed-64-bit UTC timestamp in nanoseconds.

    Raises:
        ValueError: If ``value`` is not an integer in the supported timestamp range.
    """
    if type(value) is not int or not 0 <= value <= _I64_MAX:
        raise ValueError(f"{name} must be a non-negative signed-64-bit UTC nanosecond value")


def _validate_release_sha256(value: str) -> None:
    """Validate a lowercase source SHA-256 digest.

    Args:
        value: Candidate lowercase 64-character hexadecimal source digest.

    Raises:
        ValueError: If ``value`` is not a lowercase SHA-256 hex digest.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("source_sha256 must be a lowercase SHA-256 digest")


def _unfold(text: str) -> list[str]:
    """Undo iCalendar line folding and split into logical content lines.

    Args:
        text: Raw iCalendar document text.

    Returns:
        Logical content lines, with folded continuations joined.
    """
    lines: list[str] = []
    for raw in text.splitlines():
        if raw[:1] in (" ", "\t") and lines:
            lines[-1] += raw[1:]
        else:
            lines.append(raw)
    return lines


def _unescape(value: str) -> str:
    """Decode the iCalendar text escapes used in SUMMARY values.

    Args:
        value: Escaped text from a content line.

    Returns:
        The unescaped text.
    """
    return value.replace("\\,", ",").replace("\\;", ";").replace("\\n", " ").replace("\\\\", "\\")


def _parse_dtstart(name_params: str, value: str) -> datetime:
    """Return the event start as an aware UTC datetime.

    Args:
        name_params: The property name and parameters, for example ``DTSTART;TZID=...``.
        value: The raw DTSTART value.

    Returns:
        The start time in UTC.

    Raises:
        ValueError: When the value has an unsupported format or no time zone.
    """
    match = re.fullmatch(r"(\d{8})T(\d{6})(Z?)", value)
    if match is None:
        raise ValueError(f"unsupported DTSTART value: {value!r}")
    naive = datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")
    if match.group(3) == "Z":
        return naive.replace(tzinfo=UTC)
    tz_match = re.search(r"TZID=([^;:]+)", name_params)
    if tz_match is None:
        raise ValueError(f"DTSTART without UTC marker or TZID: {value!r}")
    return naive.replace(tzinfo=ZoneInfo(tz_match.group(1))).astimezone(UTC)


def parse_ics(text: str) -> list[tuple[datetime, str]]:
    """Return (UTC start, summary) for every VEVENT in an iCalendar document.

    Args:
        text: Raw iCalendar document text.

    Returns:
        One (start, summary) pair per complete VEVENT.
    """
    events: list[tuple[datetime, str]] = []
    start: datetime | None = None
    summary: str | None = None
    for line in _unfold(text):
        if line == "BEGIN:VEVENT":
            start, summary = None, None
        elif line == "END:VEVENT":
            if start is not None and summary is not None:
                events.append((start, summary))
        elif line.startswith("DTSTART"):
            name, _, value = line.partition(":")
            start = _parse_dtstart(name, value.strip())
        elif line.startswith("SUMMARY"):
            _, _, value = line.partition(":")
            summary = _unescape(value.strip())
    return events


def classify(summary: str) -> str | None:
    """Return the USD high-impact category for a release summary, or None to skip it.

    Args:
        summary: The release summary text.

    Returns:
        The category name, or None when the release is not kept.
    """
    for category, pattern in _KEEP_PATTERNS:
        if pattern.search(summary):
            return category
    return None


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of a file's bytes.

    Args:
        path: File to hash.

    Returns:
        The hexadecimal digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events_from_ics(path: Path, source: str) -> list[CalendarEvent]:
    """Parse one downloaded feed and keep its USD high-impact releases.

    Args:
        path: Downloaded iCalendar file.
        source: URL or label recorded as the provenance of each row.

    Returns:
        Calendar events for the kept releases.
    """
    digest = _sha256(path)
    rows: list[CalendarEvent] = []
    for start, summary in parse_ics(path.read_text(encoding="utf-8", errors="replace")):
        category = classify(summary)
        if category is not None:
            rows.append(CalendarEvent(start, category, summary, source, digest))
    return rows


def fomc_events(statement_time: str = FOMC_STATEMENT_TIME) -> list[CalendarEvent]:
    """Legacy FOMC rows at ``statement_time`` ET, marked as assumed.

    Futures consumers must use :class:`MacroReleaseCalendar` and supply official schedule
    revisions with publication provenance; this helper does not meet that contract.

    Args:
        statement_time: Assumed statement time as ``HH:MM`` in America/New_York.

    Returns:
        One calendar event per FOMC statement date.
    """
    hour, minute = (int(part) for part in statement_time.split(":"))
    rows: list[CalendarEvent] = []
    for day in FOMC_STATEMENT_DATES:
        local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=ET)
        rows.append(
            CalendarEvent(
                local.astimezone(UTC),
                "FOMC",
                f"FOMC statement (time assumed {statement_time} ET)",
                FOMC_SOURCE,
                "",
            )
        )
    return rows


def write_calendar(events: Iterable[CalendarEvent], out: Path, retrieved_on: str) -> int:
    """Write events sorted by time as CSV.

    Args:
        events: Events to write.
        out: CSV path; parent directories are created.
        retrieved_on: Retrieval date recorded on every row.

    Returns:
        The number of rows written.
    """
    rows = sorted(events, key=lambda event: event.utc_time)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["utc_time", "category", "summary", "source", "source_sha256", "retrieved_on"]
        )
        for event in rows:
            writer.writerow(
                [
                    event.utc_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    event.category,
                    event.summary,
                    event.source,
                    event.source_sha256,
                    retrieved_on,
                ]
            )
    return len(rows)


def blackout_mask(
    bar_times: Iterable[datetime],
    release_times: Iterable[datetime],
    *,
    minutes_before: int,
    minutes_after: int,
) -> list[bool]:
    """True for each bar whose start falls within the blackout window of any release.

    Uses only the release schedule, which is published in advance.

    Args:
        bar_times: Bar start times, timezone-aware.
        release_times: Scheduled release times, timezone-aware.
        minutes_before: Blackout length before each release, in minutes.
        minutes_after: Blackout length after each release, in minutes.

    Returns:
        One flag per bar, True when the bar is blacked out.
    """
    from bisect import bisect_left, bisect_right

    releases = sorted(release_times)
    before = minutes_before * 60
    after = minutes_after * 60
    mask: list[bool] = []
    for bar in bar_times:
        ts = bar.timestamp()
        lo = bisect_left(releases, datetime.fromtimestamp(ts - after, UTC))
        hi = bisect_right(releases, datetime.fromtimestamp(ts + before, UTC))
        mask.append(hi > lo)
    return mask


def main(argv: list[str] | None = None) -> int:
    """Build the USD calendar CSV from the given sources and return the exit code.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` when None.

    Returns:
        Zero on success.
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bea-ics", type=Path, required=True)
    parser.add_argument(
        "--fred-json",
        type=Path,
        default=None,
        help="Saved FRED release-dates response (market_data.news.fred), used for the BLS releases.",
    )
    parser.add_argument(
        "--bls-ics",
        type=Path,
        default=None,
        help="BLS calendar downloaded by hand from bls.gov (scripted access is refused).",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retrieved-on", default=date.today().isoformat())
    args = parser.parse_args(argv)
    from market_data.news.fred import events_from_fred_json

    events = [
        *events_from_ics(
            args.bea_ics, "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics"
        ),
        *(
            events_from_ics(args.bls_ics, "https://www.bls.gov/schedule/news_release/bls.ics")
            if args.bls_ics is not None
            else []
        ),
        *(events_from_fred_json(args.fred_json) if args.fred_json is not None else []),
        *fomc_events(),
    ]
    count = write_calendar(events, args.out, args.retrieved_on)
    print(f"wrote {count} USD high-impact events to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
