from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from market_data.futures.calendar import (
    SessionBreak,
    VenueCalendar,
    VenueCalendarRevision,
    VenueSession,
    load_venue_calendar,
    local_datetime_to_utc_ns,
    source_payload_sha256,
)
from market_data.transforms.align import (
    align_timeframes,
    source_print_availability_times,
    venue_timeframe_close_times,
)
from market_data.transforms.session_schedule import load_futures_session_calendar
from market_data.transforms.sessions import venue_session_mask

_SOURCE_SHA256 = "a" * 64


def _revision(
    revision_id: str,
    published_at_ns: int,
    *,
    open_ns: int = 10_000,
    close_ns: int = 21_000,
    breaks: tuple[SessionBreak, ...] = (),
) -> VenueCalendarRevision:
    return VenueCalendarRevision(
        calendar_id="FIXTURE.venue.v1",
        timezone_id="UTC",
        revision_id=revision_id,
        source_ref=f"fixture:{revision_id}",
        source_sha256=_SOURCE_SHA256,
        published_at_ns=published_at_ns,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(
            VenueSession(
                session_date="1970-01-01",
                open_ns=open_ns,
                close_ns=close_ns,
                breaks=breaks,
            ),
        ),
    )


def _calendar_for_sessions(sessions: tuple[VenueSession, ...]) -> VenueCalendar:
    first_date = sessions[0].session_date
    last_date = (date.fromisoformat(sessions[-1].session_date) + timedelta(days=1)).isoformat()
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.alignment.v1",
        timezone_id="UTC",
        revision_id="alignment-r1",
        source_ref="fixture:alignment",
        source_sha256=_SOURCE_SHA256,
        published_at_ns=0,
        effective_from_date=first_date,
        effective_to_date=last_date,
        sessions=sessions,
    )
    return VenueCalendar((revision,))


def test_calendar_lookup_uses_only_a_published_revision() -> None:
    old = _revision("r1", 1_000, close_ns=21_000)
    corrected = _revision("r2", 15_000, close_ns=18_000)
    calendar = VenueCalendar((corrected, old))

    before_publication = calendar.resolve_session("1970-01-01", 14_999)
    after_publication = calendar.resolve_session("1970-01-01", 15_000)

    assert before_publication.revision.revision_id == "r1"
    assert before_publication.session.close_ns == 21_000
    assert after_publication.revision.revision_id == "r2"
    assert after_publication.session.close_ns == 18_000
    assert calendar.content_sha256 != old.content_sha256


def test_captured_revision_is_unavailable_before_local_capture() -> None:
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.venue.v1",
        timezone_id="UTC",
        revision_id="captured-r1",
        source_ref="artifact:calendar/r1.yaml",
        source_sha256=_SOURCE_SHA256,
        published_at_ns=2_000,
        source_published_at_ns=None,
        captured_at_ns=2_000,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(_revision("base", 1).sessions[0],),
    )
    calendar = VenueCalendar((revision,))

    with pytest.raises(KeyError, match="published by 1999"):
        calendar.resolve_session("1970-01-01", 1_999)
    assert calendar.resolve_session("1970-01-01", 2_000).revision == revision


def test_source_publication_time_remains_nullable_and_separate_from_capture() -> None:
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.venue.v1",
        timezone_id="UTC",
        revision_id="captured-r1",
        source_ref="artifact:calendar/r1.yaml",
        source_sha256=_SOURCE_SHA256,
        published_at_ns=2_000,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(_revision("base", 1).sessions[0],),
        captured_at_ns=2_000,
    )

    assert revision.source_published_at_ns is None
    assert revision.captured_at_ns == revision.published_at_ns == 2_000


def test_calendar_source_digest_rejects_tampered_payload() -> None:
    payload = b"calendar revision bytes"
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.venue.v1",
        timezone_id="UTC",
        revision_id="captured-r1",
        source_ref="artifact:calendar/r1.yaml",
        source_sha256=source_payload_sha256(payload),
        published_at_ns=2_000,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(_revision("base", 1).sessions[0],),
        captured_at_ns=2_000,
    )

    revision.validate_source_payload(payload)
    with pytest.raises(ValueError, match="does not match source_sha256"):
        revision.validate_source_payload(b"changed calendar revision bytes")


def test_calendar_source_publication_cannot_follow_capture() -> None:
    with pytest.raises(ValueError, match="cannot be later than local capture"):
        VenueCalendarRevision(
            calendar_id="FIXTURE.venue.v1",
            timezone_id="UTC",
            revision_id="captured-r1",
            source_ref="artifact:calendar/r1.yaml",
            source_sha256=_SOURCE_SHA256,
            published_at_ns=2_002,
            source_published_at_ns=2_001,
            captured_at_ns=2_000,
            effective_from_date="1970-01-01",
            effective_to_date="1970-01-02",
            sessions=(_revision("base", 1).sessions[0],),
        )


def test_calendar_availability_cannot_precede_source_publication_without_capture() -> None:
    with pytest.raises(ValueError, match="cannot precede source publication"):
        VenueCalendarRevision(
            calendar_id="FIXTURE.venue.v1",
            timezone_id="UTC",
            revision_id="published-r1",
            source_ref="artifact:calendar/r1.yaml",
            source_sha256=_SOURCE_SHA256,
            published_at_ns=2_000,
            source_published_at_ns=2_001,
            effective_from_date="1970-01-01",
            effective_to_date="1970-01-02",
            sessions=(_revision("base", 1).sessions[0],),
        )


def test_later_calendar_revision_does_not_change_earlier_session_masks() -> None:
    original = VenueCalendar((_revision("r1", 1_000),))
    revised = VenueCalendar((_revision("r1", 1_000), _revision("r2", 15_000, close_ns=18_000)))
    index = pd.DatetimeIndex([10_500, 14_000, 18_500], tz="UTC")

    original_mask = venue_session_mask(index[:2], original)
    revised_mask = venue_session_mask(index, revised)

    assert revised_mask[:2].tolist() == original_mask.tolist() == [True, True]
    assert revised_mask.tolist() == [True, True, False]
    assert len(revised_mask) == len(index)


def test_session_mask_and_alignment_respect_breaks_and_early_close() -> None:
    calendar = VenueCalendar(
        (
            _revision(
                "r1",
                1_000,
                open_ns=10_000_000_000_000,
                close_ns=18_000_000_000_000,
                breaks=(SessionBreak(16_800_000_000_000, 17_200_000_000_000),),
            ),
        )
    )
    index = pd.DatetimeIndex(
        [16_500_000_000_000, 17_000_000_000_000, 17_999_000_000_000, 18_000_000_000_000],
        tz="UTC",
    )
    bars = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=index)

    eligibility = venue_session_mask(index, calendar)
    availability = venue_timeframe_close_times(bars, "M1", calendar)

    assert eligibility.tolist() == [True, False, True, False]
    assert availability.iloc[0] == pd.Timestamp(16_560_000_000_000, unit="ns", tz="UTC")
    assert pd.isna(availability.iloc[1])
    assert pd.isna(availability.iloc[2])
    assert pd.isna(availability.iloc[3])
    assert len(bars) == len(eligibility)


def test_venue_alignment_drops_htf_bar_straddling_session_break() -> None:
    session = VenueSession(
        session_date="2025-01-06",
        open_ns=int(pd.Timestamp("2025-01-06 09:00", tz="UTC").value),
        close_ns=int(pd.Timestamp("2025-01-06 17:00", tz="UTC").value),
        breaks=(
            SessionBreak(
                int(pd.Timestamp("2025-01-06 10:30", tz="UTC").value),
                int(pd.Timestamp("2025-01-06 11:30", tz="UTC").value),
            ),
        ),
    )
    calendar = _calendar_for_sessions((session,))
    bar_open = pd.Timestamp("2025-01-06 10:00", tz="UTC")
    break_start = pd.Timestamp("2025-01-06 10:30", tz="UTC")
    bars = pd.DataFrame(
        {"open": [100.0], "high": [999.0], "low": [1.0], "close": [500.0], "volume": [20.0]},
        index=pd.DatetimeIndex([bar_open]),
    )
    m1_index = pd.DatetimeIndex(
        [
            pd.Timestamp("2025-01-06 10:29", tz="UTC"),
            break_start,
            pd.Timestamp("2025-01-06 11:30", tz="UTC"),
            pd.Timestamp("2025-01-06 11:31", tz="UTC"),
        ]
    )

    availability = venue_timeframe_close_times(bars, "H1", calendar)
    aligned = align_timeframes(
        pd.DataFrame(index=m1_index),
        {"H1": bars},
        availability_times={"H1": availability},
    )

    htf_columns = [f"H1_{column}" for column in bars.columns]
    assert (
        aligned.reindex(index=pd.DatetimeIndex([break_start]), columns=htf_columns)
        .isna()
        .all()
        .all()
    )
    assert pd.isna(availability.iloc[0])


def test_venue_alignment_drops_d1_bucket_spanning_session_close_and_reopen() -> None:
    first_session = VenueSession(
        "2025-01-06",
        int(pd.Timestamp("2025-01-05 17:00", tz="UTC").value),
        int(pd.Timestamp("2025-01-06 16:00", tz="UTC").value),
    )
    reopened_session = VenueSession(
        "2025-01-07",
        int(pd.Timestamp("2025-01-06 17:00", tz="UTC").value),
        int(pd.Timestamp("2025-01-07 16:00", tz="UTC").value),
    )
    calendar = _calendar_for_sessions((first_session, reopened_session))
    bucket_open = pd.Timestamp("2025-01-06 00:00", tz="UTC")
    first_close = pd.Timestamp("2025-01-06 16:00", tz="UTC")
    reopen = pd.Timestamp("2025-01-06 17:00", tz="UTC")
    bucket_close = pd.Timestamp("2025-01-07 00:00", tz="UTC")
    bars = pd.DataFrame(
        {"open": [100.0], "high": [999.0], "low": [1.0], "close": [500.0], "volume": [20.0]},
        index=pd.DatetimeIndex([bucket_open]),
    )
    m1_index = pd.DatetimeIndex(
        [
            first_close - pd.Timedelta(minutes=1),
            first_close,
            reopen,
            bucket_close - pd.Timedelta(minutes=1),
            bucket_close,
        ]
    )

    availability = venue_timeframe_close_times(bars, "D1", calendar)
    aligned = align_timeframes(
        pd.DataFrame(index=m1_index),
        {"D1": bars},
        availability_times={"D1": availability},
    )

    htf_columns = [f"D1_{column}" for column in bars.columns]
    assert aligned.loc[aligned.index < bucket_close, htf_columns].isna().all().all()
    assert pd.isna(availability.iloc[0])


def test_session_as_of_array_must_match_bar_count() -> None:
    calendar = VenueCalendar((_revision("r1", 1_000),))
    index = pd.DatetimeIndex([10_500, 11_000], tz="UTC")

    with pytest.raises(ValueError, match="one timestamp per index row"):
        venue_session_mask(index, calendar, as_of_ns=[10_500])


def test_overnight_session_resolves_by_trading_date_not_local_open_date() -> None:
    opening = int(pd.Timestamp("1970-01-01 23:00", tz="UTC").value)
    closing = int(pd.Timestamp("1970-01-02 22:00", tz="UTC").value)
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.overnight.v1",
        timezone_id="UTC",
        revision_id="r1",
        source_ref="fixture:overnight",
        source_sha256=_SOURCE_SHA256,
        published_at_ns=1,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-03",
        sessions=(VenueSession("1970-01-02", opening, closing),),
    )
    calendar = VenueCalendar((revision,))
    index = pd.DatetimeIndex(["1970-01-01 23:30"], tz="UTC")

    mask = venue_session_mask(index, calendar)
    timestamp_ns = int(index.to_numpy(dtype="datetime64[ns]").view("int64")[0])
    resolved = calendar.resolve_timestamp(timestamp_ns, timestamp_ns)

    assert mask.tolist() == [True]
    assert resolved.session.session_date == "1970-01-02"


def test_explicit_holiday_exception_is_ineligible() -> None:
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.holiday.v1",
        timezone_id="UTC",
        revision_id="r1",
        source_ref="fixture:holiday",
        source_sha256=_SOURCE_SHA256,
        published_at_ns=1,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(VenueSession("1970-01-01", None, None, closed_reason="fixture closure"),),
    )
    calendar = VenueCalendar((revision,))
    index = pd.DatetimeIndex([10_500], tz="UTC")

    assert venue_session_mask(index, calendar).tolist() == [False]


def test_dst_conversion_requires_fold_and_rejects_nonexistent_local_times() -> None:
    ambiguous = datetime(2025, 11, 2, 1, 30)
    first = local_datetime_to_utc_ns(ambiguous, "America/New_York", fold=0)
    second = local_datetime_to_utc_ns(ambiguous, "America/New_York", fold=1)

    assert second - first == 3_600_000_000_000
    with pytest.raises(ValueError, match="requires fold"):
        local_datetime_to_utc_ns(ambiguous, "America/New_York")
    with pytest.raises(ValueError, match="does not exist"):
        local_datetime_to_utc_ns(datetime(2025, 3, 9, 2, 30), "America/New_York")


def test_calendar_file_loader_preserves_the_legacy_broker_schedule_contract(tmp_path: Path) -> None:
    path = tmp_path / "venue.yaml"
    path.write_text(
        """schema: futures-venue-calendar.v1
calendar_id: FIXTURE.venue.v1
revisions:
  - timezone_id: UTC
    revision_id: r1
    source_ref: fixture:r1
    source_sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    published_at_ns: 1000
    effective_from_date: '1970-01-01'
    effective_to_date: '1970-01-02'
    sessions:
      - session_date: '1970-01-01'
        open_ns: 10000
        close_ns: 21000
        breaks: []
        closed_reason: null
""",
        encoding="utf-8",
    )

    loaded = load_venue_calendar(path)
    adapted = load_futures_session_calendar(path)

    assert loaded.content_sha256 == adapted.content_sha256
    assert loaded.resolve_session("1970-01-01", 1_000).session.open_ns == 10_000


def test_calendar_file_loader_rejects_unknown_schema(tmp_path: Path) -> None:
    path = tmp_path / "venue.yaml"
    path.write_text("schema: futures-venue-calendar.v2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported venue-calendar schema"):
        load_venue_calendar(path)


def test_source_print_availability_delays_intraday_and_d1_until_final_print() -> None:
    # The H1 bucket spans the 10:30-10:45 maintenance break and includes prints on each side.
    h1_open = pd.Timestamp("2025-01-06 10:00", tz="UTC")
    h1 = pd.DataFrame({"close": [5.0]}, index=pd.DatetimeIndex([h1_open]))
    m1_index = pd.DatetimeIndex(
        [
            pd.Timestamp("2025-01-06 10:29", tz="UTC"),
            pd.Timestamp("2025-01-06 10:45", tz="UTC"),
        ]
    )
    m1_available = pd.Series(
        [pd.Timestamp("2025-01-06 10:30", tz="UTC"), pd.Timestamp("2025-01-06 10:46", tz="UTC")],
        index=m1_index,
    )
    complete = pd.Series(True, index=m1_index)
    availability = source_print_availability_times(h1, "H1", m1_available, source_complete=complete)
    spine = pd.DataFrame(
        index=pd.DatetimeIndex(
            [
                pd.Timestamp("2025-01-06 10:45", tz="UTC"),
                pd.Timestamp("2025-01-06 10:46", tz="UTC"),
            ]
        )
    )
    aligned = align_timeframes(spine, {"H1": h1}, availability_times={"H1": availability})
    assert pd.isna(aligned.loc[spine.index[0], "H1_close"])
    assert aligned.loc[spine.index[1], "H1_close"] == 5.0

    # The D1 bucket spans a session close/reopen; its later source row controls release.
    d1_open = pd.Timestamp("2025-01-06 00:00", tz="UTC")
    d1 = pd.DataFrame({"close": [10.0]}, index=pd.DatetimeIndex([d1_open]))
    d1_sources = pd.DatetimeIndex(
        [
            pd.Timestamp("2025-01-06 15:59", tz="UTC"),
            pd.Timestamp("2025-01-06 17:00", tz="UTC"),
        ]
    )
    d1_available = pd.Series(
        [d1_sources[0] + pd.Timedelta(minutes=1), d1_sources[1] + pd.Timedelta(minutes=2)],
        index=d1_sources,
    )
    d1_complete = pd.Series(True, index=d1_sources)
    d1_close = source_print_availability_times(d1, "D1", d1_available, source_complete=d1_complete)
    d1_spine = pd.DataFrame(
        index=pd.DatetimeIndex(
            [
                pd.Timestamp("2025-01-06 17:01", tz="UTC"),
                pd.Timestamp("2025-01-06 17:02", tz="UTC"),
            ]
        )
    )
    d1_aligned = align_timeframes(d1_spine, {"D1": d1}, availability_times={"D1": d1_close})
    assert pd.isna(d1_aligned.loc[d1_spine.index[0], "D1_close"])
    assert d1_aligned.loc[d1_spine.index[1], "D1_close"] == 10.0


def test_source_print_availability_fails_closed_for_unknown_completeness() -> None:
    source_index = pd.date_range("2025-01-06 10:00", periods=2, freq="min", tz="UTC")
    bars = pd.DataFrame({"close": [2.0]}, index=source_index[:1])
    available = pd.Series(source_index + pd.Timedelta(minutes=1), index=source_index)
    complete = pd.Series([True, False], index=source_index)

    result = source_print_availability_times(bars, "M3", available, source_complete=complete)

    assert pd.isna(result.iloc[0])


@pytest.mark.parametrize("malformed", ["False", "True", 0, 1, None])
def test_source_print_availability_rejects_non_boolean_completeness(malformed) -> None:
    source_index = pd.date_range("2025-01-06 10:00", periods=2, freq="min", tz="UTC")
    bars = pd.DataFrame({"close": [2.0]}, index=source_index[:1])
    available = pd.Series(source_index + pd.Timedelta(minutes=1), index=source_index)
    complete = pd.Series([True, malformed], index=source_index, dtype="object")

    result = source_print_availability_times(bars, "M3", available, source_complete=complete)

    assert pd.isna(result.iloc[0])
