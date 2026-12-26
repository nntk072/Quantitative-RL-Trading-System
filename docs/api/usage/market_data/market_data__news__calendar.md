# Market data · `news.calendar`

This page contains 12 public callable records owned by `market_data.news.calendar`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CalendarEvent`

**Kind:** class · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** One high-impact USD release.

**Exact API:** {py:obj}`market_data.news.calendar.CalendarEvent` · **Source:** [market_data/news/calendar.py:66](../../../../market_data/news/calendar.py#L66)

**Observed usage:**

1. [test fixture: `_event`](../../../../tests/unit/market_data/test_news_calendar_cli_contract.py#L15)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _event(category: str, source: str) -> CalendarEvent:
    minute_offset = {"NFP": 3, "CPI": 2, "PCE": 1, "FOMC": 0}[category]
    return CalendarEvent(
        utc_time=datetime(2026, 1, 5, 13, 30, tzinfo=UTC) + timedelta(minutes=minute_offset),
        category=category,
        summary=f"{category} release",
        source=source,
        source_sha256=hashlib.sha256(category.encode("utf-8")).hexdigest(),
    )
```

2. [production caller: `events_from_ics`](../../../../market_data/news/calendar.py#L536)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def events_from_ics(path: Path, source: str) -> list[CalendarEvent]:
    digest = _sha256(path)
    rows: list[CalendarEvent] = []
    for start, summary in parse_ics(path.read_text(encoding="utf-8", errors="replace")):
        category = classify(summary)
        if category is not None:
            rows.append(CalendarEvent(start, category, summary, source, digest))
    return rows
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `MacroReleaseCalendar`

**Kind:** class · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Versioned scheduled and observed times with point-in-time selection.

**Exact API:** {py:obj}`market_data.news.calendar.MacroReleaseCalendar` · **Source:** [market_data/news/calendar.py:141](../../../../market_data/news/calendar.py#L141)

**Observed usage:**

1. [test fixture: `test_versioned_release_calendar_resolves_scheduled_and_observed_times_as_of`](../../../../tests/unit/market_data/test_news_calendar.py#L147)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        observed_at_ns=2_200,
        revision_id="observed-r1",
        source_ref="fixture:observed",
        source_sha256="c" * 64,
    )
    calendar = MacroReleaseCalendar((first, corrected), (observed,))

    before_correction = calendar.scheduled_as_of(1_499)
    after_correction = calendar.scheduled_as_of(1_500)

    assert before_correction[0].scheduled_ns == 1_000
# … caller assertions omitted …
```

2. [test fixture: `test_release_calendar_refuses_ambiguous_revision_publication_times`](../../../../tests/unit/market_data/test_news_calendar.py#L175)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
        for revision_id, scheduled_ns in (("schedule-r1", 1_000), ("schedule-r2", 2_000))
    )

    with pytest.raises(ValueError, match="ambiguous release revisions"):
        MacroReleaseCalendar(records).scheduled_as_of(500)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `ObservedReleaseTime`

**Kind:** class · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** One actual release time with its later observation/publication timestamp.

**Exact API:** {py:obj}`market_data.news.calendar.ObservedReleaseTime` · **Source:** [market_data/news/calendar.py:107](../../../../market_data/news/calendar.py#L107)

**Observed usage:**

1. [test fixture: `test_versioned_release_calendar_resolves_scheduled_and_observed_times_as_of`](../../../../tests/unit/market_data/test_news_calendar.py#L137)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        published_at_ns=1_500,
        revision_id="schedule-r2",
        source_ref="fixture:schedule-correction",
        source_sha256="b" * 64,
    )
    observed = ObservedReleaseTime(
        release_id="fixture-release",
        category="TEST",
        effective_date="2026-12-18",
        actual_ns=2_100,
        observed_at_ns=2_200,
        revision_id="observed-r1",
        source_ref="fixture:observed",
        source_sha256="c" * 64,
    )
    calendar = MacroReleaseCalendar((first, corrected), (observed,))

    before_correction = calendar.scheduled_as_of(1_499)
    after_correction = calendar.scheduled_as_of(1_500)

# … caller assertions omitted …
```

2. [test fixture: `test_actual_release_observation_does_not_backfill_earlier_blackout_rows`](../../../../tests/unit/market_data/test_news_guard.py#L328)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                source_ref="fixture:schedule",
                source_sha256="a" * 64,
            ),
        ),
        observed=(
            ObservedReleaseTime(
                release_id="fixture-release",
                category="TEST",
                effective_date="2026-01-05",
                actual_ns=int(pd.Timestamp(actual_time).value),
                observed_at_ns=int(pd.Timestamp(observed_time).value),
                revision_id="observed-r1",
                source_ref="fixture:observed",
                source_sha256="b" * 64,
            ),
        ),
    )
    bar_times = [START + timedelta(minutes=offset) for offset in range(2, 6)]
    config = _config(
        blackout_minutes_before=1,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `ScheduledReleaseTime`

**Kind:** class · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** One versioned scheduled release and the time its source made it public.

**Exact API:** {py:obj}`market_data.news.calendar.ScheduledReleaseTime` · **Source:** [market_data/news/calendar.py:77](../../../../market_data/news/calendar.py#L77)

**Observed usage:**

1. [test fixture: `test_versioned_release_calendar_resolves_scheduled_and_observed_times_as_of`](../../../../tests/unit/market_data/test_news_calendar.py#L117)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_versioned_release_calendar_resolves_scheduled_and_observed_times_as_of() -> None:
    first = ScheduledReleaseTime(
        release_id="fixture-release",
        category="TEST",
        effective_date="2026-12-18",
        scheduled_ns=1_000,
        published_at_ns=500,
        revision_id="schedule-r1",
        source_ref="fixture:schedule",
        source_sha256="a" * 64,
    )
    corrected = ScheduledReleaseTime(
        release_id="fixture-release",
        category="TEST",
        effective_date="2026-12-18",
        scheduled_ns=2_000,
# … caller assertions omitted …
```

2. [test fixture: `test_release_calendar_refuses_ambiguous_revision_publication_times`](../../../../tests/unit/market_data/test_news_calendar.py#L161)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_release_calendar_refuses_ambiguous_revision_publication_times() -> None:
    records = tuple(
        ScheduledReleaseTime(
            release_id="fixture-release",
            category="TEST",
            effective_date="2026-12-18",
            scheduled_ns=scheduled_ns,
            published_at_ns=500,
            revision_id=revision_id,
            source_ref="fixture:schedule",
            source_sha256="a" * 64,
        )
        for revision_id, scheduled_ns in (("schedule-r1", 1_000), ("schedule-r2", 2_000))
    )

    with pytest.raises(ValueError, match="ambiguous release revisions"):
        MacroReleaseCalendar(records).scheduled_as_of(500)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `blackout_mask`

**Kind:** function · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** True for each bar whose start falls within the blackout window of any release.

**Exact API:** {py:obj}`market_data.news.calendar.blackout_mask` · **Source:** [market_data/news/calendar.py:600](../../../../market_data/news/calendar.py#L600)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_times: Bar start times, timezone-aware.
  release_times: Scheduled release times, timezone-aware.
  minutes_before: Blackout length before each release, in minutes.
  minutes_after: Blackout length after each release, in minutes.
  ```

- **Returns:**

  ```text
  One flag per bar, True when the bar is blacked out.
  ```

**Observed usage:**

1. [test fixture: `test_blackout_window_is_inclusive_and_uses_bar_start`](../../../../tests/unit/market_data/test_news_calendar.py#L98)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_blackout_window_is_inclusive_and_uses_bar_start() -> None:
    release = datetime(2025, 2, 7, 13, 30, tzinfo=UTC)
    bars = [
        datetime(2025, 2, 7, 13, 24, tzinfo=UTC),  # 6 min before: outside
        datetime(2025, 2, 7, 13, 25, tzinfo=UTC),  # exactly 5 min before: inside
        datetime(2025, 2, 7, 13, 30, tzinfo=UTC),  # at release: inside
        datetime(2025, 2, 7, 13, 35, tzinfo=UTC),  # exactly 5 min after: inside
        datetime(2025, 2, 7, 13, 36, tzinfo=UTC),  # 6 min after: outside
    ]

    mask = blackout_mask(bars, [release], minutes_before=5, minutes_after=5)

    assert mask == [False, True, True, True, False]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `classify`

**Kind:** function · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Return the USD high-impact category for a release summary, or None to skip it.

**Exact API:** {py:obj}`market_data.news.calendar.classify` · **Source:** [market_data/news/calendar.py:494](../../../../market_data/news/calendar.py#L494)

**Inputs and outputs:**

- **Args:**

  ```text
  summary: The release summary text.
  ```

- **Returns:**

  ```text
  The category name, or None when the release is not kept.
  ```

**Observed usage:**

1. [test fixture: `test_classify_keeps_headline_releases_only`](../../../../tests/unit/market_data/test_news_calendar.py#L58)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_classify_keeps_headline_releases_only() -> None:
    assert classify("Employment Situation") == "NFP"
    assert classify("Real Earnings; CPI") == "CPI"
    assert classify("PPI") == "PPI"
    assert classify("JOLTS") == "JOLTS"
    assert classify("GDP (Advance Estimate), Q4 and Year 2025") == "GDP"
    assert classify("Personal Income and Outlays, December 2024") == "PCE"
    assert classify("Employment Situation of Veterans") is None
    assert classify("State JOLTS") is None
    assert classify("Real Earnings") is None
    assert classify("GDP by State and Personal Income by State") is None
```

2. [production caller: `events_from_ics`](../../../../market_data/news/calendar.py#L534)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def events_from_ics(path: Path, source: str) -> list[CalendarEvent]:
    digest = _sha256(path)
    rows: list[CalendarEvent] = []
    for start, summary in parse_ics(path.read_text(encoding="utf-8", errors="replace")):
        category = classify(summary)
        if category is not None:
            rows.append(CalendarEvent(start, category, summary, source, digest))
    return rows
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `events_from_ics`

**Kind:** function · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Parse one downloaded feed and keep its USD high-impact releases.

**Exact API:** {py:obj}`market_data.news.calendar.events_from_ics` · **Source:** [market_data/news/calendar.py:521](../../../../market_data/news/calendar.py#L521)

**Inputs and outputs:**

- **Args:**

  ```text
  path: Downloaded iCalendar file.
  source: URL or label recorded as the provenance of each row.
  ```

- **Returns:**

  ```text
  Calendar events for the kept releases.
  ```

**Observed usage:**

1. [test fixture: `test_events_from_ics_records_source_hash`](../../../../tests/unit/market_data/test_news_calendar.py#L74)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_events_from_ics_records_source_hash(tmp_path: Path) -> None:
    path = tmp_path / "feed.ics"
    path.write_text(SAMPLE_ICS, encoding="utf-8")

    rows = events_from_ics(path, "test-source")

    assert [row.category for row in rows] == ["NFP", "GDP"]
    assert all(len(row.source_sha256) == 64 for row in rows)
```

2. [production caller: `main`](../../../../market_data/news/calendar.py#L665)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `fomc_events`

**Kind:** function · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Legacy FOMC rows at ``statement_time`` ET, marked as assumed.

**Exact API:** {py:obj}`market_data.news.calendar.fomc_events` · **Source:** [market_data/news/calendar.py:540](../../../../market_data/news/calendar.py#L540)

**Inputs and outputs:**

- **Args:**

  ```text
  statement_time: Assumed statement time as ``HH:MM`` in America/New_York.
  ```

- **Returns:**

  ```text
  One calendar event per FOMC statement date.
  ```

**Observed usage:**

1. [test fixture: `test_fomc_statement_time_follows_daylight_saving`](../../../../tests/unit/market_data/test_news_calendar.py#L81)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fomc_statement_time_follows_daylight_saving() -> None:
    rows = {row.utc_time.date(): row.utc_time for row in fomc_events()}

    # 14:00 New York time is 19:00 UTC in winter and 18:00 UTC in summer.
    assert rows[datetime(2025, 1, 29).date()] == datetime(2025, 1, 29, 19, tzinfo=UTC)
    assert rows[datetime(2025, 6, 18).date()] == datetime(2025, 6, 18, 18, tzinfo=UTC)
```

2. [test fixture: `test_write_calendar_sorts_rows_and_records_provenance`](../../../../tests/unit/market_data/test_news_calendar.py#L104)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_write_calendar_sorts_rows_and_records_provenance(tmp_path: Path) -> None:
    events = fomc_events()[:2]
    out = tmp_path / "calendar.csv"

    count = write_calendar(list(reversed(events)), out, "2026-11-23")

    lines = out.read_text(encoding="utf-8").splitlines()
    assert count == 2
    assert lines[0].startswith("utc_time,category,summary")
    assert lines[1].startswith("2025-01-29T19:00:00Z,FOMC")
    assert lines[1].endswith(",2026-11-23")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `load_macro_release_calendar`

**Kind:** function · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Load a versioned futures release file without filling unknown event times.

**Exact API:** {py:obj}`market_data.news.calendar.load_macro_release_calendar` · **Source:** [market_data/news/calendar.py:232](../../../../market_data/news/calendar.py#L232)

**Inputs and outputs:**

- **Args:**

  ```text
  path: YAML file containing scheduled and observed release revisions.
  ```

- **Returns:**

  ```text
  Validated calendar retaining each row's publication or observation time.
  ```

- **Raises:**

  ```text
  OSError: If ``path`` cannot be read.
  ValueError: If YAML, schema fields, row fields, timestamps, or provenance are
      invalid.
  ```

**Observed usage:**

1. [test fixture: `test_futures_release_calendar_loader_preserves_unknown_times`](../../../../tests/unit/market_data/test_news_calendar.py#L196)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
observed: []
""",
        encoding="utf-8",
    )

    calendar = load_macro_release_calendar(path)

    assert calendar.scheduled_as_of(500)[0].scheduled_ns is None
    assert calendar.observed == ()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `MacroReleaseCalendar.content_sha256`

**Kind:** method · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Return the stable digest covering all scheduled and observed revisions.

**Exact API:** {py:obj}`market_data.news.calendar.MacroReleaseCalendar.content_sha256` · **Source:** [market_data/news/calendar.py:162](../../../../market_data/news/calendar.py#L162)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 digest of all rows in canonical order.
  ```

**Observed usage:**

1. [test fixture: `test_versioned_release_calendar_resolves_scheduled_and_observed_times_as_of`](../../../../tests/unit/market_data/test_news_calendar.py#L156)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert before_correction[0].scheduled_ns == 1_000
    assert after_correction[0].scheduled_ns == 2_000
    assert calendar.observed_as_of(2_199) == ()
    assert calendar.observed_as_of(2_200) == (observed,)
    assert len(calendar.content_sha256) == 64
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `MacroReleaseCalendar.observed_as_of`

**Kind:** method · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Return actual release observations available by the requested instant.

**Exact API:** {py:obj}`market_data.news.calendar.MacroReleaseCalendar.observed_as_of` · **Source:** [market_data/news/calendar.py:209](../../../../market_data/news/calendar.py#L209)

**Inputs and outputs:**

- **Args:**

  ```text
  as_of_ns: UTC nanosecond time through which observations are known.
  ```

- **Returns:**

  ```text
  Latest eligible observation row for each release, ordered by effective date
  and release identifier. Releases with no observed row are omitted.
  ```

- **Raises:**

  ```text
  ValueError: If ``as_of_ns`` is invalid or equally recent revisions conflict.
  ```

**Observed usage:**

1. [test fixture: `test_versioned_release_calendar_resolves_scheduled_and_observed_times_as_of`](../../../../tests/unit/market_data/test_news_calendar.py#L154)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    before_correction = calendar.scheduled_as_of(1_499)
    after_correction = calendar.scheduled_as_of(1_500)

    assert before_correction[0].scheduled_ns == 1_000
    assert after_correction[0].scheduled_ns == 2_000
    assert calendar.observed_as_of(2_199) == ()
    assert calendar.observed_as_of(2_200) == (observed,)
    assert len(calendar.content_sha256) == 64
```

2. [production caller: `causal_release_blackout_mask`](../../../../market_data/news/guard.py#L288)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            and event.scheduled_ns - before_ns <= as_of_ns <= event.scheduled_ns + after_ns
            for event in schedules
        ):
            result[position] = True
            continue
        observations = calendar.observed_as_of(as_of_ns)
        result[position] = any(
            event.observed_at_ns <= as_of_ns <= event.actual_ns + after_ns for event in observations
        )
    return result
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `MacroReleaseCalendar.scheduled_as_of`

**Kind:** method · **Status:** stable · **Owner:** `market_data.news.calendar`

**Purpose:** Return the latest published schedule revision for each release.

**Exact API:** {py:obj}`market_data.news.calendar.MacroReleaseCalendar.scheduled_as_of` · **Source:** [market_data/news/calendar.py:187](../../../../market_data/news/calendar.py#L187)

**Inputs and outputs:**

- **Args:**

  ```text
  as_of_ns: UTC nanosecond time through which schedule publications are known.
  ```

- **Returns:**

  ```text
  Latest eligible schedule row for each release, ordered by effective date and
  release identifier. Releases with no published row are omitted.
  ```

- **Raises:**

  ```text
  ValueError: If ``as_of_ns`` is invalid or equally recent revisions conflict.
  ```

**Observed usage:**

1. [test fixture: `test_versioned_release_calendar_resolves_scheduled_and_observed_times_as_of`](../../../../tests/unit/market_data/test_news_calendar.py#L149)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        source_ref="fixture:observed",
        source_sha256="c" * 64,
    )
    calendar = MacroReleaseCalendar((first, corrected), (observed,))

    before_correction = calendar.scheduled_as_of(1_499)
    after_correction = calendar.scheduled_as_of(1_500)

    assert before_correction[0].scheduled_ns == 1_000
    assert after_correction[0].scheduled_ns == 2_000
    assert calendar.observed_as_of(2_199) == ()
# … caller assertions omitted …
```

2. [test fixture: `test_release_calendar_refuses_ambiguous_revision_publication_times`](../../../../tests/unit/market_data/test_news_calendar.py#L175)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
        for revision_id, scheduled_ns in (("schedule-r1", 1_000), ("schedule-r2", 2_000))
    )

    with pytest.raises(ValueError, match="ambiguous release revisions"):
        MacroReleaseCalendar(records).scheduled_as_of(500)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
