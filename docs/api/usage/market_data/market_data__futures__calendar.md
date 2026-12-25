# Market data · `futures.calendar`

This page contains 21 public callable records owned by `market_data.futures.calendar`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ResolvedVenueSession`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** A session together with the calendar revision selected as of publication time.

**Exact API:** {py:obj}`market_data.futures.calendar.ResolvedVenueSession` · **Source:** [market_data/futures/calendar.py:237](../../../../market_data/futures/calendar.py#L237)

**Observed usage:**

1. [production caller: `resolve_session`](../../../../market_data/futures/calendar.py#L338)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        latest_time = max(item.published_at_ns for item in eligible)
        latest = [item for item in eligible if item.published_at_ns == latest_time]
        if len(latest) != 1:
            raise ValueError(f"ambiguous calendar revisions published at {latest_time}")
        revision = latest[0]
        return ResolvedVenueSession(revision, revision.session(session_date))
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `SessionBreak`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** One UTC maintenance or non-trading interval inside a venue session.

**Exact API:** {py:obj}`market_data.futures.calendar.SessionBreak` · **Source:** [market_data/futures/calendar.py:22](../../../../market_data/futures/calendar.py#L22)

**Observed usage:**

1. [test fixture: `test_session_mask_and_alignment_respect_breaks_and_early_close`](../../../../tests/unit/market_data/test_futures_calendar.py#L202)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

2. [test fixture: `test_venue_alignment_drops_htf_bar_straddling_session_break`](../../../../tests/unit/market_data/test_futures_calendar.py#L229)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendar`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Read-only set of official calendar revisions with causal as-of lookup.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendar` · **Source:** [market_data/futures/calendar.py:245](../../../../market_data/futures/calendar.py#L245)

**Observed usage:**

1. [test fixture: `test_future_unpublished_calendar_revision_does_not_change_as_of_identity`](../../../../tests/unit/features/test_futures_feature_identity.py#L199)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_future_unpublished_calendar_revision_does_not_change_as_of_identity() -> None:
    old_revision = _calendar_revision("r1", published_at_ns=1_000, close_ns=21_000)
    later_revision = _calendar_revision("r2", published_at_ns=15_000, close_ns=18_000)
    original_calendar = VenueCalendar((old_revision,))
    appended_calendar = VenueCalendar((old_revision, later_revision))
    rule = CalendarRollRule(
        rule_id="fixture:calendar-roll.v1",
        decision_lead_ns=10_000,
        delivery_buffer_ns=1_000,
# … caller assertions omitted …
```

2. [test fixture: `_calendar_for_sessions`](../../../../tests/unit/market_data/test_futures_calendar.py#L71)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        published_at_ns=0,
        effective_from_date=first_date,
        effective_to_date=last_date,
        sessions=sessions,
    )
    return VenueCalendar((revision,))
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendarRevision`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Immutable calendar snapshot with effective dates and publication provenance.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendarRevision` · **Source:** [market_data/futures/calendar.py:113](../../../../market_data/futures/calendar.py#L113)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_calendar_revision`](../../../../tests/unit/features/test_futures_feature_identity.py#L245)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    revision_id: str,
    *,
    published_at_ns: int,
    close_ns: int,
) -> VenueCalendarRevision:
    return VenueCalendarRevision(
        calendar_id="FIXTURE.venue.v1",
        timezone_id="UTC",
        revision_id=revision_id,
        source_ref=f"fixture:{revision_id}",
        source_sha256="e" * 64,
        published_at_ns=published_at_ns,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(VenueSession("1970-01-01", 10_000, close_ns),),
    )
```

2. [test fixture: `_revision`](../../../../tests/unit/market_data/test_futures_calendar.py#L37)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueSession`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** One venue trading date, including an explicit closed-day exception.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueSession` · **Source:** [market_data/futures/calendar.py:42](../../../../market_data/futures/calendar.py#L42)

**Observed usage:**

1. [test fixture: `_calendar_revision`](../../../../tests/unit/features/test_futures_feature_identity.py#L254)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        source_ref=f"fixture:{revision_id}",
        source_sha256="e" * 64,
        published_at_ns=published_at_ns,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(VenueSession("1970-01-01", 10_000, close_ns),),
    )
```

2. [test fixture: `_revision`](../../../../tests/unit/market_data/test_futures_calendar.py#L47)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `datetime_to_utc_ns`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Convert an aware datetime to exact integer UTC nanoseconds.

**Exact API:** {py:obj}`market_data.futures.calendar.datetime_to_utc_ns` · **Source:** [market_data/futures/calendar.py:476](../../../../market_data/futures/calendar.py#L476)

**Inputs and outputs:**

- **Args:**

  ```text
  value: Timezone-aware datetime to convert.
  ```

- **Returns:**

  ```text
  UTC timestamp in integer nanoseconds, preserving microsecond precision.
  ```

- **Raises:**

  ```text
  ValueError: If ``value`` is naive or its UTC timestamp is outside signed-64-bit
      nanosecond range.
  ```

**Observed usage:**

1. [production caller: `local_datetime_to_utc_ns`](../../../../market_data/futures/calendar.py#L450)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    if value.tzinfo is not None:
        return datetime_to_utc_ns(value)
    try:
        zone = ZoneInfo(timezone_id)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown local timezone: {timezone_id!r}") from exc
    candidates = [value.replace(tzinfo=zone, fold=part) for part in (0, 1)]
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `load_venue_calendar`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Load a strict versioned YAML calendar without inventing missing venue data.

**Exact API:** {py:obj}`market_data.futures.calendar.load_venue_calendar` · **Source:** [market_data/futures/calendar.py:392](../../../../market_data/futures/calendar.py#L392)

**Inputs and outputs:**

- **Args:**

  ```text
  path: YAML file containing the calendar schema and published revisions.
  ```

- **Returns:**

  ```text
  A validated calendar whose revisions are ordered by publication time.
  ```

- **Raises:**

  ```text
  OSError: If ``path`` cannot be read.
  ValueError: If YAML, schema fields, timestamps, or session records are invalid.
  ```

**Observed usage:**

1. [test fixture: `test_calendar_file_loader_preserves_the_legacy_broker_schedule_contract`](../../../../tests/unit/market_data/test_futures_calendar.py#L396)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        closed_reason: null
""",
        encoding="utf-8",
    )

    loaded = load_venue_calendar(path)
    adapted = load_futures_session_calendar(path)

    assert loaded.content_sha256 == adapted.content_sha256
    assert loaded.resolve_session("1970-01-01", 1_000).session.open_ns == 10_000
```

2. [test fixture: `test_calendar_file_loader_rejects_unknown_schema`](../../../../tests/unit/market_data/test_futures_calendar.py#L408)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_calendar_file_loader_rejects_unknown_schema(tmp_path: Path) -> None:
    path = tmp_path / "venue.yaml"
    path.write_text("schema: futures-venue-calendar.v2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported venue-calendar schema"):
        load_venue_calendar(path)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `local_datetime_to_utc_ns`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Convert an unambiguous local datetime to integer UTC nanoseconds.

**Exact API:** {py:obj}`market_data.futures.calendar.local_datetime_to_utc_ns` · **Source:** [market_data/futures/calendar.py:425](../../../../market_data/futures/calendar.py#L425)

**Inputs and outputs:**

- **Args:**

  ```text
  value: Local datetime to convert; aware values are converted directly to UTC.
  timezone_id: IANA timezone used only when ``value`` is naive.
  fold: ``0`` or ``1`` to select one occurrence of an ambiguous fall-back time.
  ```

- **Returns:**

  ```text
  UTC timestamp in integer nanoseconds.
  ```

- **Raises:**

  ```text
  ValueError: If ``timezone_id`` is unknown for a naive input, a local time is
      nonexistent or ambiguous without a valid fold, or the datetime cannot be
      represented.
  ```

**Observed usage:**

1. [test fixture: `test_dst_conversion_requires_fold_and_rejects_nonexistent_local_times`](../../../../tests/unit/market_data/test_futures_calendar.py#L363)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_dst_conversion_requires_fold_and_rejects_nonexistent_local_times() -> None:
    ambiguous = datetime(2025, 11, 2, 1, 30)
    first = local_datetime_to_utc_ns(ambiguous, "America/New_York", fold=0)
    second = local_datetime_to_utc_ns(ambiguous, "America/New_York", fold=1)

    assert second - first == 3_600_000_000_000
    with pytest.raises(ValueError, match="requires fold"):
        local_datetime_to_utc_ns(ambiguous, "America/New_York")
    with pytest.raises(ValueError, match="does not exist"):
        local_datetime_to_utc_ns(datetime(2025, 3, 9, 2, 30), "America/New_York")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `source_payload_sha256`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return the SHA-256 digest of exact source payload bytes.

**Exact API:** {py:obj}`market_data.futures.calendar.source_payload_sha256` · **Source:** [market_data/futures/calendar.py:224](../../../../market_data/futures/calendar.py#L224)

**Inputs and outputs:**

- **Args:**

  ```text
  payload: Exact source bytes to bind to a calendar revision.
  ```

- **Returns:**

  ```text
  Lowercase SHA-256 hex digest.
  ```

**Observed usage:**

1. [test fixture: `test_calendar_source_digest_rejects_tampered_payload`](../../../../tests/unit/market_data/test_futures_calendar.py#L135)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

2. [production caller: `validate_source_payload`](../../../../market_data/futures/calendar.py#L220)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def validate_source_payload(self, payload: bytes) -> None:
    if source_payload_sha256(payload) != self.source_sha256:
        raise ValueError("calendar source payload does not match source_sha256")
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `utc_ns_to_datetime`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Convert integer UTC nanoseconds to an aware datetime at microsecond precision.

**Exact API:** {py:obj}`market_data.futures.calendar.utc_ns_to_datetime` · **Source:** [market_data/futures/calendar.py:499](../../../../market_data/futures/calendar.py#L499)

**Inputs and outputs:**

- **Args:**

  ```text
  value: Non-negative UTC timestamp in integer nanoseconds.
  ```

- **Returns:**

  ```text
  Timezone-aware UTC datetime; sub-microsecond remainder is truncated.
  ```

- **Raises:**

  ```text
  ValueError: If ``value`` is not a non-negative signed-64-bit integer.
  ```

**Observed usage:**

1. [production caller: `session_for_timestamp_date`](../../../../market_data/futures/calendar.py#L375)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        _validate_ns("timestamp_ns", timestamp_ns)
        local_date = utc_ns_to_datetime(timestamp_ns).astimezone(ZoneInfo(self.timezone_id)).date()
        candidates: list[ResolvedVenueSession] = []
        for date_offset in (-1, 0, 1):
            session_date = (local_date + timedelta(days=date_offset)).isoformat()
            try:
                resolved = self.resolve_session(session_date, as_of_ns)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendar.calendar_id`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return the stable calendar identity.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendar.calendar_id` · **Source:** [market_data/futures/calendar.py:277](../../../../market_data/futures/calendar.py#L277)

**Inputs and outputs:**

- **Returns:**

  ```text
  The shared identifier of every stored revision.
  ```

**Observed usage:**

1. [production caller: `_require_roll_coverage`](../../../../market_data/futures/identity_resolver.py#L363)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

2. [production caller: `volume_crossover_evidence`](../../../../market_data/futures/rollover.py#L658)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendar.content_sha256`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return the digest over every stored version, including publication history.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendar.content_sha256` · **Source:** [market_data/futures/calendar.py:295](../../../../market_data/futures/calendar.py#L295)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 hex digest of the ordered revision digests.
  ```

**Observed usage:**

1. [test fixture: `test_future_unpublished_calendar_revision_does_not_change_as_of_identity`](../../../../tests/unit/features/test_futures_feature_identity.py#L220)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        resolved_session=appended_calendar.resolve_session("1970-01-01", as_of_ns=10_000),
        roll_rule=rule,
        roll_ledger_sha256="d" * 64,
    )

    assert original_calendar.content_sha256 != appended_calendar.content_sha256
    assert original_identity.calendar_revision_sha256 == old_revision.content_sha256
    assert appended_identity.calendar_revision_sha256 != appended_calendar.content_sha256
    assert appended_identity == original_identity
```

2. [test fixture: `test_calendar_lookup_uses_only_a_published_revision`](../../../../tests/unit/market_data/test_futures_calendar.py#L86)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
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
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendar.resolve_session`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Resolve one session using only revisions published by ``as_of_ns``.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendar.resolve_session` · **Source:** [market_data/futures/calendar.py:304](../../../../market_data/futures/calendar.py#L304)

**Inputs and outputs:**

- **Args:**

  ```text
  session_date: Trading date in canonical ``YYYY-MM-DD`` form.
  as_of_ns: Latest UTC nanosecond publication time allowed in the lookup.
  ```

- **Returns:**

  ```text
  The matching session and the exact revision selected for the as-of time.
  ```

- **Raises:**

  ```text
  KeyError: If no eligible published revision or date row exists.
  ValueError: If a timestamp is invalid or eligible revisions are ambiguous.
  ```

**Observed usage:**

1. [test fixture: `test_future_unpublished_calendar_revision_does_not_change_as_of_identity`](../../../../tests/unit/features/test_futures_feature_identity.py#L209)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        delivery_buffer_ns=1_000,
    )

    original_identity = FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256="a" * 64,
        resolved_session=original_calendar.resolve_session("1970-01-01", as_of_ns=10_000),
        roll_rule=rule,
        roll_ledger_sha256="d" * 64,
    )
    appended_identity = FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256="a" * 64,
# … caller assertions omitted …
```

2. [test fixture: `test_calendar_lookup_uses_only_a_published_revision`](../../../../tests/unit/market_data/test_futures_calendar.py#L79)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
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
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendar.resolve_timestamp`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Resolve the venue session containing an instant under an as-of snapshot.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendar.resolve_timestamp` · **Source:** [market_data/futures/calendar.py:340](../../../../market_data/futures/calendar.py#L340)

**Inputs and outputs:**

- **Args:**

  ```text
  timestamp_ns: UTC event time in integer nanoseconds.
  as_of_ns: Latest UTC nanosecond publication time allowed in the lookup.
  ```

- **Returns:**

  ```text
  The containing session and the revision published by ``as_of_ns``.
  ```

- **Raises:**

  ```text
  KeyError: If no published session contains ``timestamp_ns``.
  ValueError: If a timestamp is invalid or matching revisions are ambiguous.
  ```

**Observed usage:**

1. [test fixture: `test_overnight_session_resolves_by_trading_date_not_local_open_date`](../../../../tests/unit/market_data/test_futures_calendar.py#L337)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    calendar = VenueCalendar((revision,))
    index = pd.DatetimeIndex(["1970-01-01 23:30"], tz="UTC")

    mask = venue_session_mask(index, calendar)
    timestamp_ns = int(index.to_numpy(dtype="datetime64[ns]").view("int64")[0])
    resolved = calendar.resolve_timestamp(timestamp_ns, timestamp_ns)

    assert mask.tolist() == [True]
    assert resolved.session.session_date == "1970-01-02"
```

2. [production caller: `_resolve_session`](../../../../market_data/futures/identity_resolver.py#L554)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _resolve_session(
    venue_calendar: VenueCalendar,
    *,
    input_timestamp_ns: int,
    knowledge_cutoff_ns: int,
    session_date: str,
    mapping_start_ns: int,
) -> ResolvedVenueSession:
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
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendar.session_for_timestamp_date`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Resolve the published trading-date row containing an instant, including overnight sessions.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendar.session_for_timestamp_date` · **Source:** [market_data/futures/calendar.py:359](../../../../market_data/futures/calendar.py#L359)

**Inputs and outputs:**

- **Args:**

  ```text
  timestamp_ns: UTC event time in integer nanoseconds.
  as_of_ns: Latest UTC nanosecond publication time allowed in the lookup.
  ```

- **Returns:**

  ```text
  The dated session row spanning the instant, even when its local trading date
  differs from the instant's local calendar date.
  ```

- **Raises:**

  ```text
  KeyError: If the relevant published trading-date row is unavailable.
  ValueError: If timestamps are invalid or published sessions overlap.
  ```

**Observed usage:**

1. [production caller: `resolve_timestamp`](../../../../market_data/futures/calendar.py#L354)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def resolve_timestamp(self, timestamp_ns: int, as_of_ns: int) -> ResolvedVenueSession:
    resolved = self.session_for_timestamp_date(timestamp_ns, as_of_ns)
    if not resolved.session.contains(timestamp_ns):
        raise KeyError(f"timestamp {timestamp_ns} is outside a published trading interval")
    return resolved
```

2. [production caller: `_require_roll_coverage`](../../../../market_data/futures/identity_resolver.py#L353)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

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
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendar.timezone_id`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return the venue's IANA timezone.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendar.timezone_id` · **Source:** [market_data/futures/calendar.py:286](../../../../market_data/futures/calendar.py#L286)

**Inputs and outputs:**

- **Returns:**

  ```text
  IANA timezone identifier shared by every stored revision.
  ```

**Observed usage:**

1. [production caller: `session_for_timestamp_date`](../../../../market_data/futures/calendar.py#L375)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        _validate_ns("timestamp_ns", timestamp_ns)
        local_date = utc_ns_to_datetime(timestamp_ns).astimezone(ZoneInfo(self.timezone_id)).date()
        candidates: list[ResolvedVenueSession] = []
        for date_offset in (-1, 0, 1):
            session_date = (local_date + timedelta(days=date_offset)).isoformat()
            try:
                resolved = self.resolve_session(session_date, as_of_ns)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendarRevision.content_sha256`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return a stable digest of this revision and its official-source identity.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendarRevision.content_sha256` · **Source:** [market_data/futures/calendar.py:180](../../../../market_data/futures/calendar.py#L180)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 hex digest of the canonical revision contents.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = VenueCalendarRevision(...)
value = instance.content_sha256
```

**Lifecycle context:** This callable participates in `VenueCalendarRevision`: Immutable calendar snapshot with effective dates and publication provenance. Related public lifecycle methods: {py:obj}`market_data.futures.calendar.VenueCalendarRevision.content_sha256`, {py:obj}`market_data.futures.calendar.VenueCalendarRevision.session`, {py:obj}`market_data.futures.calendar.VenueCalendarRevision.validate_source_payload`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendarRevision.session`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return the explicitly published session or closed-day exception.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendarRevision.session` · **Source:** [market_data/futures/calendar.py:194](../../../../market_data/futures/calendar.py#L194)

**Inputs and outputs:**

- **Args:**

  ```text
  session_date: Trading date in canonical ``YYYY-MM-DD`` form.
  ```

- **Returns:**

  ```text
  The session row for ``session_date`` in this revision.
  ```

- **Raises:**

  ```text
  KeyError: If this revision does not contain a row for the date.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = VenueCalendarRevision(...)
result = instance.session(session_date=...)
```

**Lifecycle context:** This callable participates in `VenueCalendarRevision`: Immutable calendar snapshot with effective dates and publication provenance. Related public lifecycle methods: {py:obj}`market_data.futures.calendar.VenueCalendarRevision.content_sha256`, {py:obj}`market_data.futures.calendar.VenueCalendarRevision.session`, {py:obj}`market_data.futures.calendar.VenueCalendarRevision.validate_source_payload`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueCalendarRevision.validate_source_payload`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Require exact source bytes to match the revision's recorded digest.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueCalendarRevision.validate_source_payload` · **Source:** [market_data/futures/calendar.py:211](../../../../market_data/futures/calendar.py#L211)

**Inputs and outputs:**

- **Args:**

  ```text
  payload: Exact immutable source bytes represented by ``source_ref``.
  ```

- **Raises:**

  ```text
  ValueError: If the payload digest differs from ``source_sha256``.
  ```

**Observed usage:**

1. [test fixture: `test_calendar_source_digest_rejects_tampered_payload`](../../../../tests/unit/market_data/test_futures_calendar.py#L143)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        effective_to_date="1970-01-02",
        sessions=(_revision("base", 1).sessions[0],),
        captured_at_ns=2_000,
    )

    revision.validate_source_payload(payload)
    with pytest.raises(ValueError, match="does not match source_sha256"):
        revision.validate_source_payload(b"changed calendar revision bytes")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueSession.contains`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return whether a UTC instant is inside this session and outside breaks.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueSession.contains` · **Source:** [market_data/futures/calendar.py:84](../../../../market_data/futures/calendar.py#L84)

**Inputs and outputs:**

- **Args:**

  ```text
  timestamp_ns: UTC timestamp in integer nanoseconds.
  ```

- **Returns:**

  ```text
  ``True`` when the instant is in the half-open session interval and outside
  every maintenance break.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = VenueSession(...)
result = instance.contains(timestamp_ns=...)
```

**Lifecycle context:** This callable participates in `VenueSession`: One venue trading date, including an explicit closed-day exception. Related public lifecycle methods: {py:obj}`market_data.futures.calendar.VenueSession.contains`, {py:obj}`market_data.futures.calendar.VenueSession.spans`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `VenueSession.spans`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.calendar`

**Purpose:** Return whether an instant lies between the session's open and close.

**Exact API:** {py:obj}`market_data.futures.calendar.VenueSession.spans` · **Source:** [market_data/futures/calendar.py:98](../../../../market_data/futures/calendar.py#L98)

**Inputs and outputs:**

- **Args:**

  ```text
  timestamp_ns: UTC timestamp in integer nanoseconds.
  ```

- **Returns:**

  ```text
  ``True`` for an open session containing the instant in ``[open, close)``.
  ```

**Observed usage:**

1. [production caller: `contains`](../../../../market_data/futures/calendar.py#L94)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def contains(self, timestamp_ns: int) -> bool:
    return self.spans(timestamp_ns) and not any(
        interval.start_ns <= timestamp_ns < interval.end_ns for interval in self.breaks
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
