# Market data · `transforms.align`

This page contains 4 public callable records owned by `market_data.transforms.align`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `align_timeframes`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.align`

**Purpose:** Merge higher-TF DataFrames into the M1 spine causally.

**Exact API:** {py:obj}`market_data.transforms.align.align_timeframes` · **Source:** [market_data/transforms/align.py:223](../../../../market_data/transforms/align.py#L223)

**Inputs and outputs:**

- **Args:**

  ```text
  m1: M1 DataFrame (reference spine); must have a tz-aware DatetimeIndex.
  higher: Dict mapping timeframe label (e.g. ``"M5"``) to the corresponding
      bar DataFrame. ``None`` or empty frames are skipped.
  prefix: Optional column prefix (e.g. symbol name).
  completed_bars: If True (default), ``shift(1)`` before ffill. Ignored for a timeframe
      that has ``availability_times``.
  availability_times: Optional per-timeframe close timestamps indexed like ``higher[tf]``.
      A feature becomes visible on the M1 spine at its close timestamp. This
      handles gaps and shortened final bars without using the next observed
      HTF row as a proxy for the close. Rows with missing close times are dropped.
      When two rows share a close time, the last one is kept.
  ```

- **Returns:**

  ```text
  Copy of ``m1`` with each higher-TF column added as ``<tf>_<column>``, or
  ``<prefix>_<tf>_<column>`` when ``prefix`` is set. Higher-TF rows that precede an M1 row
  supply its value; M1 rows before the first available value are missing.
  ```

**Observed usage:**

1. [test fixture: `test_partial_resampled_bar_is_visible_only_at_close_and_first_later_m1`](../../../../tests/integration/test_resample_m10.py#L67)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        tz=timezone,
    )
    m1 = pd.DataFrame({"open": range(5), "close": [10, 11, 14, 16, 20]}, index=index)
    m5 = resample(m1, "M5")
    close_times = timeframe_close_times(m5, "M5")
    aligned = align_timeframes(m1, {"M5": m5}, availability_times={"M5": close_times})

    assert m5.loc[index[0], "close"] == 14
    assert pd.isna(aligned.loc[index[2], "M5_close"])
    assert aligned.loc[index[3], "M5_close"] == 14
    assert aligned.loc[index[4], "M5_close"] == 16
```

2. [test fixture: `test_higher_timeframe_value_appears_only_at_its_close`](../../../../tests/unit/features/test_alignment_properties.py#L30)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        periods=source_count + 1,
        freq=pd.Timedelta(minutes=minutes_per_bar),
    )
    m1 = pd.DataFrame({"minute": np.arange(len(m1_index))}, index=m1_index)
    higher = pd.DataFrame({"signal": np.arange(source_count + 1, dtype=float)}, index=source_index)
    aligned = align_timeframes(m1, {f"M{minutes_per_bar}": higher})

    for minute, timestamp in enumerate(m1_index):
        completed_count = min(minute // minutes_per_bar, source_count)
        observed = aligned.loc[timestamp, f"M{minutes_per_bar}_signal"]
        if completed_count == 0:
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `source_print_availability_times`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.align`

**Purpose:** Return HTF availability from every M1 source row included in each bucket.

**Exact API:** {py:obj}`market_data.transforms.align.source_print_availability_times` · **Source:** [market_data/transforms/align.py:147](../../../../market_data/transforms/align.py#L147)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Resampled HTF bars with left-labeled, timezone-aware open timestamps.
  timeframe: Supported timeframe label.
  source_available_at: Per-source-row availability timestamps indexed by M1 open time.
  source_complete: Per-source-row completeness flags. Omission fails closed.
  ```

- **Returns:**

  ```text
  UTC availability timestamps indexed like ``bars``; unknown buckets are ``NaT``.
  ```

**Observed usage:**

1. [test fixture: `test_source_print_availability_delays_intraday_and_d1_until_final_print`](../../../../tests/unit/market_data/test_futures_calendar.py#L426)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

2. [test fixture: `test_source_print_availability_fails_closed_for_unknown_completeness`](../../../../tests/unit/market_data/test_futures_calendar.py#L473)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_source_print_availability_fails_closed_for_unknown_completeness() -> None:
    source_index = pd.date_range("2025-01-06 10:00", periods=2, freq="min", tz="UTC")
    bars = pd.DataFrame({"close": [2.0]}, index=source_index[:1])
    available = pd.Series(source_index + pd.Timedelta(minutes=1), index=source_index)
    complete = pd.Series([True, False], index=source_index)

    result = source_print_availability_times(bars, "M3", available, source_complete=complete)

    assert pd.isna(result.iloc[0])
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `timeframe_close_times`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.align`

**Purpose:** Return bar close timestamps from open-stamped bars and the session calendar.

**Exact API:** {py:obj}`market_data.transforms.align.timeframe_close_times` · **Source:** [market_data/transforms/align.py:31](../../../../market_data/transforms/align.py#L31)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Open-stamped bars; the index holds each bar's open time.
  timeframe: Timeframe label such as ``M5``; matched case-insensitively.
  scheduled_closes: Optional mapping of local ``YYYY-MM-DD`` date to the scheduled NY close
      ``HH:MM`` time. When empty or ``None``, no bar is clipped.
  session_start: ``HH:MM`` time; bars opening before it on a date are never clipped.
  ```

- **Returns:**

  ```text
  Series named ``availability_time`` indexed like ``bars``: the time each bar becomes
  complete and therefore usable.
  ```

- **Raises:**

  ```text
  ValueError: If ``timeframe`` is not one of the supported labels.
  ```

**Observed usage:**

1. [test fixture: `test_partial_resampled_bar_is_visible_only_at_close_and_first_later_m1`](../../../../tests/integration/test_resample_m10.py#L66)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ],
        tz=timezone,
    )
    m1 = pd.DataFrame({"open": range(5), "close": [10, 11, 14, 16, 20]}, index=index)
    m5 = resample(m1, "M5")
    close_times = timeframe_close_times(m5, "M5")
    aligned = align_timeframes(m1, {"M5": m5}, availability_times={"M5": close_times})

    assert m5.loc[index[0], "close"] == 14
    assert pd.isna(aligned.loc[index[2], "M5_close"])
    assert aligned.loc[index[3], "M5_close"] == 14
# … caller assertions omitted …
```

2. [test fixture: `test_timeframe_close_times_clip_a_short_session_final_bar`](../../../../tests/unit/features/test_alignment_properties.py#L92)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_timeframe_close_times_clip_a_short_session_final_bar() -> None:
    index = pd.DatetimeIndex([pd.Timestamp("2025-01-06 16:58", tz="UTC")])
    bars = pd.DataFrame({"close": [100.0]}, index=index)

    closes = timeframe_close_times(
        bars,
        "M5",
        scheduled_closes={"2025-01-06": "17:00"},
    )

    assert closes.iloc[0] == pd.Timestamp("2025-01-06 17:00", tz="UTC")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `venue_timeframe_close_times`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.align`

**Purpose:** Return availability only for bars wholly contained in one venue session segment.

**Exact API:** {py:obj}`market_data.transforms.align.venue_timeframe_close_times` · **Source:** [market_data/transforms/align.py:79](../../../../market_data/transforms/align.py#L79)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Bars indexed by their timezone-aware timestamps.
  timeframe: Supported bar duration label, matched case-insensitively.
  calendar: Versioned venue calendar used to resolve session segments.
  as_of_ns: Optional scalar or per-bar UTC nanosecond publication cutoff.
  ```

- **Returns:**

  ```text
  ``availability_time`` series indexed like ``bars``; invalid session bars are ``NaT``.
  ```

- **Raises:**

  ```text
  ValueError: If timeframe is unsupported, timestamps are naive, or cutoff count differs.
  ```

**Observed usage:**

1. [test fixture: `test_session_mask_and_alignment_respect_breaks_and_early_close`](../../../../tests/unit/market_data/test_futures_calendar.py#L213)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        tz="UTC",
    )
    bars = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=index)

    eligibility = venue_session_mask(index, calendar)
    availability = venue_timeframe_close_times(bars, "M1", calendar)

    assert eligibility.tolist() == [True, False, True, False]
    assert availability.iloc[0] == pd.Timestamp(16_560_000_000_000, unit="ns", tz="UTC")
    assert pd.isna(availability.iloc[1])
    assert pd.isna(availability.iloc[2])
# … caller assertions omitted …
```

2. [test fixture: `test_venue_alignment_drops_htf_bar_straddling_session_break`](../../../../tests/unit/market_data/test_futures_calendar.py#L251)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
