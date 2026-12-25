# Market data · `transforms.sessions`

This page contains 4 public callable records owned by `market_data.transforms.sessions`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `add_session_id`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.sessions`

**Purpose:** Add a ``session_id`` integer column: unique per calendar date.

**Exact API:** {py:obj}`market_data.transforms.sessions.add_session_id` · **Source:** [market_data/transforms/sessions.py:310](../../../../market_data/transforms/sessions.py#L310)

**Inputs and outputs:**

- **Args:**

  ```text
  df: Bars indexed by timestamp. It is not modified.
  session_tz: Timezone used to derive each row's calendar-session date.
  source_clock_model: Interpretation of source-index wall labels.
  ```

- **Returns:**

  ```text
  A copy of ``df`` with the ``session_id`` column added.
  ```

**Observed usage:**

1. [test fixture: `test_session_id_increments_per_day`](../../../../tests/unit/features/test_session_filter.py#L51)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_session_id_increments_per_day():
    idx = pd.date_range("2025-01-06 16:30", periods=60, freq="1min", tz="Etc/GMT-3")
    idx2 = pd.date_range("2025-01-07 16:30", periods=60, freq="1min", tz="Etc/GMT-3")
    combined = idx.append(idx2)
    df = pd.DataFrame({"close": 1.0}, index=combined)
    df = add_session_id(df)
    sessions = df["session_id"].unique()
    assert len(sessions) == 2
    assert sessions[0] != sessions[1]
```

2. [test fixture: `_ohlc_index`](../../../../tests/unit/simulation/test_environment/test_ny_steps_eod.py#L34)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        },
        index=idx,
    )
    bars.index.name = "datetime"
    bars = add_session_labels(bars)
    bars = add_session_id(bars)
    return bars
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `add_session_labels`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.sessions`

**Purpose:** Add a ``session`` column (asia/london/ny/closed) using the configured session windows.

**Exact API:** {py:obj}`market_data.transforms.sessions.add_session_labels` · **Source:** [market_data/transforms/sessions.py:243](../../../../market_data/transforms/sessions.py#L243)

**Inputs and outputs:**

- **Args:**

  ```text
  df: Bars indexed by timestamp. It is not modified.
  tz: Session timezone.
  ny_end: Inclusive NY-session end.
  source_clock_model: Interpretation of source-index wall labels.
  ```

- **Returns:**

  ```text
  A copy of ``df`` with the ``session`` column added.
  ```

**Observed usage:**

1. [test fixture: `test_asia_masks_london_and_asia_ctx`](../../../../tests/unit/features/test_pd_context.py#L97)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    def test_asia_masks_london_and_asia_ctx(self, bars: pd.DataFrame) -> None:
        atr = pd.Series(1.0, index=bars.index)
        ctx = build_pd_context_features(bars, atr)
        asia = add_session_labels(bars)["session"] == "asia"
        assert asia.any()
        assert (ctx.loc[asia, "ctx_asia_active"] == 0.0).all()
        assert (ctx.loc[asia, "ctx_london_active"] == 0.0).all()
        assert (ctx.loc[asia, "ctx_asia_high"] == 0.0).all()
        assert (ctx.loc[asia, "ctx_london_high"] == 0.0).all()
# … caller assertions omitted …
```

2. [test fixture: `test_london_has_asia_not_completed_self_as_running`](../../../../tests/unit/features/test_pd_context.py#L113)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    def test_london_has_asia_not_completed_self_as_running(self, bars: pd.DataFrame) -> None:
        atr = pd.Series(1.0, index=bars.index)
        ctx = build_pd_context_features(bars, atr)
        london = add_session_labels(bars)["session"] == "london"
        assert london.any()
        assert (ctx.loc[london, "ctx_asia_active"] == 1.0).all()
        assert (ctx.loc[london, "ctx_london_active"] == 1.0).all()
        # Completed Asia for day 1 should equal planted asia extreme 105.
        d1_lon = london & (_index_dates(bars.index) == pd.Timestamp("2025-01-06").date())
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `ny_session_mask`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.sessions`

**Purpose:** Return a mask of bars whose clock time falls in the tradable NY window.

**Exact API:** {py:obj}`market_data.transforms.sessions.ny_session_mask` · **Source:** [market_data/transforms/sessions.py:149](../../../../market_data/transforms/sessions.py#L149)

**Inputs and outputs:**

- **Args:**

  ```text
  index: Bar timestamps, aligned with the returned mask.
  start: Session start as HH:MM. Defaults to the selected exchange clock.
  end: Session end as HH:MM. Defaults to the selected exchange clock.
  session_tz: IANA timezone for boundaries; ``None`` preserves legacy behavior, using the
      index wall-clock times and ``16:30`` to ``23:00`` as defaults.
  source_clock_model: Interpretation of source-index wall labels.
  ```

- **Returns:**

  ```text
  Boolean series indexed by ``index``.
  ```

- **Raises:**

  ```text
  ValueError: If ``session_tz`` is set, the index is naive, and ``source_clock_model`` is not
      ``"native"``.
  ```

**Observed usage:**

1. [test fixture: `_run_misc_case`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L186)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    if op == "ftmo_trading_day":
        return str(ftmo_trading_day(args["timestamp"]))
    if op == "ny_session_mask_default":
        index = pd.DatetimeIndex(args["index"])
        return [bool(v) for v in ny_session_mask(index).to_numpy()]
    if op == "ny_session_mask":
        index = pd.DatetimeIndex(args["index"])
        mask = ny_session_mask(index, start=args["start"], end=args["end"])
        return [bool(v) for v in mask.to_numpy()]
    if op == "event_keyed_draws":
# … caller assertions omitted …
```

2. [test fixture: `test_trading_mask_separate_from_features`](../../../../tests/unit/features/test_session_filter.py#L59)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trading_mask_separate_from_features(sample_bars):
    labeled = add_session_labels(sample_bars)
    mask = ny_session_mask(pd.DatetimeIndex(labeled.index))
    assert len(labeled) == len(sample_bars)
    assert mask.sum() < len(labeled)
    assert labeled.loc[mask, "session"].eq("ny").all()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `venue_session_mask`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.sessions`

**Purpose:** Return venue-session eligibility without removing any market-data rows.

**Exact API:** {py:obj}`market_data.transforms.sessions.venue_session_mask` · **Source:** [market_data/transforms/sessions.py:200](../../../../market_data/transforms/sessions.py#L200)

**Inputs and outputs:**

- **Args:**

  ```text
  index: Timestamp index to evaluate; must be timezone-aware.
  calendar: Published venue sessions and revisions.
  as_of_ns: Optional scalar or per-row UTC nanosecond publication cutoff.
  ```

- **Returns:**

  ```text
  Boolean eligibility series aligned to ``index``; rows are retained.
  ```

- **Raises:**

  ```text
  ValueError: If the index is timezone-naive or cutoff count differs from index length.
  ```

**Observed usage:**

1. [test fixture: `test_later_calendar_revision_does_not_change_earlier_session_masks`](../../../../tests/unit/market_data/test_futures_calendar.py#L186)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_later_calendar_revision_does_not_change_earlier_session_masks() -> None:
    original = VenueCalendar((_revision("r1", 1_000),))
    revised = VenueCalendar((_revision("r1", 1_000), _revision("r2", 15_000, close_ns=18_000)))
    index = pd.DatetimeIndex([10_500, 14_000, 18_500], tz="UTC")

    original_mask = venue_session_mask(index[:2], original)
    revised_mask = venue_session_mask(index, revised)

    assert revised_mask[:2].tolist() == original_mask.tolist() == [True, True]
    assert revised_mask.tolist() == [True, True, False]
    assert len(revised_mask) == len(index)
```

2. [test fixture: `test_session_mask_and_alignment_respect_breaks_and_early_close`](../../../../tests/unit/market_data/test_futures_calendar.py#L212)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        [16_500_000_000_000, 17_000_000_000_000, 17_999_000_000_000, 18_000_000_000_000],
        tz="UTC",
    )
    bars = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=index)

    eligibility = venue_session_mask(index, calendar)
    availability = venue_timeframe_close_times(bars, "M1", calendar)

    assert eligibility.tolist() == [True, False, True, False]
    assert availability.iloc[0] == pd.Timestamp(16_560_000_000_000, unit="ns", tz="UTC")
    assert pd.isna(availability.iloc[1])
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
