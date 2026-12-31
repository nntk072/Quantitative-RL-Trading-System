# Market data · `transforms.session_schedule`

This page contains 2 public callable records owned by `market_data.transforms.session_schedule`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `load_futures_session_calendar`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.session_schedule`

**Purpose:** Load the separate versioned venue-calendar contract used by futures data.

**Exact API:** {py:obj}`market_data.transforms.session_schedule.load_futures_session_calendar` · **Source:** [market_data/transforms/session_schedule.py:55](../../../../market_data/transforms/session_schedule.py#L55)

**Inputs and outputs:**

- **Args:**

  ```text
  path: CSV path accepted by the venue-calendar loader.
  ```

- **Returns:**

  ```text
  The validated versioned venue calendar.
  ```

- **Raises:**

  ```text
  FileNotFoundError: If the calendar file is missing.
  ValueError: If its contents do not satisfy the venue-calendar contract.
  ```

**Observed usage:**

1. [test fixture: `test_calendar_file_loader_preserves_the_legacy_broker_schedule_contract`](../../../../tests/unit/market_data/test_futures_calendar.py#L397)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
""",
        encoding="utf-8",
    )

    loaded = load_venue_calendar(path)
    adapted = load_futures_session_calendar(path)

    assert loaded.content_sha256 == adapted.content_sha256
    assert loaded.resolve_session("1970-01-01", 1_000).session.open_ns == 10_000
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `scheduled_session_close_map`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.session_schedule`

**Purpose:** Load date-specific NY close times from the resolved data configuration.

**Exact API:** {py:obj}`market_data.transforms.session_schedule.scheduled_session_close_map` · **Source:** [market_data/transforms/session_schedule.py:14](../../../../market_data/transforms/session_schedule.py#L14)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration; ``data.session_schedule_file`` names the CSV schedule. Relative
      paths resolve against the repository root.
  ```

- **Returns:**

  ```text
  Mapping of ``session_date`` to ``scheduled_ny_close_broker_time``; empty when ``cfg`` is
  ``None`` or no schedule file is configured.
  ```

- **Raises:**

  ```text
  FileNotFoundError: If the configured schedule file does not exist.
  ValueError: If the schedule lacks the ``session_date`` or ``scheduled_ny_close_broker_time``
      column.
  ```

**Observed usage:**

1. [production caller: `build_features`](../../../../features/pipeline/feature_matrix_builder.py#L502)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    secondary_timeframe_frames = {
        str(tf).upper(): frame for tf, frame in (secondary_timeframe_bars or {}).items()
    }
    if secondary is not None:
        secondary_timeframe_frames["M1"] = secondary
    scheduled_closes = scheduled_session_close_map(cfg)
    session_timezone = str(
        (OmegaConf.select(cfg, "strategy.session.timezone") if cfg is not None else None)
        or (OmegaConf.select(cfg, "session.timezone") if cfg is not None else None)
        or (OmegaConf.select(cfg, "session.tz") if cfg is not None else None)
        or (OmegaConf.select(cfg, "data.tz") if cfg is not None else None)
# … caller assertions omitted …
```

2. [production caller: `expected_live_opens`](../../../../market_data/transforms/live_bar_calendar.py#L157)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if timeframe not in _TIMEFRAME_DURATION:
        raise ValueError("unsupported live calendar timeframe")
    duration = _TIMEFRAME_DURATION[timeframe]
    from market_data.transforms.session_schedule import scheduled_session_close_map

    scheduled = scheduled_session_close_map(config)
    pieces: list[pd.DatetimeIndex] = []
    slot_count = 0
    previous_end = start
    for segment in calendar["segments"]:
        opened, closed = _utc(segment["open"]), _utc(segment["close"])
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
