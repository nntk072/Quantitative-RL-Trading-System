# Market data · `transforms.session_schedule`

This page contains 1 public callable records owned by `market_data.transforms.session_schedule`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `scheduled_session_close_map`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.session_schedule`

**Purpose:** Load date-specific NY close times from the resolved data configuration.

**Exact API:** {py:obj}`market_data.transforms.session_schedule.scheduled_session_close_map` · **Source:** [market_data/transforms/session_schedule.py:13](../../../../market_data/transforms/session_schedule.py#L13)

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

1. [production caller: `build_features`](../../../../features/pipeline/feature_matrix_builder.py#L373)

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

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
