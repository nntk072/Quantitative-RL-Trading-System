# Features · `po3.entries`

This page contains 1 public callable records owned by `features.po3.entries`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_po3_phase_features`

**Kind:** function · **Status:** stable · **Owner:** `features.po3.entries`

**Purpose:** PO3 (Power of 3) daily-cycle phase tag, causally time-derived.

**Exact API:** {py:obj}`features.po3.entries.build_po3_phase_features` · **Source:** [features/po3/entries.py:11](../../../../features/po3/entries.py#L11)

**Inputs and outputs:**

- **Args:**

  ```text
  index: Bar timestamps. The session window is read in the index's own timezone.
  session_start: Session start as ``HH:MM``.
  session_end: Session end as ``HH:MM``; must be later than ``session_start``.
  ```

- **Returns:**

  ```text
  A DataFrame indexed like ``index``. Its ``po3_phase`` column is -1
  outside the session and 0/1/2 for accumulation, manipulation, and
  distribution while active. Its ``session_progress`` column is the fraction
  of session elapsed, clipped to [0, 1]; the phase sentinel distinguishes
  clipped out-of-session values from active session boundaries.
  ```

- **Raises:**

  ```text
  ValueError: If ``session_end`` is not later than ``session_start``.
  ```

**Observed usage:**

1. [production caller: `build_features`](../../../../features/pipeline/feature_matrix_builder.py#L539)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    _fvg_raw = pd.DataFrame(index=primary.index)
    if feat_cfg is not None:
        # PO3 phase tag: time-derived, identical across TFs once aligned.
        if bool(getattr(feat_cfg, "include_po3", False)):
            session = OmegaConf.select(cfg, "session") if cfg is not None else None
            po3 = build_po3_phase_features(
                pd.DatetimeIndex(primary.index),
                session_start=str(session.get("start", "16:30")) if session else "16:30",
                session_end=str(session.get("end", "23:00")) if session else "23:00",
            )
            feat = pd.concat([feat, po3], axis=1)

        # FVG zones cover M1 and the configured higher timeframes (``fvg_timeframes``
        # overrides), giving M1_fvg_*/M5_fvg_*/... columns.
        if bool(getattr(feat_cfg, "include_fvg_ifvg", False)):
# … caller assertions omitted …
```

2. [production caller: `po3_tag_columns`](../../../../features/pipeline/po3_stage_nodes.py#L57)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def po3_tag_columns(
    primary_index: pd.Index, *, session_start: str, session_end: str, stages: StageRunner
) -> pd.DataFrame:
    index = pd.DatetimeIndex(primary_index)
    return stages.run(
        "M1.po3_tag",
        index=index,
        sources={"index": pd.DataFrame(index=index)},
        params={"session_start": session_start, "session_end": session_end},
        compute=lambda: build_po3_phase_features(
            index, session_start=session_start, session_end=session_end
        ),
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
