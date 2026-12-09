# Features · `po3.entries`

This page contains 1 public callable records owned by `features.po3.entries`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_po3_phase_features`

**Kind:** function · **Status:** stable · **Owner:** `features.po3.entries`

**Purpose:** PO3 (Power of 3) daily-cycle phase tag, causally time-derived.

**Exact API:** {py:obj}`features.po3.entries.build_po3_phase_features` · **Source:** [features/po3/entries.py:11](../../../../features/po3/entries.py#L11)

**Inputs and outputs:**

- **Args:**

  ```text
  index: Position or label identifying the requested item.
  session_start: Text or path value identifying the session start.
  session_end: Text or path value identifying the session end.
  ```

- **Returns:**

  ```text
  DataFrame returned by ``build_po3_phase_features``.
  ```

**Observed usage:**

1. [production caller: `po3_tag_columns`](../../../../features/pipeline/po3_stage_nodes.py#L57)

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
