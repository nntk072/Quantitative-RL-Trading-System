# Market data · `artifacts.identity`

This page contains 1 public callable records owned by `artifacts.identity`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `file_sha256`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.identity`

**Purpose:** Hash file contents in bounded memory for artifact provenance.

**Exact API:** {py:obj}`artifacts.identity.file_sha256` · **Source:** [artifacts/identity.py:65](../../../../artifacts/identity.py#L65)

**Inputs and outputs:**

- **Args:**

  ```text
  path: File to hash, read in 8 MiB chunks.
  ```

- **Returns:**

  ```text
  Lowercase SHA-256 hex digest of the file contents.
  ```

**Observed usage:**

1. [test fixture: `_write_alignment`](../../../../tests/integration/backtest/test_local_trace_source_clock.py#L120)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        "stable_parser_first_valid_ask": 100.25,
                    },
                }
            )
    alignment = {
        "tick_source_sha256": file_sha256(ticks),
        "price_grid_application": {"increment": 0.25},
        "events": events,
    }
    if source_timezone is not None:
        alignment["source_timezone_used_for_timestamp_join"] = source_timezone
# … caller assertions omitted …
```

2. [test fixture: `test_registered_evaluation_input_is_development_only_and_binds_arm_model`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L258)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_registered_evaluation_input_is_development_only_and_binds_arm_model(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "arm.inference.json"
    model_path.write_bytes(b"synthetic inference bundle")
    model_sha = file_sha256(model_path)
    payload = {
        "equity": pd.Series([100.0, 101.0]),
        "trade_fill_event_ledger": pd.DataFrame(columns=["type", "position_complete"]),
        "evaluation": {
            "initial_balance": 100.0,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
