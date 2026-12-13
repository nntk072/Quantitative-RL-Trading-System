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

2. [test fixture: `test_inventory_reports_kind_owner_size_and_hash_without_changing_the_tree`](../../../../tests/unit/artifacts/test_artifact_inventory.py#L67)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert _snapshot(root) == before
    metrics = _entry(inventory, "candidate-v1/payload/metrics.json")
    assert metrics.kind == "file"
    assert metrics.size == (artifact / "payload" / "metrics.json").stat().st_size
    assert metrics.sha256 == file_sha256(artifact / "payload" / "metrics.json")
    assert metrics.owner_uid == os.getuid()
    assert metrics.owner_gid == os.getgid()
    assert metrics.symlink_target is None
    assert metrics.dangling is False and metrics.escapes_root is False
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
