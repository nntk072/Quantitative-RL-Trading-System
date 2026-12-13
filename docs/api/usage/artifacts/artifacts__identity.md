# Artifacts · `identity`

This page contains 3 public callable records owned by `artifacts.identity`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ArtifactId`

**Kind:** class · **Status:** stable · **Owner:** `artifacts.identity`

**Purpose:** Stable content identity for one artifact and its semantic inputs.

**Exact API:** {py:obj}`artifacts.identity.ArtifactId` · **Source:** [artifacts/identity.py:11](../../../../artifacts/identity.py#L11)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `artifact_id`](../../../../artifacts/identity.py#L44)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def artifact_id(kind: str, semantic_inputs: Any) -> ArtifactId:
    payload = json.dumps(
        semantic_inputs, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return ArtifactId(kind, hashlib.sha256(payload).hexdigest())
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `artifact_id`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.identity`

**Purpose:** Create a deterministic artifact identity from its kind and semantic inputs.

**Exact API:** {py:obj}`artifacts.identity.artifact_id` · **Source:** [artifacts/identity.py:31](../../../../artifacts/identity.py#L31)

**Inputs and outputs:**

- **Args:**

  ```text
  kind: Namespace identifying the artifact type.
  semantic_inputs: JSON-compatible values that determine artifact contents.
  ```

- **Returns:**

  ```text
  Identity containing the kind and canonical SHA-256 digest.
  ```

**Observed usage:**

1. [test fixture: `test_artifact_id_is_stable_for_mapping_order`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L21)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_artifact_id_is_stable_for_mapping_order() -> None:
    first = artifact_id("dataset", {"symbol": "US100", "timeframe": "M1"})
    second = artifact_id("dataset", {"timeframe": "M1", "symbol": "US100"})

    assert first == second
    assert isinstance(first, ArtifactId)
    assert str(first) == f"dataset:{first.digest}"
```

2. [tutorial example: `artifacts-evidence-lineage · code cell 2`](../../../../docs/subjects/evaluation-and-research/examples/artifacts-evidence-lineage.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from artifacts.identity import artifact_id, file_sha256

inputs = {"schema": "example-v1", "rows": 2}
same_inputs = {"rows": 2, "schema": "example-v1"}
identity = artifact_id("synthetic-ledger", inputs)
assert identity == artifact_id("synthetic-ledger", same_inputs)
assert identity != artifact_id("synthetic-ledger", {**inputs, "rows": 3})

with TemporaryDirectory() as directory:
    payload = Path(directory) / "ledger.csv"
    payload.write_bytes(b"position,net_pnl\nA,4\nB,-1\n")
    original_digest = file_sha256(payload)
    lineage = {"artifact_id": str(identity), "sha256": original_digest}
    assert file_sha256(payload) == lineage["sha256"]

    payload.write_bytes(b"position,net_pnl\nA,4\nB,-2\n")
    assert file_sha256(payload) != lineage["sha256"]
    assert str(artifact_id("synthetic-ledger", inputs)) == lineage["artifact_id"]

print("Semantic ID:", lineage["artifact_id"])
print("Saved payload digest:", lineage["sha256"])
print("A subsequent payload change was detected.")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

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

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
