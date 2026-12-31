# Artifacts · `atomic`

This page contains 2 public callable records owned by `artifacts.atomic`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `write_json_atomic`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.atomic`

**Purpose:** Atomically serialize JSON using the repository's canonical formatting.

**Exact API:** {py:obj}`artifacts.atomic.write_json_atomic` · **Source:** [artifacts/atomic.py:215](../../../../artifacts/atomic.py#L215)

**Inputs and outputs:**

- **Args:**

  ```text
  path: Destination file to create or replace.
  value: JSON-serializable object, written with sorted keys, two-space indent, and a trailing newline.
  default: ``json.dumps`` fallback for unserializable objects; ``None`` raises ``TypeError`` instead.
  new_file_mode: POSIX mode bits applied only when ``path`` does not yet exist.
  ```

- **Returns:**

  ```text
  The destination path after the atomic replace succeeds.
  ```

**Observed usage:**

1. [test fixture: `_persist`](../../../../tests/integration/parity/test_manifest_persistence.py#L43)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _persist(run_dir: Path, store: BlobStore, manifest_text: str) -> dict[str, Any]:
    ref = store.put_bytes(manifest_text.encode("utf-8"), media_type=MANIFEST_MEDIA_TYPE)
    record = {
        "schema_version": 1,
        "semantics_version": qrl_native.execution_semantics_version(),
        "manifest": {"key": ref.key, "media_type": ref.media_type, "sha256": ref.sha256},
    }
    write_json_atomic(run_dir / RUN_RECORD, record, default=None)
    write_file_index(run_dir)
    return record
```

2. [test fixture: `test_atomic_writers_create_parent_and_replace_content`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L174)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_atomic_writers_create_parent_and_replace_content(tmp_path: Path) -> None:
    text_path = tmp_path / "nested" / "report.txt"
    json_path = tmp_path / "nested" / "manifest.json"

    assert write_text_atomic(text_path, "complete\n") == text_path
    assert write_json_atomic(json_path, {"b": 2, "a": 1}) == json_path
    assert text_path.read_text(encoding="utf-8") == "complete\n"
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `write_text_atomic`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.atomic`

**Purpose:** Write text by replacing the destination atomically.

**Exact API:** {py:obj}`artifacts.atomic.write_text_atomic` · **Source:** [artifacts/atomic.py:181](../../../../artifacts/atomic.py#L181)

**Inputs and outputs:**

- **Args:**

  ```text
  path: Destination file.
  text: Complete text to write.
  encoding: Text encoding used for the temporary and destination files.
  new_file_mode: Optional permissions for a newly created destination.
  ```

- **Returns:**

  ```text
  The destination path after the atomic replace succeeds.
  ```

**Observed usage:**

1. [test fixture: `test_atomic_writers_create_parent_and_replace_content`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L173)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_atomic_writers_create_parent_and_replace_content(tmp_path: Path) -> None:
    text_path = tmp_path / "nested" / "report.txt"
    json_path = tmp_path / "nested" / "manifest.json"

    assert write_text_atomic(text_path, "complete\n") == text_path
    assert write_json_atomic(json_path, {"b": 2, "a": 1}) == json_path
    assert text_path.read_text(encoding="utf-8") == "complete\n"
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
```

2. [production caller: `write_json_atomic`](../../../../artifacts/atomic.py#L236)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def write_json_atomic(
    path: str | Path,
    value: Any,
    *,
    default: Callable[[Any], Any] | None = str,
    new_file_mode: int | None = None,
) -> Path:
    return write_text_atomic(
        path,
        json.dumps(value, indent=2, sort_keys=True, default=default) + "\n",
        new_file_mode=new_file_mode,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
