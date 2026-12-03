# Experiments · `registry.projection`

This page contains 4 public callable records owned by `experiments.registry.projection`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RebuildReport`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.projection`

**Purpose:** What a rebuild read, reconciled, verified and published.

**Exact API:** {py:obj}`experiments.registry.projection.RebuildReport` · **Source:** [experiments/registry/projection.py:55](../../../../experiments/registry/projection.py#L55)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `rebuild_registry`](../../../../experiments/registry/projection.py#L345)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            os.replace(staging, layout.database)
            published = True
        finally:
            if not published:
                _remove_database_files(staging)
    return RebuildReport(
        publications=len(files),
        fingerprint=fingerprint,
        row_counts=counts,
        duplicate_rows=duplicates,
        blobs_verified=verified,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `ensure_registry`

**Kind:** function · **Status:** stable · **Owner:** `experiments.registry.projection`

**Purpose:** Rebuild the read model only when it is not current.

**Exact API:** {py:obj}`experiments.registry.projection.ensure_registry` · **Source:** [experiments/registry/projection.py:409](../../../../experiments/registry/projection.py#L409)

**Inputs and outputs:**

- **Args:**

  ```text
  layout: Registry layout.
  blobs: Blob store for verification during a rebuild.
  ```

- **Returns:**

  ```text
  True when a rebuild ran.
  ```

**Observed usage:**

1. [test fixture: `test_rebuild_after_deleting_the_read_model_reproduces_counts_and_metrics`](../../../../tests/unit/experiments/test_result_registry_projection.py#L87)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_rebuild_after_deleting_the_read_model_reproduces_counts_and_metrics(
    tmp_path: Path,
) -> None:
    layout, blobs = _published(tmp_path)
    first = rebuild_registry(layout, blobs)
    before = _snapshot(layout, blobs)
    layout.database.unlink()
    second = rebuild_registry(layout, blobs)
    assert _snapshot(layout, blobs) == before
    assert second.fingerprint == first.fingerprint
    assert dict(second.row_counts) == dict(first.row_counts)
    assert registry_is_current(layout)
    assert ensure_registry(layout, blobs) is False
```

2. [test fixture: `test_a_model_with_another_schema_version_is_rebuilt`](../../../../tests/unit/experiments/test_result_registry_projection.py#L253)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "UPDATE registry_meta SET value = 'result-registry.v0' WHERE key = 'schema_version'"
        )
    finally:
        con.close()
    assert not registry_is_current(layout)
    ensure_registry(layout, blobs)
    assert registry_is_current(layout)
    con = duckdb.connect(str(layout.database), read_only=True)
    try:
        version = scalar(con, "SELECT value FROM registry_meta WHERE key = 'schema_version'")
        assert version == REGISTRY_SCHEMA_VERSION
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `open_registry`

**Kind:** function · **Status:** stable · **Owner:** `experiments.registry.projection`

**Purpose:** Bring the read model up to date, then open it read-only.

**Exact API:** {py:obj}`experiments.registry.projection.open_registry` · **Source:** [experiments/registry/projection.py:425](../../../../experiments/registry/projection.py#L425)

**Inputs and outputs:**

- **Args:**

  ```text
  layout: Registry layout.
  blobs: Blob store for verification during a rebuild.
  ```

- **Returns:**

  ```text
  A read-only connection to the current read model.
  ```

**Observed usage:**

1. [test fixture: `test_attempts_are_published_to_the_run_registry`](../../../../tests/unit/experiments/test_experiment_run_resume_identity.py#L269)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )

    layout = RegistryLayout(out / "registry")
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
            "SELECT attempt_id, resume_id, engineering_status, scientific_outcome, code_identity"
            " FROM run_attempts"
        ).fetchall()
# … caller assertions omitted …
```

2. [test fixture: `test_declared_checkpoint_is_published_with_its_kind_and_step`](../../../../tests/unit/experiments/test_result_registry_checkpoint.py#L62)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        attempt_number=1,
        manifest=_manifest(sha, kind="inference_only"),
        checkpoint_path=path,
    )
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        row = con.execute("SELECT kind, step, artifact_sha256 FROM checkpoints").fetchall()
    finally:
        con.close()

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `rebuild_registry`

**Kind:** function · **Status:** stable · **Owner:** `experiments.registry.projection`

**Purpose:** Rebuild the read model from every canonical publication and publish it atomically.

**Exact API:** {py:obj}`experiments.registry.projection.rebuild_registry` · **Source:** [experiments/registry/projection.py:306](../../../../experiments/registry/projection.py#L306)

**Inputs and outputs:**

- **Args:**

  ```text
  layout: Registry layout.
  blobs: Blob store holding every object the publications reference.
  ```

- **Returns:**

  ```text
  What was read, reconciled and verified.
  ```

- **Raises:**

  ```text
  ReadModelBusyError: If another writer holds the lock.
  RegistryIntegrityError: If a publication, reconciliation, arm, outcome, blob or
      reference check fails. The previous read model stays in place.
  ```

**Observed usage:**

1. [test fixture: `test_attempts_are_published_to_the_run_registry`](../../../../tests/unit/experiments/test_experiment_run_resume_identity.py#L268)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        _run_controller(monkeypatch, controller_root, resume=False, variant_effective=recorded) == 1
    )

    layout = RegistryLayout(out / "registry")
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
            "SELECT attempt_id, resume_id, engineering_status, scientific_outcome, code_identity"
            " FROM run_attempts"
# … caller assertions omitted …
```

2. [test fixture: `test_declared_checkpoint_is_published_with_its_kind_and_step`](../../../../tests/unit/experiments/test_result_registry_checkpoint.py#L61)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        identity=identity,
        attempt_number=1,
        manifest=_manifest(sha, kind="inference_only"),
        checkpoint_path=path,
    )
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        row = con.execute("SELECT kind, step, artifact_sha256 FROM checkpoints").fetchall()
    finally:
        con.close()
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
