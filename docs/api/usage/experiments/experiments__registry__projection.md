# Experiments · `registry.projection`

This page contains 4 public callable records owned by `experiments.registry.projection`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RebuildReport`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.projection`

**Purpose:** What a rebuild read, reconciled, verified and published.

**Exact API:** {py:obj}`experiments.registry.projection.RebuildReport` · **Source:** [experiments/registry/projection.py:58](../../../../experiments/registry/projection.py#L58)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `rebuild_registry`](../../../../experiments/registry/projection.py#L474)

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

**Exact API:** {py:obj}`experiments.registry.projection.ensure_registry` · **Source:** [experiments/registry/projection.py:538](../../../../experiments/registry/projection.py#L538)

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

1. [test fixture: `test_rebuild_after_deleting_the_read_model_reproduces_counts_and_metrics`](../../../../tests/integration/parity/test_result_registry_projection.py#L93)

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

2. [test fixture: `test_a_model_with_another_schema_version_is_rebuilt`](../../../../tests/integration/parity/test_result_registry_projection.py#L392)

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

**Exact API:** {py:obj}`experiments.registry.projection.open_registry` · **Source:** [experiments/registry/projection.py:554](../../../../experiments/registry/projection.py#L554)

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

1. [test fixture: `test_synthetic_run_publication_joins_each_dev_arm_model_and_ledger`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L309)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _ = registry_support.publish_study(layout, work)
    blobs = BlobStore(layout.blobs)
    identity = plan.runs[0].identity
    con = open_registry(layout, blobs)
    try:
        identity = registered_run_identity(
            con, study_id=registry_support.STUDY, run_id=identity.run_id
        )
    finally:
# … caller assertions omitted …
```

2. [test fixture: `test_process_exit_leaves_registered_attempt_unresolved_for_recovery`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L706)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    assert completed.returncode == 23, completed.stderr

    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        unresolved = incomplete_attempts(con).rows
    finally:
        con.close()
    attempt_id = f"{identity.resume_id}/attempt-002"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `rebuild_registry`

**Kind:** function · **Status:** stable · **Owner:** `experiments.registry.projection`

**Purpose:** Rebuild the read model from every canonical publication and publish it atomically.

**Exact API:** {py:obj}`experiments.registry.projection.rebuild_registry` · **Source:** [experiments/registry/projection.py:432](../../../../experiments/registry/projection.py#L432)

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

1. [test fixture: `test_synthetic_run_publication_joins_each_dev_arm_model_and_ledger`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L483)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        evaluations=tuple(inputs),
        config_bytes=b"synthetic config",
        code_identity=registry_support.CODE,
    )
    publish_rows(layout, "supervised-controls-caller-integration", rows)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        joined = con.execute(
            "SELECT e.metric_window, e.status, e.is_no_trade, e.is_negative, "
            "e.model_artifact_sha256, e.ledger_identity, a.run_id, a.attempt_number, "
# … caller assertions omitted …
```

2. [test fixture: `test_process_exit_leaves_registered_attempt_unresolved_for_recovery`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L705)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        timeout=30,
    )
    assert completed.returncode == 23, completed.stderr

    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        unresolved = incomplete_attempts(con).rows
    finally:
        con.close()
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
