# Experiments · `registry.records`

This page contains 6 public callable records owned by `experiments.registry.records`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RegistryConflictError`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Two publications state different rows for the same key.

**Exact API:** {py:obj}`experiments.registry.records.RegistryConflictError` · **Source:** [experiments/registry/records.py:47](../../../../experiments/registry/records.py#L47)

**Observed usage:**

1. [production caller: `_publish_baseline_promotion`](../../../../experiments/registry/baseline_promotion.py#L132)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            row["run_id"] == source_run_id for row in publication.tables.get("run_specs", ())
        )
        for row in publication.tables.get("baseline_promotions", ()):
            previous = existing_promotions.setdefault(row["promotion_id"], row)
            if previous != row:
                raise RegistryConflictError(
                    f"baseline promotion {row['promotion_id']} has conflicting published rows"
                )
    if not source_found:
        raise RegistryIntegrityError(
            f"baseline promotion source run is not registered: {source_run_id}"
        )
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
# … caller assertions omitted …
```

2. [production caller: `promote_and_publish_baseline`](../../../../experiments/registry/baseline_promotion.py#L236)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            or (
                expected_source_sha256 is not None
                and stored_promotion.get("source_sha256") != expected_source_sha256
            )
        ):
            raise RegistryConflictError(
                "existing baseline destination conflicts with requested promotion"
            )
        payload = promoted_path / "payload"
        if not payload.exists() or payload_sha256(payload) != stored_promotion.get(
            "payload_sha256"
        ):
            raise RegistryIntegrityError(
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryIntegrityError`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** A publication, row, reference or reconciliation check failed; the projection is refused.

**Exact API:** {py:obj}`experiments.registry.records.RegistryIntegrityError` · **Source:** [experiments/registry/records.py:43](../../../../experiments/registry/records.py#L43)

**Observed usage:**

1. [production caller: `publish_baseline_promotion`](../../../../experiments/registry/baseline_promotion.py#L71)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def publish_baseline_promotion(
    layout: RegistryLayout,
    *,
    promotion_id: str,
    source_run_id: str,
    manifest_bytes: bytes,
    validation_evidence_bytes: bytes,
    status: str,
    decided_at: str,
    producer: str = "baseline-promotion",
) -> Publication:
    if status == "promoted":
        raise RegistryIntegrityError(
            "promoted status requires promote_and_publish_baseline validation"
        )
    return _publish_baseline_promotion(
        layout,
        promotion_id=promotion_id,
        source_run_id=source_run_id,
        manifest_bytes=manifest_bytes,
        validation_evidence_bytes=validation_evidence_bytes,
        status=status,
        decided_at=decided_at,
        producer=producer,
    )
```

2. [production caller: `_publish_baseline_promotion`](../../../../experiments/registry/baseline_promotion.py#L136)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            if previous != row:
                raise RegistryConflictError(
                    f"baseline promotion {row['promotion_id']} has conflicting published rows"
                )
    if not source_found:
        raise RegistryIntegrityError(
            f"baseline promotion source run is not registered: {source_run_id}"
        )
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    evidence_digest = hashlib.sha256(validation_evidence_bytes).hexdigest()
    if manifest_digest == evidence_digest:
        raise RegistryIntegrityError(
            "baseline manifest and validation evidence must have distinct roles"
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryLayout`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Locations of the canonical publications, blob store and disposable read model.

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout` · **Source:** [experiments/registry/records.py:52](../../../../experiments/registry/records.py#L52)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_synthetic_run_publication_joins_each_dev_arm_model_and_ledger`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L303)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_synthetic_run_publication_joins_each_dev_arm_model_and_ledger(
    tmp_path: Path,
) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _ = registry_support.publish_study(layout, work)
    blobs = BlobStore(layout.blobs)
    identity = plan.runs[0].identity
# … caller assertions omitted …
```

2. [test fixture: `test_process_exit_leaves_registered_attempt_unresolved_for_recovery`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L658)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_process_exit_leaves_registered_attempt_unresolved_for_recovery(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _effective = registry_support.publish_study(layout, work)
    identity = plan.runs[0].identity
    config_path = tmp_path / "config.yaml"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryLayout.blobs`

**Kind:** method · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Return the blob store root used for content-addressed objects.

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout.blobs` · **Source:** [experiments/registry/records.py:71](../../../../experiments/registry/records.py#L71)

**Inputs and outputs:**

- **Returns:**

  ```text
  Blob store directory.
  ```

**Observed usage:**

1. [test fixture: `test_synthetic_run_publication_joins_each_dev_arm_model_and_ledger`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L307)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "study-work"
    work.mkdir()
    plan, _ = registry_support.publish_study(layout, work)
    blobs = BlobStore(layout.blobs)
    identity = plan.runs[0].identity
    con = open_registry(layout, blobs)
    try:
        identity = registered_run_identity(
            con, study_id=registry_support.STUDY, run_id=identity.run_id
# … caller assertions omitted …
```

2. [test fixture: `test_process_exit_leaves_registered_attempt_unresolved_for_recovery`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L704)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        text=True,
        timeout=30,
    )
    assert completed.returncode == 23, completed.stderr

    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        unresolved = incomplete_attempts(con).rows
    finally:
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryLayout.database`

**Kind:** method · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Return the disposable DuckDB read model path.

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout.database` · **Source:** [experiments/registry/records.py:80](../../../../experiments/registry/records.py#L80)

**Inputs and outputs:**

- **Returns:**

  ```text
  Read model file.
  ```

**Observed usage:**

1. [test fixture: `test_a_failed_rebuild_removes_its_staging_file_and_keeps_the_model`](../../../../tests/integration/parity/test_result_registry_guards.py#L164)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    layout = RegistryLayout(tmp_path / "reg")
    work = tmp_path / "work"
    work.mkdir()
    support.publish_study(layout, work)
    rebuild_registry(layout, BlobStore(layout.blobs))
    before = layout.database.read_bytes()

    def explode(*_args: Any, **_kwargs: Any) -> dict[str, int]:
        raise RuntimeError("disk full while staging")

    monkeypatch.setattr(projection, "_build_database", explode)
# … caller assertions omitted …
```

2. [test fixture: `test_lineage_detects_a_read_model_that_disagrees_with_its_chunks`](../../../../tests/integration/parity/test_result_registry_guards.py#L654)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_lineage_detects_a_read_model_that_disagrees_with_its_chunks(
    tmp_path: Path, column: str, value: str, message: str
) -> None:
    layout, blobs, evaluation_id, _ = _built_evaluation(tmp_path)
    writer = duckdb.connect(str(layout.database))
    try:
        writer.execute(
            f"UPDATE ledger_artifacts SET {column} = {value} "
            "WHERE evaluation_id = ? AND table_name = 'trades'",
            [evaluation_id],
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryLayout.publications`

**Kind:** method · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Return the directory of canonical publication files.

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout.publications` · **Source:** [experiments/registry/records.py:62](../../../../experiments/registry/records.py#L62)

**Inputs and outputs:**

- **Returns:**

  ```text
  Publication directory.
  ```

**Observed usage:**

1. [test fixture: `_republish_metrics_as_version_zero`](../../../../tests/integration/parity/test_result_registry_projection.py#L617)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    target.publications.mkdir(parents=True)
    for _digest, path in list_publication_files(source):
        document = json.loads(path.read_text(encoding="utf-8"))
        if "metrics" in document["tables"]:
            rows = []
            for row in document["tables"]["metrics"]:
# … caller assertions omitted …
```

2. [test fixture: `test_cli_refuses_a_tampered_publication_store`](../../../../tests/integration/parity/test_result_registry_queries.py#L205)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_cli_refuses_a_tampered_publication_store(
    registry: tuple[RegistryLayout, BlobStore], capsys: pytest.CaptureFixture[str]
) -> None:
    layout, _ = registry
    victim = next(layout.publications.glob("*.json"))
    victim.chmod(0o644)
    victim.write_bytes(b"{}")
    assert cli.main(["--root", str(layout.root), "compare"]) == 2
    assert "registry error" in capsys.readouterr().err
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
