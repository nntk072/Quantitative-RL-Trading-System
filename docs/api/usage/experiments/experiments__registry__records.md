# Experiments · `registry.records`

This page contains 6 public callable records owned by `experiments.registry.records`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RegistryConflictError`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Two publications state different rows for the same key.

**Exact API:** {py:obj}`experiments.registry.records.RegistryConflictError` · **Source:** [experiments/registry/records.py:42](../../../../experiments/registry/records.py#L42)

**Observed usage:**

1. [production caller: `_reconcile`](../../../../experiments/registry/projection.py#L112)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                if existing is None:
                    bucket[key] = row
                elif existing == row:
                    duplicates[name] += 1
                else:
                    raise RegistryConflictError(f"{name} {key} is stated differently twice")
    return tables, dict(duplicates)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryIntegrityError`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** A publication, row, reference or reconciliation check failed; the projection is refused.

**Exact API:** {py:obj}`experiments.registry.records.RegistryIntegrityError` · **Source:** [experiments/registry/records.py:38](../../../../experiments/registry/records.py#L38)

**Observed usage:**

1. [production caller: `record_checkpoint`](../../../../experiments/registry/checkpoint_completion.py#L107)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    kind, declared_sha, steps = declared_checkpoint(manifest)
    if not checkpoint_path.is_file():
        raise ValueError(f"checkpoint file is missing: {checkpoint_path}")
    actual_sha = _sha256_file(checkpoint_path)
    if actual_sha != declared_sha:
        raise RegistryIntegrityError(
            f"checkpoint SHA-256 {actual_sha} does not match the manifest's {declared_sha}"
        )
    layout = RegistryLayout(root)
    blobs = BlobStore(layout.blobs)
    ref = blobs.put_file(checkpoint_path, media_type=CHECKPOINT_MEDIA_TYPE)
    attempt = attempt_key(identity, attempt_number)
    rows = {
# … caller assertions omitted …
```

2. [production caller: `_check_arm_reconciliation`](../../../../experiments/registry/projection.py#L132)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    for row in tables.get("comparison_memberships", {}).values():
        by_study[row["study_id"]].append(row)
    for (study_id,), study in tables.get("study_specs", {}).items():
        members = by_study.get(study_id, [])
        if len(members) != study["expected_arm_seed_pairs"]:
            raise RegistryIntegrityError(
                f"study {study_id}: {len(members)} arm-seed memberships, "
                f"expected {study['expected_arm_seed_pairs']}"
            )
        distinct = {member["run_id"] for member in members}
        if len(distinct) != study["expected_unique_runs"]:
            raise RegistryIntegrityError(
                f"study {study_id}: {len(distinct)} unique runs, "
                f"expected {study['expected_unique_runs']}"
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryLayout`

**Kind:** class · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Locations of the canonical publications, blob store and disposable read model.

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout` · **Source:** [experiments/registry/records.py:47](../../../../experiments/registry/records.py#L47)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_attempts_are_published_to_the_run_registry`](../../../../tests/unit/experiments/test_experiment_run_resume_identity.py#L266)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert (
        _run_controller(monkeypatch, controller_root, resume=False, variant_effective=recorded) == 1
    )

    layout = RegistryLayout(out / "registry")
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
# … caller assertions omitted …
```

2. [test fixture: `test_declared_checkpoint_is_published_with_its_kind_and_step`](../../../../tests/unit/experiments/test_result_registry_checkpoint.py#L42)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_declared_checkpoint_is_published_with_its_kind_and_step(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryLayout.blobs`

**Kind:** method · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Return the blob store root used for content-addressed objects.

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout.blobs` · **Source:** [experiments/registry/records.py:66](../../../../experiments/registry/records.py#L66)

**Inputs and outputs:**

- **Returns:**

  ```text
  Blob store directory.
  ```

**Observed usage:**

1. [test fixture: `publish_study`](../../../../tests/unit/experiments/result_registry_support.py#L302)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    families, plan, effective = synthetic_effective()
    blobs = BlobStore(layout.blobs)
    publish_rows(
        layout,
        "planner",
        merge_rows(
            dataset_and_feature_rows(),
# … caller assertions omitted …
```

2. [test fixture: `test_attempts_are_published_to_the_run_registry`](../../../../tests/unit/experiments/test_experiment_run_resume_identity.py#L267)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert (
        _run_controller(monkeypatch, controller_root, resume=False, variant_effective=recorded) == 1
    )

    layout = RegistryLayout(out / "registry")
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
            "SELECT attempt_id, resume_id, engineering_status, scientific_outcome, code_identity"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RegistryLayout.database`

**Kind:** method · **Status:** stable · **Owner:** `experiments.registry.records`

**Purpose:** Return the disposable DuckDB read model path.

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout.database` · **Source:** [experiments/registry/records.py:75](../../../../experiments/registry/records.py#L75)

**Inputs and outputs:**

- **Returns:**

  ```text
  Read model file.
  ```

**Observed usage:**

1. [test fixture: `test_a_failed_rebuild_removes_its_staging_file_and_keeps_the_model`](../../../../tests/unit/experiments/test_result_registry_guards.py#L160)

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

2. [test fixture: `test_lineage_detects_a_read_model_that_disagrees_with_its_chunks`](../../../../tests/unit/experiments/test_result_registry_guards.py#L423)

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

**Exact API:** {py:obj}`experiments.registry.records.RegistryLayout.publications` · **Source:** [experiments/registry/records.py:57](../../../../experiments/registry/records.py#L57)

**Inputs and outputs:**

- **Returns:**

  ```text
  Publication directory.
  ```

**Observed usage:**

1. [test fixture: `_republish_metrics_as_version_zero`](../../../../tests/unit/experiments/test_result_registry_projection.py#L371)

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

2. [test fixture: `test_cli_refuses_a_tampered_publication_store`](../../../../tests/unit/experiments/test_result_registry_queries.py#L205)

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
