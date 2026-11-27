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

1. [production caller: `_check_arm_reconciliation`](../../../../experiments/registry/projection.py#L132)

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

2. [production caller: `_check_outcomes`](../../../../experiments/registry/projection.py#L166)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    for row in tables.get("evaluations", {}).values():
        statuses[row["attempt_id"]].add(row["status"])
    for (attempt_id,), attempt in tables.get("run_attempts", {}).items():
        seen = statuses.get(attempt_id, set())
        if seen and seen != {attempt["scientific_outcome"]}:
            raise RegistryIntegrityError(
                f"attempt {attempt_id} reports {attempt['scientific_outcome']} "
                f"but its evaluations state {sorted(seen)}"
            )
        if not seen and attempt["scientific_outcome"] != NOT_EVALUATED:
            raise RegistryIntegrityError(f"attempt {attempt_id} has an outcome but no evaluation")
    counts: dict[str, int] = defaultdict(int)
    for row in tables.get("metrics", {}).values():
        counts[row["evaluation_id"]] += 1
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

1. [test fixture: `test_an_outcome_without_any_evaluation_is_refused`](../../../../tests/unit/experiments/test_result_registry_guards.py#L91)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_an_outcome_without_any_evaluation_is_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)
    work = tmp_path / "work"
    work.mkdir()
    _attempt(
        layout,
# … caller assertions omitted …
```

2. [test fixture: `test_an_evaluation_missing_one_metric_row_is_refused`](../../../../tests/unit/experiments/test_result_registry_guards.py#L108)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_an_evaluation_missing_one_metric_row_is_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)
    work = tmp_path / "work"
    work.mkdir()
    _attempt(layout, work, "complete", metrics=lambda rows: rows[1:])
    with pytest.raises(RegistryIntegrityError, match="metric rows, expected"):
        rebuild_registry(layout, BlobStore(layout.blobs))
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

1. [test fixture: `publish_study`](../../../../tests/unit/experiments/result_registry_support.py#L299)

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

2. [test fixture: `_attempt`](../../../../tests/unit/experiments/test_result_registry_guards.py#L62)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    _, plan, _ = support.synthetic_effective()
    run = next(r for r in plan.runs if r.identity.seed == 1 and r.variants == ("shared",))
    ledger = support.write_scenario(work / f"ledger-{scenario}", scenario)
    rows: dict[str, Any] = attempt_with_evaluation_rows(
        BlobStore(layout.blobs),
        identity=run.identity,
        attempt_number=1,
        ledger_dir=ledger,
        window=WINDOW,
        config_bytes=config_bytes("shared", 1),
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

1. [test fixture: `test_a_failed_rebuild_removes_its_staging_file_and_keeps_the_model`](../../../../tests/unit/experiments/test_result_registry_guards.py#L159)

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

2. [test fixture: `test_lineage_detects_a_read_model_that_disagrees_with_its_chunks`](../../../../tests/unit/experiments/test_result_registry_guards.py#L421)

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

1. [test fixture: `_republish_metrics_as_version_zero`](../../../../tests/unit/experiments/test_result_registry_projection.py#L370)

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
