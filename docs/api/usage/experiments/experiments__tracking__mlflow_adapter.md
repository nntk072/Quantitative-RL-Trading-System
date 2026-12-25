# Experiments · `tracking.mlflow_adapter`

This page contains 5 public callable records owned by `experiments.tracking.mlflow_adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `MetricProjection`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.mlflow_adapter`

**Purpose:** One registry metric identified by evaluation, window, name, and aggregation.

**Exact API:** {py:obj}`experiments.tracking.mlflow_adapter.MetricProjection` · **Source:** [experiments/tracking/mlflow_adapter.py:16](../../../../experiments/tracking/mlflow_adapter.py#L16)

**Observed usage:**

1. [test fixture: `project_once`](../../../../tests/unit/experiments/test_tracking_optional_backends.py#L70)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        raw["run_id"],
                        raw["attempt_id"],
                        raw["engineering_status"],
                        raw["scientific_outcome"],
                        tuple(raw["artifact_sha256"]),
                        tuple(MetricProjection(**metric) for metric in raw["metrics"]),
                    )
                run = client.create_run(
                    experiment_id,
                    tags={
                        "qrl.publication_sha256": projection.publication_sha256,
# … caller assertions omitted …
```

2. [production caller: `_snapshot`](../../../../experiments/tracking/mlflow_adapter.py#L105)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    blobs = BlobStore(layout.blobs)
    for digest in hashes:
        blobs.verified_path(digest)
    metrics = tuple(
        MetricProjection(
            row["evaluation_id"],
            row["metric_name"],
            row["metric_window"],
            row["aggregation"],
            row["value"],
            row["unit"],
            row["validity"],
        )
        for row in tables.get("metrics", ())
        if row["evaluation_id"] in evaluations
    )
    return RunProjection(
        publication_sha256,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `MlflowProjectionClient`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.mlflow_adapter`

**Purpose:** Binding for a pinned backend that can atomically reconcile a projection key.

**Exact API:** {py:obj}`experiments.tracking.mlflow_adapter.MlflowProjectionClient` · **Source:** [experiments/tracking/mlflow_adapter.py:41](../../../../experiments/tracking/mlflow_adapter.py#L41)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MlflowProjectionClient(...)
```

**Lifecycle context:** Binding for a pinned backend that can atomically reconcile a projection key.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `RunProjection`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.mlflow_adapter`

**Purpose:** Descriptive metadata keyed by the immutable publication digest and attempt ID.

**Exact API:** {py:obj}`experiments.tracking.mlflow_adapter.RunProjection` · **Source:** [experiments/tracking/mlflow_adapter.py:29](../../../../experiments/tracking/mlflow_adapter.py#L29)

**Observed usage:**

1. [production caller: `_snapshot`](../../../../experiments/tracking/mlflow_adapter.py#L117)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            row["validity"],
        )
        for row in tables.get("metrics", ())
        if row["evaluation_id"] in evaluations
    )
    return RunProjection(
        publication_sha256,
        attempt["run_id"],
        attempt_id,
        attempt["engineering_status"],
        attempt["scientific_outcome"],
        tuple(sorted(hashes)),
        metrics,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `project_run`

**Kind:** function · **Status:** stable · **Owner:** `experiments.tracking.mlflow_adapter`

**Purpose:** Send one digest-verified registry snapshot and compare the stored metadata.

**Exact API:** {py:obj}`experiments.tracking.mlflow_adapter.project_run` · **Source:** [experiments/tracking/mlflow_adapter.py:128](../../../../experiments/tracking/mlflow_adapter.py#L128)

**Inputs and outputs:**

- **Args:**

  ```text
  client: Optional binding with conditional, immutable writes.
  layout: Authoritative local registry and blob-store layout.
  publication_sha256: Digest naming the canonical publication file.
  attempt_id: Attempt recorded in that publication.
  ```

- **Returns:**

  ```text
  Matching stored metadata for the attempt snapshot.
  ```

- **Raises:**

  ```text
  TrackingError: If the identity is invalid, missing, ambiguous or disagrees with the client.
  RegistryIntegrityError: If the local publication fails registry validation.
  ArtifactIntegrityError: If a referenced blob fails local integrity checks.
  OSError: If a local file cannot be read.
  ```

**Observed usage:**

1. [production caller: `main`](../../../../experiments/runs/execution.py#L1714)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        attempt_id = attempt_key(
                            effective_variant.run_identity(int(job["seed"])),
                            int(job["attempts"]),
                        )
                        try:
                            project_run(
                                tracking_client,
                                RegistryLayout(out / "registry"),
                                publication.digest(),
                                attempt_id,
                            )
                        except (TrackingError, OSError, ValueError) as exc:
                            tracking_error = f"{type(exc).__name__}: {exc}"
                            job["tracking_error"] = tracking_error
                            try:
                                record(
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`

## `MlflowProjectionClient.project_once`

**Kind:** method · **Status:** stable · **Owner:** `experiments.tracking.mlflow_adapter`

**Purpose:** Create the projection if absent, or read the existing immutable record.

**Exact API:** {py:obj}`experiments.tracking.mlflow_adapter.MlflowProjectionClient.project_once` · **Source:** [experiments/tracking/mlflow_adapter.py:44](../../../../experiments/tracking/mlflow_adapter.py#L44)

**Inputs and outputs:**

- **Args:**

  ```text
  projection: Registry metadata keyed by ``(publication_sha256, attempt_id)``.
  ```

- **Returns:**

  ```text
  The stored metadata. The key must survive retries after an ambiguous reply.
  ```

**Observed usage:**

1. [production caller: `project_run`](../../../../experiments/tracking/mlflow_adapter.py#L156)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def project_run(
    client: MlflowProjectionClient, layout: RegistryLayout, publication_sha256: str, attempt_id: str
) -> RunProjection:
    from experiments.registry.records import parse_publication

    if not re.fullmatch(r"[0-9a-f]{64}", publication_sha256):
        raise TrackingError("MLflow requires a registry publication SHA-256")
    path = layout.publications / f"{publication_sha256}.json"
    publication = parse_publication(path.read_bytes(), digest=publication_sha256)
    projection = _snapshot(publication, layout, publication_sha256, attempt_id)
    try:
        stored = client.project_once(projection)
    except Exception:
        raise TrackingError("MLflow projection failed") from None
    if stored != projection:
        raise TrackingError("MLflow projection identity mismatch")
    return stored
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
