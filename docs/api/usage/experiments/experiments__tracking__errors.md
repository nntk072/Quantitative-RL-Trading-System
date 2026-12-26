# Experiments · `tracking.errors`

This page contains 1 public callable records owned by `experiments.tracking.errors`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TrackingError`

**Kind:** class · **Status:** stable · **Owner:** `experiments.tracking.errors`

**Purpose:** The tracking request was refused or its outcome could not be verified.

**Exact API:** {py:obj}`experiments.tracking.errors.TrackingError` · **Source:** [experiments/tracking/errors.py:4](../../../../experiments/tracking/errors.py#L4)

**Observed usage:**

1. [production caller: `verify_dataset_version`](../../../../experiments/tracking/dvc_adapter.py#L63)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    from artifacts.identity import file_sha256
    from market_data.partitioned_bars import MANIFEST_NAME

    if version.remote not in approved_remotes or not re.fullmatch(r"[\w.-]+", version.remote):
        raise TrackingError("DVC remote is not approved")
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", version.revision):
        raise TrackingError("DVC requires an immutable Git revision")
    digest = file_sha256(dataset_root / MANIFEST_NAME)
    if digest != dataset_root.name:
        raise TrackingError("DVC local manifest identity mismatch")
# … caller assertions omitted …
```

2. [production caller: `_snapshot`](../../../../experiments/tracking/mlflow_adapter.py#L83)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    from artifacts.blobs import BlobStore

    tables = publication.tables
    attempts = [row for row in tables.get("run_attempts", ()) if row["attempt_id"] == attempt_id]
    if len(attempts) != 1:
        raise TrackingError("MLflow projection requires exactly one matching attempt")
    attempt = attempts[0]
    evaluations = {
        row["evaluation_id"]: row["ledger_identity"]
        for row in tables.get("evaluations", ())
        if row["attempt_id"] == attempt_id
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/experiments/index`
