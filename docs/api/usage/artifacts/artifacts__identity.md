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

2. [test fixture: `test_frozen_cpu_checkpoint_load_reproduces_prediction_and_identity`](../../../../tests/unit/models/test_action_schema_sb3_roundtrip.py#L107)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    checkpoint_path = tmp_path / "synthetic_policy.zip"
    model.save(checkpoint_path)

    config_digest = file_sha256(config_path)
    checkpoint_digest = file_sha256(checkpoint_path)
    identity = artifact_id(
        "model_checkpoint",
        {"config_sha256": config_digest, "checkpoint_sha256": checkpoint_digest},
    )
    frozen_observation = np.array([0.25, -0.5, 0.75], dtype=np.float32)
    expected_prediction, _ = model.predict(frozen_observation, deterministic=True)

    loaded = load_sb3_checkpoint(checkpoint_path, device="cpu", algo="ppo")
    actual_prediction, _ = loaded.predict(frozen_observation, deterministic=True)
# … caller assertions omitted …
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

2. [test fixture: `test_registered_evaluation_input_is_development_only_and_binds_arm_model`](../../../../tests/integration/evaluation/test_supervised_candidate_controls.py#L258)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_registered_evaluation_input_is_development_only_and_binds_arm_model(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "arm.inference.json"
    model_path.write_bytes(b"synthetic inference bundle")
    model_sha = file_sha256(model_path)
    payload = {
        "equity": pd.Series([100.0, 101.0]),
        "trade_fill_event_ledger": pd.DataFrame(columns=["type", "position_complete"]),
        "evaluation": {
            "initial_balance": 100.0,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
