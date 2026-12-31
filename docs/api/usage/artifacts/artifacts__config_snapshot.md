# Artifacts · `config_snapshot`

This page contains 1 public callable records owned by `artifacts.config_snapshot`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `write_config_snapshot`

**Kind:** function · **Status:** stable · **Owner:** `artifacts.config_snapshot`

**Purpose:** Write a resolved ``config.yaml`` once, rejecting identity rewrites.

**Exact API:** {py:obj}`artifacts.config_snapshot.write_config_snapshot` · **Source:** [artifacts/config_snapshot.py:13](../../../../artifacts/config_snapshot.py#L13)

**Inputs and outputs:**

- **Args:**

  ```text
  run_dir: Run directory that receives ``config.yaml``.
  config: OmegaConf config or plain mapping, serialized with interpolations resolved.
  ```

- **Returns:**

  ```text
  Path of ``config.yaml``; an identical existing file is left untouched.
  ```

- **Raises:**

  ```text
  FileExistsError: If ``config.yaml`` already exists with different contents.
  ```

**Observed usage:**

1. [test fixture: `test_config_snapshot_normalizes_mapping_and_keeps_existing_identical_content`](../../../../tests/unit/artifacts/test_artifact_lifecycle.py#L89)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_config_snapshot_normalizes_mapping_and_keeps_existing_identical_content(
    tmp_path: Path,
) -> None:
    first = write_config_snapshot(tmp_path, {"seed": 42, "algorithm": "ppo"})

    assert first == tmp_path / "config.yaml"
    assert "seed: 42" in first.read_text(encoding="utf-8")
    assert write_config_snapshot(tmp_path, {"seed": 42, "algorithm": "ppo"}) == first
```

2. [test fixture: `test_frozen_cpu_checkpoint_load_reproduces_prediction_and_identity`](../../../../tests/unit/models/test_action_schema_sb3_roundtrip.py#L100)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "seed": 1729,
        "observation_shape": [3],
        "action_shape": [6],
        "policy": "MlpPolicy",
    }
    config_path = write_config_snapshot(tmp_path, frozen_config)
    model = PPO("MlpPolicy", _TinyEnv(), n_steps=2, batch_size=2, device="cpu", seed=1729)
    checkpoint_path = tmp_path / "synthetic_policy.zip"
    model.save(checkpoint_path)

    config_digest = file_sha256(config_path)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
