# Configuration · `hashing`

This page contains 1 public callable records owned by `configuration.hashing`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `config_sha256`

**Kind:** function · **Status:** stable · **Owner:** `configuration.hashing`

**Purpose:** Hash the canonical representation of a configuration mapping.

**Exact API:** {py:obj}`configuration.hashing.config_sha256` · **Source:** [configuration/hashing.py:37](../../../../configuration/hashing.py#L37)

**Inputs and outputs:**

- **Args:**

  ```text
  config: Configuration values to serialize deterministically.
  ```

- **Returns:**

  ```text
  Lowercase SHA-256 hex digest.
  ```

**Observed usage:**

1. [test fixture: `test_configuration_serialization_and_repository_path_helpers`](../../../../tests/unit/configuration/test_configuration_helpers.py#L19)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_configuration_serialization_and_repository_path_helpers(tmp_path) -> None:
    config = {"b": 2, "a": 1}
    assert canonical_config_bytes(config) == b'{"a":1,"b":2}'
    assert len(config_sha256(config)) == 64

    paths = RepositoryPaths.from_root(tmp_path)
    assert paths.root == tmp_path.resolve()
    assert paths.outputs == tmp_path.resolve() / "outputs"
    with pytest.raises(FileNotFoundError, match="could not locate repository root"):
        repository_root(tmp_path)
```

2. [production caller: `registered_checkpoint_identity`](../../../../training/configuration/studio_checkpoint.py#L97)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raise ValueError("registered configuration must be a mapping")
    if not all(isinstance(key, str) for key in (*resolved, *snapshot_cfg)):
        raise ValueError("registered configuration keys must be strings")
    if not isinstance(resolved, dict) or not isinstance(snapshot_cfg, dict):
        raise ValueError("checkpoint configuration must be a mapping")
    if config_sha256(resolved) != config_sha256(snapshot_cfg):
        raise ValueError("checkpoint run snapshot differs from the resolved configuration")
    start, end = evaluation_period_start(cfg), evaluation_input_end(cfg)
    if not start or not end:
        raise ValueError("registered checkpoint requires a development window")
    return build_studio_checkpoint_identity(
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/configuration`
- Generated package reference: {doc}`../../generated/configuration/index`
