# Training · `configuration.variant_resolution`

This page contains 2 public callable records owned by `training.configuration.variant_resolution`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `resolve_variant`

**Kind:** function · **Status:** stable · **Owner:** `training.configuration.variant_resolution`

**Purpose:** Resolve one variant into a fully explicit, validated configuration.

**Exact API:** {py:obj}`training.configuration.variant_resolution.resolve_variant` · **Source:** [training/configuration/variant_resolution.py:201](../../../../training/configuration/variant_resolution.py#L201)

**Inputs and outputs:**

- **Args:**

  ```text
  name: Name used to identify the requested file, artifact, or item.
  experiments_path: Path or filename identifying the experiments.
  steps: Number of environment or optimization steps to run.
  seeds: Items supplied for the seeds, in input order.
  vae_path: Path or filename identifying the vae.
  config_overrides: Items supplied for the config overrides, in input order.
  ```

- **Returns:**

  ```text
  Mapping from ``str`` keys to ``Any`` values.
  ```

**Observed usage:**

1. [test fixture: `test_legacy_resolution_output_is_unchanged_by_the_registry`](../../../../tests/integration/parity/test_variant_registry_catalog.py#L43)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_legacy_resolution_output_is_unchanged_by_the_registry() -> None:
    expected = json.loads(LEGACY_HASHES.read_text(encoding="utf-8"))["resolved_sha256"]
    observed = {}
    for name in VARIANT_NAMES:
        resolved = resolve_variant(name, vae_path="probe.pth")
        observed[name] = hashlib.sha256(
            json.dumps(resolved, sort_keys=True, default=str).encode()
        ).hexdigest()
    assert observed == expected
```

2. [test fixture: `test_resolved_reasoning_treatment_uses_canonical_trade_setup_contract`](../../../../tests/unit/simulation/test_environment/test_trade_setup_factory_config.py#L194)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_resolved_reasoning_treatment_uses_canonical_trade_setup_contract() -> None:
    from training.configuration.variant_resolution import resolve_variant

    resolved = resolve_variant("rq_mtf_treatment_reasoning")

    overrides = set(resolved["overrides"])
    assert "env.trade_setup_actions=true" in overrides
    assert "ppo.policy_distribution=trade_setup_hybrid_v1" in overrides
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `train_args`

**Kind:** function · **Status:** stable · **Owner:** `training.configuration.variant_resolution`

**Purpose:** Arguments for ``python -m training.runner.training`` for one seed.

**Exact API:** {py:obj}`training.configuration.variant_resolution.train_args` · **Source:** [training/configuration/variant_resolution.py:595](../../../../training/configuration/variant_resolution.py#L595)

**Inputs and outputs:**

- **Args:**

  ```text
  resolved: Key-value data used for the resolved.
  seed: Random seed used to make sampling reproducible.
  ```

- **Returns:**

  ```text
  Values returned by ``train_args``, in the declared order.
  ```

**Observed usage:**

1. [test fixture: `test_resolution_formats_booleans_and_applies_data_grid_and_run_overrides`](../../../../tests/unit/training/test_variant_resolution.py#L78)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "probe",
        experiments_path=path,
        vae_path="/tmp/model.pth",
        config_overrides=[" env.seed = 9 "],
    )
    args = train_args(resolved, 7)

    assert _fmt(True) == "true"
    assert _fmt(False) == "false"
    assert resolved["steps"] == 50
    assert resolved["seeds"] == [5, 7]
# … caller assertions omitted …
```

2. [test fixture: `test_strategy_rungs_use_strategy_flag_not_name_override`](../../../../tests/unit/training/test_variant_resolver.py#L246)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_strategy_rungs_use_strategy_flag_not_name_override() -> None:
    resolved = resolve_variant("ladder_a0_flat_dist")
    assert resolved["strategy"] == "distribution"
    assert "strategy.name" not in _overrides_by_key(resolved)
    args = train_args(resolved, 42)
    assert args[args.index("--strategy") + 1] == "distribution"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`
