# Training · `artifacts.aggregation`

This page contains 2 public callable records owned by `training.artifacts.aggregation`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `aggregate_seed_results`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.aggregation`

**Purpose:** Aggregate the per-seed results of a multi-seed run into one ``training_log.json`` mapping.

**Exact API:** {py:obj}`training.artifacts.aggregation.aggregate_seed_results` · **Source:** [training/artifacts/aggregation.py:82](../../../../training/artifacts/aggregation.py#L82)

**Inputs and outputs:**

- **Args:**

  ```text
  seed_results: Per-seed result records, one per seed.
  seed: Seed label recorded for the aggregate.
  mvp: Whether the run used the capped MVP configuration.
  algo: Learning algorithm name.
  arch: Encoder architecture name.
  reward: Legacy CLI reward selector.
  timesteps: Training timesteps per seed.
  train_bars: Number of training bars.
  test_bars: Number of test bars.
  strategy: Strategy name used to select or evaluate trades.
  strategy_actions: Whether the strategy supplies actions.
  cfg: Resolved run configuration.
  args: Parsed command-line arguments.
  run_dir: Run directory for the aggregate.
  ```

- **Returns:**

  ```text
  The aggregate training log mapping.
  ```

- **Raises:**

  ```text
  ValueError: When the seeds mix evaluated and unevaluated test splits, or their observation or action schemas differ.
  ```

**Observed usage:**

1. [test fixture: `test_training_aggregation_requires_explicit_boolean_gate_passes`](../../../../tests/unit/training/test_train_rl_decomposition.py#L433)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "train_activity_gate": {"ok": "false", "status": "INACTIVE", "n_trades": 0},
        "abort_reason": "",
        "model_num_timesteps": 10,
    }

    aggregated = aggregate_seed_results(
        seed_results=[result],
        seed=7,
        mvp=False,
        algo="ppo",
        arch="mlp",
        reward="survival",
        timesteps=10,
        train_bars=20,
        test_bars=10,
        strategy="baseline",
        strategy_actions=False,
        cfg=SimpleNamespace(env={}, evaluation={}),
        args=SimpleNamespace(allow_locked_oos_for_selection=False),
        run_dir=Path("."),
    )

    assert aggregated["train_equity_ok"] is False
    assert aggregated["train_activity_ok_by_seed"] == {"7": False}
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `save_seed_artifacts`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.aggregation`

**Purpose:** Write the per-seed artifacts of one seed in multi-seed mode.

**Exact API:** {py:obj}`training.artifacts.aggregation.save_seed_artifacts` · **Source:** [training/artifacts/aggregation.py:30](../../../../training/artifacts/aggregation.py#L30)

**Inputs and outputs:**

- **Args:**

  ```text
  seed_dir: Directory that receives the seed's artifacts.
  seed: Seed of the run.
  cfg: Resolved run configuration.
  train_result: Training-split result mapping.
  test_result: Report-only result, or ``None`` when not evaluated.
  train_m: Training-split metrics.
  test_m: Test metrics, or ``None`` when not evaluated.
  ```

- **Raises:**

  ```text
  ValueError: When the test result and the test metrics are not both present or both absent.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = save_seed_artifacts(seed_dir=..., seed=..., cfg=..., train_result=..., test_result=..., train_m=..., test_m=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`
