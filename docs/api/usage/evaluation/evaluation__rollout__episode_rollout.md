# Evaluation · `rollout.episode_rollout`

This page contains 2 public callable records owned by `evaluation.rollout.episode_rollout`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `run_episode`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.rollout.episode_rollout`

**Purpose:** Run one full episode and return performance metrics.

**Exact API:** {py:obj}`evaluation.rollout.episode_rollout.run_episode` · **Source:** [evaluation/rollout/episode_rollout.py:84](../../../../evaluation/rollout/episode_rollout.py#L84)

**Inputs and outputs:**

- **Args:**

  ```text
  env: A gym-style environment (e.g. ``TradingEnv``) exposing
      ``reset()``, ``step()`` and, ideally, ``trade_log`` /
      ``breach_events`` lists.
  action_fn: Maps the observation to an action accepted by ``env``.
  max_steps: Safety cap on the number of environment steps.
  periods_per_year: Bars per year used to annualise ratios.
  ```

- **Returns:**

  ```text
  Metrics computed over the collected equity curve and trades.
  ```

**Observed usage:**

1. [test fixture: `test_evaluation_counts_two_fills_as_one_completed_position`](../../../../tests/integration/test_position_fill_accounting.py#L87)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            return {}, {}

        def step(self, action):
            return {}, 0.0, True, False, {"equity": 110.0}

    metrics = run_episode(Episode(), lambda _obs: 0)
    assert metrics.n_trades == 1
    assert metrics.win_rate == pytest.approx(1.0)
    assert metrics.expectancy == pytest.approx(10.0)
```

2. [test fixture: `test_ledger_path_agrees_with_metric_path_on_the_same_steps`](../../../../tests/unit/evaluation/test_ledger_engine_rollout.py#L209)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_ledger_path_agrees_with_metric_path_on_the_same_steps(tmp_path: Path) -> None:
    equities = [100.0, 103.0, 101.0, 108.0]
    action_schema = build_trade_setup_action_schema()
    policy = RandomEligibleSetupPolicy(action_schema, seed=5, trade_probability=0.5)
    metric_env = FakeEnv(equities, trade_log=_winning_trade_log(), breach_events=[])
    metrics = run_episode(metric_env, RecordingActionFn(policy))

    ledger_env = FakeEnv(equities, trade_log=_winning_trade_log(), breach_events=[])
    episode = run_episode_to_ledger(
        ledger_env,
        RandomEligibleSetupPolicy(action_schema, seed=5, trade_probability=0.5),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `run_episode`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.rollout.episode_rollout`

**Purpose:** Run one full episode and return performance metrics.

**Exact API:** {py:obj}`evaluation.rollout.episode_rollout.run_episode` · **Source:** [evaluation/rollout/episode_rollout.py:84](../../../../evaluation/rollout/episode_rollout.py#L84)

**Inputs and outputs:**

- **Args:**

  ```text
  env: A gym-style environment (e.g. ``TradingEnv``) exposing
      ``reset()``, ``step()`` and, ideally, ``trade_log`` /
      ``breach_events`` lists.
  action_fn: Maps the observation to an action accepted by ``env``.
  max_steps: Safety cap on the number of environment steps.
  periods_per_year: Bars per year used to annualise ratios.
  ```

- **Returns:**

  ```text
  Metrics computed over the collected equity curve and trades.
  ```

**Observed usage:**

1. [test fixture: `test_evaluation_counts_two_fills_as_one_completed_position`](../../../../tests/integration/test_position_fill_accounting.py#L87)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            return {}, {}

        def step(self, action):
            return {}, 0.0, True, False, {"equity": 110.0}

    metrics = run_episode(Episode(), lambda _obs: 0)
    assert metrics.n_trades == 1
    assert metrics.win_rate == pytest.approx(1.0)
    assert metrics.expectancy == pytest.approx(10.0)
```

2. [test fixture: `test_ledger_path_agrees_with_metric_path_on_the_same_steps`](../../../../tests/unit/evaluation/test_ledger_engine_rollout.py#L209)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_ledger_path_agrees_with_metric_path_on_the_same_steps(tmp_path: Path) -> None:
    equities = [100.0, 103.0, 101.0, 108.0]
    action_schema = build_trade_setup_action_schema()
    policy = RandomEligibleSetupPolicy(action_schema, seed=5, trade_probability=0.5)
    metric_env = FakeEnv(equities, trade_log=_winning_trade_log(), breach_events=[])
    metrics = run_episode(metric_env, RecordingActionFn(policy))

    ledger_env = FakeEnv(equities, trade_log=_winning_trade_log(), breach_events=[])
    episode = run_episode_to_ledger(
        ledger_env,
        RandomEligibleSetupPolicy(action_schema, seed=5, trade_probability=0.5),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
