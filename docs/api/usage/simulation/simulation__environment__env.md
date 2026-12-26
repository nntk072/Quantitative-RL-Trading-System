# Simulation · `environment.env`

This page contains 6 public callable records owned by `simulation.environment.env`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TradingEnv`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.env`

**Purpose:** RL trading environment with structure-aware SL/TP and hybrid action space.

**Exact API:** {py:obj}`simulation.environment.env.TradingEnv` · **Source:** [simulation/environment/env.py:46](../../../../simulation/environment/env.py#L46)

**Observed usage:**

1. [test fixture: `test_prague_midnight_resets_flat_account_without_session_transition`](../../../../tests/integration/backtest/test_account_transition_parity.py#L69)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_prague_midnight_resets_flat_account_without_session_transition() -> None:
    bars, features, cost_model, policy, guardrails = _ftmo_midnight_fixture()
    actions = (1, 0, 19, 0, 0, 0, 0, 0, 0, 0)
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        cost_model=cost_model,
        trading_policy=policy,
        guardrail_kwargs=guardrails,
        risk_frac_range=(0.001, 0.001),
        rr_ratio_range=(1.0, 1.0),
        min_lot=0.01,
        max_lot=1.0,
        contract_size=1.0,
        max_loss_per_trade_usd=100.0,
        block_overnight=False,
    )
    env.reset(seed=7)
    for action in actions:
        env.step(action)

    action_index = 0
# … caller assertions omitted …
```

2. [test fixture: `test_open_position_crossing_prague_midnight_fails_closed_in_both_engines`](../../../../tests/integration/backtest/test_account_transition_parity.py#L133)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_open_position_crossing_prague_midnight_fails_closed_in_both_engines() -> None:
    bars, features, cost_model, policy, guardrails = _ftmo_midnight_fixture()
    actions = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        cost_model=cost_model,
        trading_policy=policy,
        guardrail_kwargs=guardrails,
        risk_frac_range=(0.001, 0.001),
        rr_ratio_range=(1.0, 1.0),
        min_lot=0.01,
        max_lot=1.0,
        contract_size=1.0,
        max_loss_per_trade_usd=100.0,
        block_overnight=False,
    )
    env.reset(seed=7)
    with pytest.raises(
        FTMOMidnightSnapshotUnavailable, match="open position crossed FTMO midnight"
    ):
        for action in actions:
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `TradingEnv`

**Kind:** class · **Status:** stable · **Owner:** `simulation.environment.env`

**Purpose:** RL trading environment with structure-aware SL/TP and hybrid action space.

**Exact API:** {py:obj}`simulation.environment.env.TradingEnv` · **Source:** [simulation/environment/env.py:46](../../../../simulation/environment/env.py#L46)

**Observed usage:**

1. [test fixture: `test_prague_midnight_resets_flat_account_without_session_transition`](../../../../tests/integration/backtest/test_account_transition_parity.py#L69)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_prague_midnight_resets_flat_account_without_session_transition() -> None:
    bars, features, cost_model, policy, guardrails = _ftmo_midnight_fixture()
    actions = (1, 0, 19, 0, 0, 0, 0, 0, 0, 0)
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        cost_model=cost_model,
        trading_policy=policy,
        guardrail_kwargs=guardrails,
        risk_frac_range=(0.001, 0.001),
        rr_ratio_range=(1.0, 1.0),
        min_lot=0.01,
        max_lot=1.0,
        contract_size=1.0,
        max_loss_per_trade_usd=100.0,
        block_overnight=False,
    )
    env.reset(seed=7)
    for action in actions:
        env.step(action)

    action_index = 0
# … caller assertions omitted …
```

2. [test fixture: `test_open_position_crossing_prague_midnight_fails_closed_in_both_engines`](../../../../tests/integration/backtest/test_account_transition_parity.py#L133)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_open_position_crossing_prague_midnight_fails_closed_in_both_engines() -> None:
    bars, features, cost_model, policy, guardrails = _ftmo_midnight_fixture()
    actions = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        cost_model=cost_model,
        trading_policy=policy,
        guardrail_kwargs=guardrails,
        risk_frac_range=(0.001, 0.001),
        rr_ratio_range=(1.0, 1.0),
        min_lot=0.01,
        max_lot=1.0,
        contract_size=1.0,
        max_loss_per_trade_usd=100.0,
        block_overnight=False,
    )
    env.reset(seed=7)
    with pytest.raises(
        FTMOMidnightSnapshotUnavailable, match="open position crossed FTMO midnight"
    ):
        for action in actions:
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `TradingEnv.from_bundle`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.env`

**Purpose:** Create an environment whose persistent market arrays are read-only memory maps.

**Exact API:** {py:obj}`simulation.environment.env.TradingEnv.from_bundle` · **Source:** [simulation/environment/env.py:608](../../../../simulation/environment/env.py#L608)

**Inputs and outputs:**

- **Args:**

  ```text
  bundle_path: Bundle directory produced by the bundle builder.
  **kwargs: Remaining :class:`TradingEnv` constructor arguments.
  ```

- **Returns:**

  ```text
  Environment backed by the bundle.
  ```

**Observed usage:**

1. [test fixture: `test_bundle_env_step_trace_matches_frames`](../../../../tests/unit/simulation/test_environment/test_bundle_env_equivalence.py#L69)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="equivalence-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )
    shared = TradingEnv.from_bundle(bundle_path, **common)
    with pytest.raises(ValueError, match="reachable-r validity-mask mode"):
        TradingEnv.from_bundle(
            bundle_path,
            **{
                **common,
# … caller assertions omitted …
```

2. [test fixture: `test_bundle_env_without_session_id_matches_frames`](../../../../tests/unit/simulation/test_environment/test_bundle_env_equivalence.py#L148)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raw_columns=BaselineStrategy().raw_columns,
        feature_config_hash="missing-session-id-v1",
        tickbook=None,
        pre_ny_by_date=None,
    )
    shared = TradingEnv.from_bundle(path, obs_window=10)
    left, _ = frames.reset(seed=19)
    right, _ = shared.reset(seed=19)
    for _ in range(20):
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `TradingEnv.reset`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.env`

**Purpose:** Reset the episode. On the native path the kernel resets and returns its observation.

**Exact API:** {py:obj}`simulation.environment.env.TradingEnv.reset` · **Source:** [simulation/environment/env.py:588](../../../../simulation/environment/env.py#L588)

**Inputs and outputs:**

- **Args:**

  ```text
  seed: Random seed used to make sampling reproducible.
  options: Key-value data; not used on the native path.
  ```

- **Returns:**

  ```text
  The observation arrays and an info dict.
  ```

**Observed usage:**

1. [test fixture: `test_prague_midnight_resets_flat_account_without_session_transition`](../../../../tests/integration/backtest/test_account_transition_parity.py#L84)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        max_lot=1.0,
        contract_size=1.0,
        max_loss_per_trade_usd=100.0,
        block_overnight=False,
    )
    env.reset(seed=7)
    for action in actions:
        env.step(action)

    action_index = 0

# … caller assertions omitted …
```

2. [test fixture: `test_open_position_crossing_prague_midnight_fails_closed_in_both_engines`](../../../../tests/integration/backtest/test_account_transition_parity.py#L148)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        max_lot=1.0,
        contract_size=1.0,
        max_loss_per_trade_usd=100.0,
        block_overnight=False,
    )
    env.reset(seed=7)
    with pytest.raises(
        FTMOMidnightSnapshotUnavailable, match="open position crossed FTMO midnight"
    ):
        for action in actions:
            env.step(action)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `TradingEnv.step`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.env`

**Purpose:** Gymnasium adapter for :meth:`transition`.

**Exact API:** {py:obj}`simulation.environment.env.TradingEnv.step` · **Source:** [simulation/environment/env.py:644](../../../../simulation/environment/env.py#L644)

**Inputs and outputs:**

- **Args:**

  ```text
  action: Action in the active action space.
  ```

- **Returns:**

  ```text
  ``(observation, reward, terminated, truncated, info)``.
  ```

**Observed usage:**

1. [test fixture: `test_prague_midnight_resets_flat_account_without_session_transition`](../../../../tests/integration/backtest/test_account_transition_parity.py#L86)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        max_loss_per_trade_usd=100.0,
        block_overnight=False,
    )
    env.reset(seed=7)
    for action in actions:
        env.step(action)

    action_index = 0

    def backtest_policy(_observation: np.ndarray[Any, Any]) -> int:
        nonlocal action_index
# … caller assertions omitted …
```

2. [test fixture: `test_open_position_crossing_prague_midnight_fails_closed_in_both_engines`](../../../../tests/integration/backtest/test_account_transition_parity.py#L153)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    env.reset(seed=7)
    with pytest.raises(
        FTMOMidnightSnapshotUnavailable, match="open position crossed FTMO midnight"
    ):
        for action in actions:
            env.step(action)

    action_index = 0

    def backtest_policy(_observation: np.ndarray[Any, Any]) -> int:
        nonlocal action_index
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `TradingEnv.transition`

**Kind:** method · **Status:** stable · **Owner:** `simulation.environment.env`

**Purpose:** Advance the simulator one decision step through its framework-neutral API.

**Exact API:** {py:obj}`simulation.environment.env.TradingEnv.transition` · **Source:** [simulation/environment/env.py:663](../../../../simulation/environment/env.py#L663)

**Inputs and outputs:**

- **Args:**

  ```text
  action: Action in the active action space.
  ```

- **Returns:**

  ```text
  The step's observation, reward, termination flags and info.
  ```

- **Raises:**

  ```text
  DebugStepError: In debug-trace mode, on a non-finite reward or any step exception.
  ```

**Observed usage:**

1. [test fixture: `test_native_transition_matches_gymnasium_step`](../../../../tests/unit/simulation/test_environment/test_simulation_transition_contract.py#L40)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_transition_matches_gymnasium_step() -> None:
    bars = _make_deterministic_bars(n=96)
    features = _make_features(bars)
    native_env = TradingEnv(bars, features, obs_window=10)
    gym_env = TradingEnv(bars, features, obs_window=10)
    _assert_same(native_env.reset(seed=41), gym_env.reset(seed=41))

    native = native_env.transition(0)
    gym_result = gym_env.step(0)

    assert isinstance(native, SimulationTransition)
    _assert_same(native.as_gymnasium(), gym_result)
```

2. [production caller: `step`](../../../../simulation/environment/env.py#L661)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def step(
    self,
    action: int | float | np.ndarray[Any, Any],
) -> tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, Any]]:
    native = getattr(self, "_native_episode", None)
    if native is not None:
        step_result: tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, Any]]
        step_result = native.step(action)
        return step_result
    return self.transition(action).as_gymnasium()
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`
