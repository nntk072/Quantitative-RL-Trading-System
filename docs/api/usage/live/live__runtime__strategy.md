# Live runtime · `runtime.strategy`

This page contains 5 public callable records owned by `live.runtime.strategy`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RLStrategyAdapter`

**Kind:** class · **Status:** stable · **Owner:** `live.runtime.strategy`

**Purpose:** Wraps a trained SB3 model as a live-trading strategy.

**Exact API:** {py:obj}`live.runtime.strategy.RLStrategyAdapter` · **Source:** [live/runtime/strategy.py:78](../../../../live/runtime/strategy.py#L78)

**Observed usage:**

1. [test fixture: `test_train_live_observation_parity`](../../../../tests/unit/features/test_stage_a_observation.py#L153)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        observation_schema_version=OBSERVATION_SCHEMA_V2,
    )
    env.account.update_equity(-250.0)
    env_obs = env._get_observation()

    adapter = RLStrategyAdapter(
        model=_StubModel(),
        config_path="config/base/default.yaml",
        allow_runtime_normalization_fallback=True,
    )
    adapter._features = features
    adapter._bars = bars
    adapter.obs_window = 10
    adapter._initial_balance = 100_000.0
    step = int(env.step_idx)
# … caller assertions omitted …
```

2. [test fixture: `test_rl_bridge_observation_contract`](../../../../tests/unit/live/test_rl_bridge.py#L205)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    from live.runtime.strategy import RLStrategyAdapter

    adapter = RLStrategyAdapter(
        model=_StubModel(),
        config_path="config/base/default.yaml",
        allow_runtime_normalization_fallback=True,
    )
    adapter.update_bars(trending_bars)
    state = {
        "equity": 100_000.0,
        "planned_risk_usd": 0.0,
        "trailing_drawdown": 0.0,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `RLStrategyAdapter.as_strategy`

**Kind:** method · **Status:** stable · **Owner:** `live.runtime.strategy`

**Purpose:** Return a duck-typed MT5 strategy that wraps this adapter.

**Exact API:** {py:obj}`live.runtime.strategy.RLStrategyAdapter.as_strategy` · **Source:** [live/runtime/strategy.py:383](../../../../live/runtime/strategy.py#L383)

**Inputs and outputs:**

- **Args:**

  ```text
  data_source: Primary-symbol data source returning M1 bars.
  secondary_data_source: Optional source used for secondary-symbol
      features. Supply it when the policy's configured observations
      include those features.
  ```

- **Returns:**

  ```text
  Duck-typed MT5 strategy object that wraps this adapter.
  ```

**Observed usage:**

1. [test fixture: `test_live_strategy_fails_closed_and_maps_sell_hold_with_secondary_data`](../../../../tests/unit/live/test_rl_bridge.py#L501)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        def get_data(self) -> pd.DataFrame:
            self.calls += 1
            return secondary_bars

    secondary_data = SecondaryData(secondary_bars)
    strategy = adapter.as_strategy(_StubData(trending_bars), secondary_data)

    monkeypatch.setattr(adapter, "predict_signal", lambda: -1)
    assert strategy.signal() == ("US100.cash", LiveSignal.SELL)
    assert recorded_updates[-1][0] is trending_bars
    assert recorded_updates[-1][1] is secondary_bars
# … caller assertions omitted …
```

2. [test fixture: `test_rl_bridge_maps_actions_to_signals`](../../../../tests/unit/live/test_rl_bridge.py#L576)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter = RLStrategyAdapter(
        model=model,
        config_path=config_path,
        allow_runtime_normalization_fallback=True,
    )
    strategy = adapter.as_strategy(_StubData(trending_bars))
    symbol, sig = strategy.signal()
    assert symbol == "US100.cash"
    assert sig.value == "buy"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `RLStrategyAdapter.build_observation`

**Kind:** method · **Status:** stable · **Owner:** `live.runtime.strategy`

**Purpose:** Construct the dict observation with the same contract as the env.

**Exact API:** {py:obj}`live.runtime.strategy.RLStrategyAdapter.build_observation` · **Source:** [live/runtime/strategy.py:238](../../../../live/runtime/strategy.py#L238)

**Inputs and outputs:**

- **Args:**

  ```text
  account_state: Key-value data used for the account state.
  ```

- **Returns:**

  ```text
  Observation dictionary matching the environment's observation contract.
  ```

- **Raises:**

  ```text
  RuntimeError: If ``update_bars()`` has not been called first.
  ValueError: If the normalized account schema needs complete account state that is
      missing.
  ```

**Observed usage:**

1. [test fixture: `test_train_live_observation_parity`](../../../../tests/unit/features/test_stage_a_observation.py#L163)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter._features = features
    adapter._bars = bars
    adapter.obs_window = 10
    adapter._initial_balance = 100_000.0
    step = int(env.step_idx)
    live_obs = adapter.build_observation(
        {
            "equity": float(env.account.equity),
            "open_pnl": 0.0,
            "position_direction": 0.0,
            "dist_to_sl": 0.0,
            "trailing_dd": float(env.account.trailing_drawdown_pct()),
            "planned_risk_usd": 0.0,
            "trailing_drawdown_limit": float(env.guardrails.trailing_dd_limit),
            "daily_loss": float(env.account.canonical_daily_loss()),
            "daily_loss_limit": float(env.guardrails.daily_limit_for(env.account)),
            "loss_from_initial": float(env.account.loss_from_initial()),
            "max_loss_limit": float(env.guardrails.max_loss_limit_for(env.account)),
            "risk_per_trade_limit": float(env.guardrails.risk_per_trade_limit_for(env.account)),
            "entry_price": 0.0,
            "initial_sl_price": 0.0,
            "active_sl_price": 0.0,
            "remaining_size": 0.0,
            "initial_size": 0.0,
            "position_age_bars": 0.0,
            "tp_hit_mask": 0,
            "tp1_price": 0.0,
            "tp2_price": 0.0,
            "tp3_price": 0.0,
            "sl_mode": "fixed",
            "tp_mode": "fixed",
            "exit_mode": "structural",
            "close": float(bars["close"].iloc[step]),
        }
    )

    assert set(env_obs) >= {"seq", "seq_mask", "account"}
    assert set(live_obs) == {"seq", "seq_mask", "account"}
    assert env_obs["seq"].shape == live_obs["seq"].shape
    assert env_obs["seq_mask"].shape == live_obs["seq_mask"].shape
# … caller assertions omitted …
```

2. [test fixture: `test_rl_bridge_observation_contract`](../../../../tests/unit/live/test_rl_bridge.py#L235)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "tp3_price": 0.0,
        "sl_mode": "fixed",
        "tp_mode": "fixed",
        "exit_mode": "structural",
    }
    obs = adapter.build_observation(state)
    assert set(obs) == {"seq", "seq_mask", "account"}
    assert obs["seq"].dtype == np.float32
    assert obs["account"].shape == (28,)
    assert obs["seq_mask"].shape == (obs["seq"].shape[0],)
    action = adapter.predict_signal(state)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `RLStrategyAdapter.predict_signal`

**Kind:** method · **Status:** stable · **Owner:** `live.runtime.strategy`

**Purpose:** Run the provider and return its discrete id or scalar direction.

**Exact API:** {py:obj}`live.runtime.strategy.RLStrategyAdapter.predict_signal` · **Source:** [live/runtime/strategy.py:352](../../../../live/runtime/strategy.py#L352)

**Inputs and outputs:**

- **Args:**

  ```text
  account_state: Key-value data used for the account state.
  ```

- **Returns:**

  ```text
  Discrete action id, or scalar direction, from the provider.
  ```

- **Raises:**

  ```text
  ValueError: If the provider's decision is not discrete, scalar, or a direction.
  ```

**Observed usage:**

1. [test fixture: `test_rl_bridge_observation_contract`](../../../../tests/unit/live/test_rl_bridge.py#L240)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    obs = adapter.build_observation(state)
    assert set(obs) == {"seq", "seq_mask", "account"}
    assert obs["seq"].dtype == np.float32
    assert obs["account"].shape == (28,)
    assert obs["seq_mask"].shape == (obs["seq"].shape[0],)
    action = adapter.predict_signal(state)
    assert action == 1
```

2. [test fixture: `test_live_adapter_maps_scalar_and_directional_provider_decisions`](../../../../tests/unit/live/test_rl_bridge.py#L458)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        provider=Provider(ContinuousAction(-0.25)),
        config_path="config/base/default.yaml",
        allow_runtime_normalization_fallback=True,
    )
    monkeypatch.setattr(adapter, "build_observation", lambda _account_state=None: {})
    assert adapter.predict_signal() == -0.25
    assert adapter.last_decision is not None
    assert isinstance(adapter.last_decision.action, ContinuousAction)

    adapter.provider = Provider(StructuredAction({"direction": 1.0}))
    assert adapter.predict_signal() == 1.0
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `RLStrategyAdapter.update_bars`

**Kind:** method · **Status:** stable · **Owner:** `live.runtime.strategy`

**Purpose:** Feed the latest M1 bars; rebuilds features (call once per new bar).

**Exact API:** {py:obj}`live.runtime.strategy.RLStrategyAdapter.update_bars` · **Source:** [live/runtime/strategy.py:205](../../../../live/runtime/strategy.py#L205)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars to process.
  secondary_bars: Secondary-symbol bars for SMT comparison, or ``None``.
  ```

**Observed usage:**

1. [test fixture: `test_rl_bridge_observation_contract`](../../../../tests/unit/live/test_rl_bridge.py#L210)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter = RLStrategyAdapter(
        model=_StubModel(),
        config_path="config/base/default.yaml",
        allow_runtime_normalization_fallback=True,
    )
    adapter.update_bars(trending_bars)
    state = {
        "equity": 100_000.0,
        "planned_risk_usd": 0.0,
        "trailing_drawdown": 0.0,
        "trailing_drawdown_limit": 10_000.0,
# … caller assertions omitted …
```

2. [test fixture: `test_primary_only_runtime_does_not_forward_secondary_market_data`](../../../../tests/unit/live/test_rl_bridge.py#L319)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    def fake_build_features(bars: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        received.append(kwargs)
        return pd.DataFrame({"feature": np.zeros(len(bars))}, index=bars.index)

    monkeypatch.setattr(features, "build_features", fake_build_features)
    adapter.update_bars(trending_bars, secondary_bars=secondary_bars)

    assert received[0]["secondary"] is None
    assert received[0]["force"] is True
    assert adapter._secondary_bars is secondary_bars
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`
