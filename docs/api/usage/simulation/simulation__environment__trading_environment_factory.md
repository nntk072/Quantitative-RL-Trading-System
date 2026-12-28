# Simulation · `environment.trading_environment_factory`

This page contains 17 public callable records owned by `simulation.environment.trading_environment_factory`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_eval_common`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return the environment keyword arguments shared by the in-loop dashboard slice and the final eval.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.build_eval_common` · **Source:** [simulation/environment/trading_environment_factory.py:275](../../../../simulation/environment/trading_environment_factory.py#L275)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  args: Parsed command-line arguments; ``algo``, ``reward``, ``use_vae`` and ``seed`` are read when given.
  env_vae: VAE passed to the environment when ``args.use_vae`` is set.
  pre_ny_by_date: Pre-NY inputs keyed by date.
  arch: Model architecture name, used to decide on multi-window observations.
  tick_fill_slippage_points: Market-fill slippage override; defaults to
      ``costs.slippage_points``. Explicit zero preserves a zero-slippage replay.
  ```

- **Returns:**

  ```text
  ``(eval_common, strategy, strategy_reward, strategy_weight, strategy_actions)``.
  ```

**Observed usage:**

1. [test fixture: `test_environment_factories_reject_futures_before_using_legacy_cost_defaults`](../../../../tests/unit/simulation/test_environment/test_futures_execution_admission.py#L42)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_environment_factories_reject_futures_before_using_legacy_cost_defaults() -> None:
    config = _futures_config()

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        build_eval_common(config)

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        make_env(pd.DataFrame(), pd.DataFrame(), config, algo="ppo", reward="dsr")
```

2. [production caller: `evaluate_tier0_setup_baselines`](../../../../evaluation/rollout/matched_setup_baselines.py#L447)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raise ValueError(f"unknown baseline_names: {unknown_policy_names}")
    if not policy_names:
        raise ValueError("baseline_names must select at least one policy")
    for baseline_name in policy_names:
        # Resolve anew to give every baseline fresh stateful strategy adapters.
        eval_common, _, _, _, _ = build_eval_common(
            effective_cfg,
            args=None,
            tick_fill_slippage_points=resolved_tick_slippage,
        )
        eval_common = dict(eval_common)
        eval_common["execution_seed"] = execution_seed

        # Route values by each API's declared signature at this seam.
        env_parameters = inspect.signature(TradingEnv).parameters
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `configured_min_sl_points`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return the run's absolute minimum structural stop distance in price points.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.configured_min_sl_points` · **Source:** [simulation/environment/trading_environment_factory.py:672](../../../../simulation/environment/trading_environment_factory.py#L672)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved project configuration.
  futures_execution_profile: Validated futures account and fill profile, when configured.
  ```

- **Returns:**

  ```text
  ``risk.min_sl_points``, raised to the cost multiple when that is configured.
  ```

**Observed usage:**

1. [production caller: `trade_rule_outcomes`](../../../../evaluation/trade_ideas/outcomes.py#L191)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    strategy = strategy_from_cfg(cfg)[0]
    if strategy.min_reward_risk != 1.0:
        raise ValueError(
            f"the trade-idea report assumes a minimum reward:risk of 1R, config has {strategy.min_reward_risk}"
        )
    min_stop = configured_min_sl_points(cfg)
    buffer = float(cfg.env.get("sl_buffer_pts", 0.0))
    be_trigger_r = float(cfg.env.eod_risk.get("breakeven_trigger_r", 0.0))
    be_buffer = float(cfg.env.eod_risk.get("breakeven_buffer_pts", 0.0))
    htf = tuple(str(t) for t in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"]))
    point = (
# … caller assertions omitted …
```

2. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L365)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "strategy_reward": strategy_reward,
        "strategy_weight": strategy_weight,
        "sl_buffer_pts": sl_buffer_pts,
        "pre_ny_by_date": pre_ny_by_date,
        "min_sl_atr_mult": float(cfg.risk.get("min_sl_atr_mult", 0.5)),
        "min_sl_points": configured_min_sl_points(cfg),
        "max_entries_per_session": int(cfg.env.get("max_entries_per_session", 0)),
        "open_manipulation_bars": int(cfg.env.get("open_manipulation_bars", 10)),
        "entry_cooldown_bars": int(cfg.env.get("entry_cooldown_bars", 0)),
        "entry_budget_observation": bool(cfg.env.get("entry_budget_observation", False)),
        "reward_mode": str(cfg.env.get("reward_mode", "dsr")),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `cost_model`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Build the broker ``CostModel`` from ``costs.*``.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.cost_model` · **Source:** [simulation/environment/trading_environment_factory.py:633](../../../../simulation/environment/trading_environment_factory.py#L633)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  futures_execution_profile: Validated futures account and fill profile, when configured.
  ```

- **Returns:**

  ```text
  The cost model.
  ```

**Observed usage:**

1. [test fixture: `test_configured_backtest_runner_resolves_static_daily_loss_semantics`](../../../../tests/unit/training/test_backtest_runner_policy.py#L32)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_configured_backtest_runner_resolves_static_daily_loss_semantics() -> None:
    cfg = load_config()

    policy = _configured_backtest_policy(cfg)
    assert policy.daily_pnl_basis == "session_net_equity"
    assert policy.daily_loss_includes_open_pnl
    assert policy.daily_loss_limit_pct == 0.05
    assert cost_model(cfg).slippage_points == float(cfg.costs.slippage_points) == 5.0
    assert not policy.repeated_payout
```

2. [production caller: `evaluate_tier0_setup_baselines`](../../../../evaluation/rollout/matched_setup_baselines.py#L384)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raise TypeError("matched setup baselines require a DatetimeIndex")
    if len(bars) != len(features) or not bars.index.equals(features.index):
        raise ValueError("bars and features must have identical rows and ordered timestamps")
    try:
        resolved_tick_slippage = (
            float(cost_model(effective_cfg).slippage_points)
            if tick_fill_slippage_points is None
            else float(tick_fill_slippage_points)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("tick_fill_slippage_points must be finite and non-negative") from exc
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `eval_guardrail_kwargs`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Resolve percentage-based daily and maximum-loss rules for evaluation.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.eval_guardrail_kwargs` · **Source:** [simulation/environment/trading_environment_factory.py:139](../../../../simulation/environment/trading_environment_factory.py#L139)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  Guardrail keyword arguments with both trailing-drawdown limits set to ``0.0``.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L320)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    eval_common = {
        "obs_window": cfg.env.obs_window,
        "initial_balance": cfg.account.initial_balance,
        "cost_model": resolved_cost_model,
        "asset_class": asset_class,
        "guardrail_kwargs": eval_guardrail_kwargs(cfg),
        "risk_frac_range": risk_frac_range,
        "rr_ratio_range": rr_ratio_range,
        "sl_mode": str(cfg.risk.get("sl_mode", "fixed")),
        "tp_mode": str(cfg.risk.get("tp_mode", "fixed")),
        "tp_reference": str(cfg.risk.get("tp_reference", "structural")),
# … caller assertions omitted …
```

2. [production caller: `_run`](../../../../training/runner/backtest.py#L199)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            policy=_random_policy,
            asset_class=str(cfg.data.get("asset_class", "non_futures")),
            obs_window=cfg.env.obs_window,
            cost_model=cost_model(cfg),
            initial_balance=cfg.account.initial_balance,
            guardrail_kwargs=eval_guardrail_kwargs(cfg),
            news_guard=news_guard_config(cfg.execution.get("news_spike_guard")),
            max_loss_per_trade_usd=max_loss_per_trade,
            take_profit_per_trade_usd=take_profit_per_trade,
            eod_risk=dict(cfg.env.get("eod_risk", {})),
            sl_mode=str(cfg.risk.get("sl_mode", "fixed")),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `fill_delay_ms`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return the milliseconds between the crossing tick and the SL/TP fill.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.fill_delay_ms` · **Source:** [simulation/environment/trading_environment_factory.py:464](../../../../simulation/environment/trading_environment_factory.py#L464)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  ``execution.fill_delay_ms``; ``0`` when the section is absent or unreadable.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L420)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "feature_validity_channels": bool(cfg.env.get("feature_validity_channels", False)),
        "entry_intensity_threshold": float(cfg.env.get("entry_intensity_threshold", 0.0)),
        "peak_trailing_dd_limit": float(cfg.env.get("peak_trailing_dd_limit", 0.0)),
        "agent_direction_control": bool(cfg.env.get("agent_direction_control", False)),
        "direction_override_threshold": float(cfg.env.get("direction_override_threshold", 0.0)),
        "fill_delay_ms": fill_delay_ms(cfg),
        "randomized_fill_latency_ms": randomized_fill_latency_ms(cfg),
        "tick_fill_slippage_points": float(resolved_market_slippage),
        "tick_execution_required": tick_execution_required(cfg),
        "max_tick_quote_wait_ms": max_tick_quote_wait_ms(cfg),
        "news_guard": news_guard_config(cfg.execution.get("news_spike_guard")),
# … caller assertions omitted …
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L893)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ema_runner_fraction=float(cfg.env.get("ema_runner_fraction", 0.0)),
        tp_breakeven_alpha=float(cfg.env.get("tp_breakeven_alpha", 0.5)),
        risk_floor=float(cfg.env.get("risk_floor", 0.0005)),
        tickbook=configured_tickbook,
        tick_execution_required=tick_execution_required(cfg),
        fill_delay_ms=fill_delay_ms(cfg),
        randomized_fill_latency_ms=randomized_fill_latency_ms(cfg),
        max_tick_quote_wait_ms=max_tick_quote_wait_ms(cfg),
        news_guard=news_guard_config(cfg.execution.get("news_spike_guard")),
        server_side_protective_orders=bool(
            cfg.execution.get("server_side_protective_orders", False)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `guardrail_kwargs`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Resolve policy-specific hard and soft guardrail settings.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.guardrail_kwargs` · **Source:** [simulation/environment/trading_environment_factory.py:93](../../../../simulation/environment/trading_environment_factory.py#L93)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  Keyword arguments for the guardrail constructor.
  ```

- **Raises:**

  ```text
  ValueError: If repeated payouts are active and the maximum-loss percentage is missing.
  ```

**Observed usage:**

1. [production caller: `eval_guardrail_kwargs`](../../../../simulation/environment/trading_environment_factory.py#L150)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def eval_guardrail_kwargs(cfg: Any) -> dict[str, float]:
    kwargs = guardrail_kwargs(cfg)
    kwargs["trailing_dd_limit"] = 0.0
    kwargs["soft_trailing_dd_limit"] = 0.0
    return kwargs
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L769)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        bars=bars,
        features=features,
        obs_window=cfg.env.obs_window,
        initial_balance=cfg.account.initial_balance,
        cost_model=cost_model(cfg, futures_execution_profile=futures_execution_profile),
        guardrail_kwargs=guardrail_kwargs(cfg),
        risk_frac_range=risk_frac_range,
        rr_ratio_range=rr_ratio_range,
        swing_buffer_pts=cfg.risk.swing_buffer_pts,
        sl_mode=str(cfg.risk.get("sl_mode", "fixed")),
        tp_mode=str(cfg.risk.get("tp_mode", "fixed")),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `make_env`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Construct a configured trading environment and its feature/observation adapters.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.make_env` · **Source:** [simulation/environment/trading_environment_factory.py:695](../../../../simulation/environment/trading_environment_factory.py#L695)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars used by the simulation.
  features: Causal feature frame aligned with bars.
  cfg: Resolved run configuration.
  algo: Learning algorithm name used to select policy settings.
  reward: Reward implementation to construct.
  episodic: Whether episode boundaries reset account state.
  use_vae: Enable the configured VAE observation path.
  vae: Optional fitted VAE used by that path.
  pre_ny_by_date: Optional per-session pre-market context.
  obs_features_mmap: Optional memory-mapped observation feature file.
  tickbook: Optional tick-level execution data.
  arch: Optional encoder architecture identifier.
  futures_admission_provider: Optional per-entry source of exact order, account policy and
      verified futures identities. Required for futures admission.
  futures_execution_profile: Exact instrument, mapping, account and simulator fill profile.
      Required to construct a futures environment.
  ```

- **Returns:**

  ```text
  Configured Gymnasium trading environment.
  ```

**Observed usage:**

1. [test fixture: `test_environment_factories_reject_futures_before_using_legacy_cost_defaults`](../../../../tests/unit/simulation/test_environment/test_futures_execution_admission.py#L45)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_environment_factories_reject_futures_before_using_legacy_cost_defaults() -> None:
    config = _futures_config()

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        build_eval_common(config)

    with pytest.raises(ValueError, match=_PROFILE_REQUIRED):
        make_env(pd.DataFrame(), pd.DataFrame(), config, algo="ppo", reward="dsr")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `max_episode_steps`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Parse ``env.max_episode_steps``.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.max_episode_steps` · **Source:** [simulation/environment/trading_environment_factory.py:156](../../../../simulation/environment/trading_environment_factory.py#L156)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  The step cap, or ``None`` (full-split episode) for a missing value, YAML ``null`` or an
  empty, ``null`` or ``none`` string.
  ```

**Observed usage:**

1. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L782)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        max_loss_per_trade_usd=max_loss_per_trade(cfg),
        lot_step=float(cfg.risk.get("lot_step", 0.01)),
        reset_start_mode=reset_start_mode(cfg, episodic=episodic),
        dsr_eta=cfg.env.reward_dsr_eta,
        # The step cap bounds training episodes only; evaluation covers the whole split.
        max_episode_steps=max_episode_steps(cfg) if episodic else None,
        episodic=episodic,
        continuous_actions=continuous_actions,
        use_sweep_reward=use_sweep_reward,
        strategy=strategy,
        strategy_actions=bool(cfg.env.get("strategy_actions", False)),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `max_loss_per_trade`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return the static per-trade sizing ceiling in account currency.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.max_loss_per_trade` · **Source:** [simulation/environment/trading_environment_factory.py:72](../../../../simulation/environment/trading_environment_factory.py#L72)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  futures_execution_profile: Validated futures account and fill profile, when configured.
  ```

- **Returns:**

  ```text
  ``operating_balance * max_agent_risk_frac`` for repeated payouts; otherwise the smaller of
  ``ftmo.risk_per_trade_limit`` and ``ftmo.risk_sizing_limit_usd``.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L331)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "swing_buffer_pts": cfg.risk.swing_buffer_pts,
        "contract_size": cfg.account.contract_size,
        "min_lot": float(cfg.risk.min_lot),
        "max_lot": float(cfg.risk.max_lot),
        "lot_step": float(cfg.risk.get("lot_step", 0.01)),
        "max_loss_per_trade_usd": max_loss_per_trade(cfg),
        "dsr_eta": cfg.env.reward_dsr_eta,
        "continuous_actions": (args.algo == "sac") if args is not None else False,
        "use_sweep_reward": (args.reward == "sweep") if args is not None else False,
        "block_overnight": bool(cfg.env.get("block_overnight", True)),
        "eod_risk": dict(cfg.env.get("eod_risk", {})),
# … caller assertions omitted …
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L777)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        swing_buffer_pts=cfg.risk.swing_buffer_pts,
        sl_mode=str(cfg.risk.get("sl_mode", "fixed")),
        tp_mode=str(cfg.risk.get("tp_mode", "fixed")),
        tp_reference=str(cfg.risk.get("tp_reference", "structural")),
        contract_size=cfg.account.contract_size,
        max_loss_per_trade_usd=max_loss_per_trade(cfg),
        lot_step=float(cfg.risk.get("lot_step", 0.01)),
        reset_start_mode=reset_start_mode(cfg, episodic=episodic),
        dsr_eta=cfg.env.reward_dsr_eta,
        # The step cap bounds training episodes only; evaluation covers the whole split.
        max_episode_steps=max_episode_steps(cfg) if episodic else None,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `max_tick_quote_wait_ms`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return the maximum permitted delay from sampled arrival to the next tick quote.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.max_tick_quote_wait_ms` · **Source:** [simulation/environment/trading_environment_factory.py:567](../../../../simulation/environment/trading_environment_factory.py#L567)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  ``execution.max_tick_quote_wait_ms`` in milliseconds; ``60000`` when absent or unreadable.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L424)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "direction_override_threshold": float(cfg.env.get("direction_override_threshold", 0.0)),
        "fill_delay_ms": fill_delay_ms(cfg),
        "randomized_fill_latency_ms": randomized_fill_latency_ms(cfg),
        "tick_fill_slippage_points": float(resolved_market_slippage),
        "tick_execution_required": tick_execution_required(cfg),
        "max_tick_quote_wait_ms": max_tick_quote_wait_ms(cfg),
        "news_guard": news_guard_config(cfg.execution.get("news_spike_guard")),
        "server_side_protective_orders": bool(
            cfg.execution.get("server_side_protective_orders", False)
        ),
        "execution_seed": (
# … caller assertions omitted …
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L895)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        risk_floor=float(cfg.env.get("risk_floor", 0.0005)),
        tickbook=configured_tickbook,
        tick_execution_required=tick_execution_required(cfg),
        fill_delay_ms=fill_delay_ms(cfg),
        randomized_fill_latency_ms=randomized_fill_latency_ms(cfg),
        max_tick_quote_wait_ms=max_tick_quote_wait_ms(cfg),
        news_guard=news_guard_config(cfg.execution.get("news_spike_guard")),
        server_side_protective_orders=bool(
            cfg.execution.get("server_side_protective_orders", False)
        ),
        tick_fill_slippage_points=cost_model(cfg).slippage_points,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `mtf_settings`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Decide whether multi-window observations apply and resolve the window lengths.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.mtf_settings` · **Source:** [simulation/environment/trading_environment_factory.py:585](../../../../simulation/environment/trading_environment_factory.py#L585)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  arch: Architecture name; read from ``agent.arch`` (default ``tcn``) when ``None``.
  ```

- **Returns:**

  ```text
  ``(use_mtf, windows)``: whether the architecture consumes multi-window input, and the
  default higher-timeframe windows overridden by ``encoder.windows``.
  ```

**Observed usage:**

1. [test fixture: `test_gate_ii_overlays_isolate_opportunities_from_completed_history`](../../../../tests/unit/simulation/test_environment/test_trade_setup_factory_config.py#L92)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    assert b.agent.arch == c.agent.arch == "mtf_reasoning"
    assert b.env.completed_htf_history_enabled is False
    assert c.env.completed_htf_history_enabled is True
    assert b.ppo.policy_distribution == c.ppo.policy_distribution == "trade_setup_hybrid_v1"
    assert mtf_settings(b, None)[0] is True
    assert mtf_settings(c, None)[0] is True
    b_env_kwargs, *_ = build_eval_common(b, arch=b.agent.arch)
    c_env_kwargs, *_ = build_eval_common(c, arch=c.agent.arch)
    assert b_env_kwargs["completed_htf_history_enabled"] is False
    assert c_env_kwargs["completed_htf_history_enabled"] is True
# … caller assertions omitted …
```

2. [test fixture: `test_e_f_g_architectures_enable_mtf_observations`](../../../../tests/unit/simulation/test_environment/test_trade_setup_factory_config.py#L161)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_e_f_g_architectures_enable_mtf_observations(arch: str) -> None:
    config = OmegaConf.create({"agent": {"arch": arch}})

    use_mtf, windows = mtf_settings(config, arch)

    assert use_mtf is True
    assert set(windows) == {"m3", "m5", "m10", "m15", "m30", "h1", "h4", "d1"}
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `randomized_fill_latency_ms`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return the maximum exclusive randomized tick latency; zero means immediate tick.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.randomized_fill_latency_ms` · **Source:** [simulation/environment/trading_environment_factory.py:509](../../../../simulation/environment/trading_environment_factory.py#L509)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  ``execution.randomized_fill_latency_ms``; ``0.0`` when absent or unreadable.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L421)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "entry_intensity_threshold": float(cfg.env.get("entry_intensity_threshold", 0.0)),
        "peak_trailing_dd_limit": float(cfg.env.get("peak_trailing_dd_limit", 0.0)),
        "agent_direction_control": bool(cfg.env.get("agent_direction_control", False)),
        "direction_override_threshold": float(cfg.env.get("direction_override_threshold", 0.0)),
        "fill_delay_ms": fill_delay_ms(cfg),
        "randomized_fill_latency_ms": randomized_fill_latency_ms(cfg),
        "tick_fill_slippage_points": float(resolved_market_slippage),
        "tick_execution_required": tick_execution_required(cfg),
        "max_tick_quote_wait_ms": max_tick_quote_wait_ms(cfg),
        "news_guard": news_guard_config(cfg.execution.get("news_spike_guard")),
        "server_side_protective_orders": bool(
# … caller assertions omitted …
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L758)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    configured_tickbook = (
        tickbook
        if (
            tick_execution_required(cfg)
            or randomized_fill_latency_ms(cfg) > 0.0
            or bool(cfg.env.get("agent_entry_execution", False))
        )
        else None
    )
    return TradingEnv(
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `regime_observation_enabled`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Resolve the opt-in D1 branch and require its train-only source scaling.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.regime_observation_enabled` · **Source:** [simulation/environment/trading_environment_factory.py:540](../../../../simulation/environment/trading_environment_factory.py#L540)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  ``env.regime_observation``.
  ```

- **Raises:**

  ```text
  ValueError: If the branch is enabled but ``features.normalize_d1_technical_on_source`` is off.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L444)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "tp_mode_defer_threshold": float(cfg.env.get("tp_mode_defer_threshold", 0.1)),
        "tp_breakeven_alpha": float(cfg.env.get("tp_breakeven_alpha", 0.5)),
        "risk_floor": float(cfg.env.get("risk_floor", 0.0005)),
        "mtf": use_mtf,
        "mtf_windows": mtf_windows,
        "regime_observation": regime_observation_enabled(cfg),
        "target_timeframes": tuple(
            str(tf) for tf in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"])
        ),
        "scheduled_session_closes": scheduled_session_closes(cfg),
        "session_start": str(cfg.session.get("start", "08:30")),
# … caller assertions omitted …
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L907)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        vae=vae,
        pre_ny_by_date=pre_ny_by_date,
        obs_features_mmap=obs_features_mmap,
        mtf=use_mtf,
        mtf_windows=mtf_windows,
        regime_observation=regime_observation_enabled(cfg),
        target_timeframes=tuple(
            str(tf) for tf in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"])
        ),
        scheduled_session_closes=scheduled_session_closes(cfg),
        session_start=str(cfg.session.get("start", "08:30")),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `scheduled_session_closes`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Read the configured market-data session calendar.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.scheduled_session_closes` · **Source:** [simulation/environment/trading_environment_factory.py:619](../../../../simulation/environment/trading_environment_factory.py#L619)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  Scheduled close time of day by timeframe.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L448)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "mtf_windows": mtf_windows,
        "regime_observation": regime_observation_enabled(cfg),
        "target_timeframes": tuple(
            str(tf) for tf in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"])
        ),
        "scheduled_session_closes": scheduled_session_closes(cfg),
        "session_start": str(cfg.session.get("start", "08:30")),
        "session_end": str(cfg.session.get("end", "15:00")),
        "session_timezone": str(cfg.session.get("tz", "America/Chicago")),
        "source_clock_model": str(cfg.data.get("timestamp_clock", "native")),
        "trading_policy": policy.to_dict(),
# … caller assertions omitted …
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L911)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        mtf_windows=mtf_windows,
        regime_observation=regime_observation_enabled(cfg),
        target_timeframes=tuple(
            str(tf) for tf in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"])
        ),
        scheduled_session_closes=scheduled_session_closes(cfg),
        session_start=str(cfg.session.get("start", "08:30")),
        session_end=str(cfg.session.get("end", "15:00")),
        session_timezone=str(cfg.session.get("tz", "America/Chicago")),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        trading_policy=policy.to_dict(),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `strategy_from_cfg`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Build ``(strategy, strategy_reward, strategy_weight)`` from the merged config.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.strategy_from_cfg` · **Source:** [simulation/environment/trading_environment_factory.py:192](../../../../simulation/environment/trading_environment_factory.py#L192)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  The strategy, its optional alignment reward, and the reward weight.
  ```

- **Raises:**

  ```text
  ValueError: If the previous-session premium/discount gate is on while its feature is off.
  ```

**Observed usage:**

1. [production caller: `trade_rule_outcomes`](../../../../evaluation/trade_ideas/outcomes.py#L186)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    strategy = strategy_from_cfg(cfg)[0]
    if strategy.min_reward_risk != 1.0:
        raise ValueError(
            f"the trade-idea report assumes a minimum reward:risk of 1R, config has {strategy.min_reward_risk}"
        )
    min_stop = configured_min_sl_points(cfg)
# … caller assertions omitted …
```

2. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L298)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    asset_class = validate_execution_asset_class(str(cfg.data.get("asset_class", "non_futures")))
    strategy, strategy_reward, strategy_weight = strategy_from_cfg(cfg)
    strategy_actions = bool(cfg.env.get("strategy_actions", False))
    sl_buffer_pts = float(cfg.env.get("sl_buffer_pts", 0.0))
    risk_frac_range, rr_ratio_range = strategy_risk_ranges(cfg)
    policy = resolve_trading_policy(cfg)
    resolved_cost_model = cost_model(cfg)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `strategy_risk_ranges`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return the risk-fraction and reward-to-risk ranges for ``TradingEnv``.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.strategy_risk_ranges` · **Source:** [simulation/environment/trading_environment_factory.py:33](../../../../simulation/environment/trading_environment_factory.py#L33)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  ``((risk_frac_low, risk_frac_high), (rr_low, rr_high))``.
  ```

**Observed usage:**

1. [test fixture: `test_direction_only_action_contract_flows_to_evaluation_and_fixed_risk`](../../../../tests/unit/simulation/test_environment/test_trade_setup_factory_config.py#L69)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    eval_common, *_ = build_eval_common(config, arch="tcn")

    assert eval_common["direction_only_actions"] is True
    assert eval_common["direction_only_stop_atr_mult"] == pytest.approx(1.5)
    assert strategy_risk_ranges(config) == (
        (config.risk.default_risk_frac, config.risk.default_risk_frac),
        (config.risk.rr_ratio_default, config.risk.rr_ratio_default),
    )
```

2. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L301)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    asset_class = validate_execution_asset_class(str(cfg.data.get("asset_class", "non_futures")))
    strategy, strategy_reward, strategy_weight = strategy_from_cfg(cfg)
    strategy_actions = bool(cfg.env.get("strategy_actions", False))
    sl_buffer_pts = float(cfg.env.get("sl_buffer_pts", 0.0))
    risk_frac_range, rr_ratio_range = strategy_risk_ranges(cfg)
    policy = resolve_trading_policy(cfg)
    resolved_cost_model = cost_model(cfg)
    resolved_market_slippage = (
        resolved_cost_model.slippage_points
        if tick_fill_slippage_points is None
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`

## `tick_execution_required`

**Kind:** function · **Status:** stable · **Owner:** `simulation.environment.trading_environment_factory`

**Purpose:** Return whether the effective config forbids candle-priced execution fills.

**Exact API:** {py:obj}`simulation.environment.trading_environment_factory.tick_execution_required` · **Source:** [simulation/environment/trading_environment_factory.py:527](../../../../simulation/environment/trading_environment_factory.py#L527)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Resolved run configuration.
  ```

- **Returns:**

  ```text
  ``costs.use_tick_execution``; ``False`` when absent.
  ```

**Observed usage:**

1. [production caller: `build_eval_common`](../../../../simulation/environment/trading_environment_factory.py#L423)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "agent_direction_control": bool(cfg.env.get("agent_direction_control", False)),
        "direction_override_threshold": float(cfg.env.get("direction_override_threshold", 0.0)),
        "fill_delay_ms": fill_delay_ms(cfg),
        "randomized_fill_latency_ms": randomized_fill_latency_ms(cfg),
        "tick_fill_slippage_points": float(resolved_market_slippage),
        "tick_execution_required": tick_execution_required(cfg),
        "max_tick_quote_wait_ms": max_tick_quote_wait_ms(cfg),
        "news_guard": news_guard_config(cfg.execution.get("news_spike_guard")),
        "server_side_protective_orders": bool(
            cfg.execution.get("server_side_protective_orders", False)
        ),
# … caller assertions omitted …
```

2. [production caller: `make_env`](../../../../simulation/environment/trading_environment_factory.py#L757)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        else str(cfg.env.get("observation_schema_version", "account-state-v1"))
    )
    configured_tickbook = (
        tickbook
        if (
            tick_execution_required(cfg)
            or randomized_fill_latency_ms(cfg) > 0.0
            or bool(cfg.env.get("agent_entry_execution", False))
        )
        else None
    )
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/simulation/index`
