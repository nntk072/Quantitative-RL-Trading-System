# Evaluation · `rollout.trained_policy_rollout`

This page contains 3 public callable records owned by `evaluation.rollout.trained_policy_rollout`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `evaluate_provider`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.rollout.trained_policy_rollout`

**Purpose:** Evaluate a backend-neutral decision provider through the trading environment.

**Exact API:** {py:obj}`evaluation.rollout.trained_policy_rollout.evaluate_provider` · **Source:** [evaluation/rollout/trained_policy_rollout.py:996](../../../../evaluation/rollout/trained_policy_rollout.py#L996)

**Inputs and outputs:**

- **Args:**

  ```text
  provider: Decision provider that maps observations to actions.
  bars: Market bars to process.
  features: Feature DataFrame indexed by bar timestamp.
  **kwargs: Keyword arguments forwarded to the provider.
  ```

- **Returns:**

  ```text
  Evaluation output dictionary for the provider's policy.
  ```

- **Raises:**

  ```text
  TypeError: If ``provider`` does not implement the DecisionProvider interface.
  ```

**Observed usage:**

1. [test fixture: `test_evaluate_provider_uses_the_same_trading_rollout`](../../../../tests/unit/evaluation/test_rollout.py#L442)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    provider = SB3DecisionProvider(
        _ScriptedModel(script),
        input_schema_version=OBSERVATION_SCHEMA_V1,
    )

    result = evaluate_provider(
        provider,
        bars=bars,
        features=features,
        obs_window=obs_window,
        initial_balance=100_000.0,
    )

    assert not result["trades"].empty
    assert result["completed_data_split"] is True
    assert result["equity"].index[0] == bars.index[obs_window]
    assert len(result["equity"]) == len(bars) - obs_window + 1
# … caller assertions omitted …
```

2. [test fixture: `test_evaluate_provider_rejects_object_without_provider_metadata`](../../../../tests/unit/evaluation/test_rollout.py#L877)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_evaluate_provider_rejects_object_without_provider_metadata() -> None:
    with pytest.raises(TypeError, match="requires a DecisionProvider implementation"):
        evaluate_provider(object(), pd.DataFrame(), pd.DataFrame())
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `evaluate_model`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.rollout.trained_policy_rollout`

**Purpose:** Walk a trained RL ``model`` over *bars*/*features* and collect trades.

**Exact API:** {py:obj}`evaluation.rollout.trained_policy_rollout.evaluate_model` · **Source:** [evaluation/rollout/trained_policy_rollout.py:74](../../../../evaluation/rollout/trained_policy_rollout.py#L74)

**Inputs and outputs:**

- **Args:**

  ```text
  model: Model used for this operation.
  bars: Market bars to process.
  features: Feature DataFrame indexed by bar timestamp.
  obs_window: Numeric value used for the obs window.
  initial_balance: Numeric value used for the initial balance.
  cost_model: Execution cost model for the replay.
  asset_class: Configured asset class passed to the evaluation environment.
  broker_kwargs: Key-value data used for the broker kwargs.
  guardrail_kwargs: Key-value data used for the guardrail kwargs.
  risk_frac_range: Risk-fraction values to sweep.
  rr_ratio_range: Reward:risk ratio values to sweep.
  swing_buffer_pts: Numeric value used for the swing buffer pts.
  min_lot: Numeric value used for the min lot.
  max_lot: Numeric value used for the max lot.
  lot_step: Broker volume increment used for risk-based sizing.
  contract_size: Number specifying the contract size for this operation.
  max_loss_per_trade_usd: Numeric value used for the max loss per trade usd.
  dsr_eta: Numeric value used for the dsr eta.
  deterministic: Whether to enable or require the deterministic.
  max_episode_steps: Number specifying the max episode steps for this operation.
  continuous_actions: Whether to enable or require the continuous actions.
  use_sweep_reward: Whether to enable or require the use sweep reward.
  sweep_alpha: Numeric value used for the sweep alpha.
  sweep_beta: Numeric value used for the sweep beta.
  sweep_hold_bars: Bar count forwarded to the simulation environment as ``sweep_hold_bars``.
  dsr_weight: Numeric value used for the dsr weight.
  sweep_weight: Numeric value used for the sweep weight.
  block_overnight: Whether to enable or require the block overnight.
  entry_not_before_index: Bars before this index are warmup: no entries are taken there,
      and the returned equity and drawdown start at this index.
  eod_risk: Key-value data used for the eod risk.
  use_vae: Whether to enable or require the use vae.
  vae: Frozen VAE encoder.
  strategy: Strategy used to select or evaluate trades.
  strategy_actions: Whether to enable or require the strategy actions.
  trade_setup_actions: Whether to enable or require the trade setup actions.
  trade_setup_candidate_timeframes: Timeframes that can contribute setup candidates.
  completed_htf_history_enabled: Whether completed HTF history enters observations.
  trade_pattern_filter: Whether entries must match ``allowed_trade_patterns``.
  allowed_trade_patterns: Pattern mappings used when the filter is on.
  candidate_geometry_actions: Whether the policy consumes the fixed candidate
      price-geometry observation tensor.
  agent_entry_execution: Whether the policy selects market or limit execution.
  entry_state_machine: Whether to enable or require the entry state machine.
  candidate_max_age_bars: Bar count forwarded to the simulation environment as ``candidate_max_age_bars``.
  arm_requires_retest: Whether to enable or require the arm requires retest.
  entry_state_observation: Whether to enable or require the entry state observation.
  entry_budget_observation: Whether the account inputs show entries and cooldown left.
  observation_schema_version: Schema version of the observations.
  observation_age_scale_bars: Bar count forwarded to the simulation environment as ``observation_age_scale_bars``.
  reachable_r_validity_mask: Whether to append the reachable-R validity sequence channel.
  strict_research_eligibility: Whether to enable or require the strict research eligibility.
  strategy_reward: Strategy reward configuration.
  strategy_weight: Numeric value used for the strategy weight.
  sl_buffer_pts: Numeric value used for the sl buffer pts.
  pre_ny_by_date: Key-value data used for the pre ny by date.
  min_sl_atr_mult: Numeric value used for the min sl atr mult.
  min_sl_points: Numeric value used for the min sl points.
  max_entries_per_session: Numeric value used for the max entries per session.
  open_manipulation_bars: Opening blackout length in bars, from the session open.
  entry_cooldown_bars: Bar count forwarded to the simulation environment as ``entry_cooldown_bars``.
  reward_mode: Reward mode name.
  equity_log_growth_scale: Numeric value used for the equity log growth scale.
  equity_log_growth_peak_dd_weight: Penalty weight for peak drawdown under R1 reward.
  equity_log_growth_daily_dd_weight: Penalty weight for daily drawdown under R1 reward.
  equity_log_growth_daily_room_weight: Penalty weight for increases of the daily-loss room potential; zero disables it.
  equity_log_growth_max_loss_room_weight: Penalty weight for increases of the maximum-loss room potential; zero disables it.
  equity_log_growth_daily_room_start: Fraction of the daily-loss limit that may be used before the daily room penalty starts.
  equity_log_growth_daily_room_end: Fraction of the daily-loss limit at which the daily room potential reaches one.
  equity_log_growth_max_loss_room_start: Fraction of the maximum-loss limit that may be used before the max-loss room penalty starts.
  equity_log_growth_max_loss_room_end: Fraction of the maximum-loss limit at which the max-loss room potential reaches one.
  equity_log_growth_entry_friction_weight: Reward penalty per entry ordinal above the free entries within one session; zero disables entry friction.
  equity_log_growth_entry_friction_free: Number of entries per session that carry no entry friction.
  equity_log_growth_realized_r_weight: Nonnegative weight on the net R multiple realized on the step a trade closes; zero disables the term.
  equity_log_growth_breach_penalty: Penalty for breaching risk limits under R1 reward.
  fixed_risk_usd: Numeric value used for the fixed risk usd.
  risk_band_max_usd: Numeric value used for the risk band max usd.
  risk_band_hold_below_usd: Numeric value used for the risk band hold below usd.
  risk_mode: Risk mode name.
  allow_ema_exit: Whether to enable or require the allow ema exit.
  ema_runner_fraction: Numeric value used for the ema runner fraction.
  entry_intensity_threshold: Numeric value used for the entry intensity threshold.
  peak_trailing_dd_limit: Numeric value used for the peak trailing dd limit.
  tickbook: Tick-quote book used to fill orders.
  tick_execution_required: Whether to enable or require the tick execution required.
  fill_delay_ms: Numeric value used for the fill delay ms.
  randomized_fill_latency_ms: Numeric value used for the randomized fill latency ms.
  max_tick_quote_wait_ms: Numeric value used for the max tick quote wait ms.
  fill_latency_bars: Whole-M1-bar delay applied to entry orders.
  tick_fill_slippage_points: Market-fill slippage override. Defaults to the
      supplied ``cost_model.slippage_points``; explicit zero preserves a
      zero-slippage replay.
  execution_seed: Seed for the fill jitter.
  agent_direction_control: Whether to enable or require the agent direction control.
  direction_override_threshold: Numeric value used for the direction override threshold.
  direction_only_actions: Whether the policy uses flat/long/short actions.
  direction_only_stop_atr_mult: ATR multiplier for the direction-only stop.
  sl_mode: Stop-loss mode name.
  tp_mode: Take-profit mode name.
  tp_reference: Take-profit reference name.
  allow_agent_sl_mode: Whether to enable or require the allow agent sl mode.
  sl_mode_defer_threshold: Numeric value used for the sl mode defer threshold.
  allow_agent_tp_mode: Whether to enable or require the allow agent tp mode.
  tp_mode_defer_threshold: Numeric value used for the tp mode defer threshold.
  allow_multi_tp: Whether to enable or require the allow multi tp.
  allow_simplex: Whether to enable or require the allow simplex.
  tp_breakeven_alpha: Numeric value used for the tp breakeven alpha.
  risk_floor: Numeric value used for the risk floor.
  mtf: Whether to enable or require the mtf.
  mtf_windows: Key-value data used for the mtf windows.
  regime_observation: Whether to enable or require the regime observation.
  feature_validity_channels: Whether sequence streams include per-feature finite masks.
  target_timeframes: Timeframe labels for take-profit targets, for example ``'H1'``.
  scheduled_session_closes: Key-value data used for the scheduled session closes.
  session_start: Session start time, as text.
  session_end: Session close in the configured session timezone.
  session_timezone: IANA timezone used for session boundaries.
  source_clock_model: Interpretation of raw chart-index wall labels.
  env: Environment whose state is read or updated.
  legacy_sequence_columns: Whether to enable or require the legacy sequence columns.
  sequence_columns_override: Exact saved input coordinates for a bounded replay.
  trading_policy: Key-value data used for the trading policy.
  limit_order_max_offset_atr: Maximum policy limit distance in ATR units.
  limit_order_max_ttl_bars: Maximum pending-limit lifetime in M1 bars.
  limit_order_require_trade_through: Whether limit fills require a trade through the price.
  server_side_protective_orders: Resolve attached SL/TP orders on triggering ticks.
  news_guard: Guard settings forwarded to the environment; None disables the guard.
  ```

- **Returns:**

  ```text
  dict with keys ``equity``, ``trades``, ``account``, ``breaches``,:
  ``breach_events``, ``n_sessions``, ``n_breach_sessions``,:
  ``n_sessions_with_trades``, ``n_sessions_skipped`` — the same shape:
  produced by ``simulation.backtest.run_backtest``.:
  ```

- **Raises:**

  ```text
  ValueError: If the evaluation environment does not use the requested sequence columns, the
      execution seed is negative or missing for randomized tick fills, or the constrained-RL
      checkpoint state or its loss-limit metadata is invalid.
  RuntimeError: If a candidate-geometry rollout lacks a trade-setup action and Dict
      observation, or the environment decision trace disagrees with the policy action or the
      observation mask.
  ```

**Observed usage:**

1. [test fixture: `test_random_setup_baseline_uses_shared_rollout_decision_trace`](../../../../tests/integration/evaluation/test_random_eligible_setup_rollout.py#L106)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert schema.names[0] == "trade_setup"
    model = RandomEligibleSetupRolloutModel(
        RandomEligibleSetupPolicy(schema, seed=17, trade_probability=1.0)
    )

    result = evaluate_model(
        model,
        bars,
        features,
        env=env,
        strategy_actions=True,
        trade_setup_actions=True,
    )

    decisions = result["trade_setup_decisions"]
    assert len(decisions) == 4
    assert decisions["decision_id"].notna().all()
    assert decisions["decision_id"].is_unique
# … caller assertions omitted …
```

2. [test fixture: `test_model_choice_probabilities_survive_rollout_and_artifact_export`](../../../../tests/integration/evaluation/test_random_eligible_setup_rollout.py#L260)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert isinstance(schema, TradeSetupActionSchema)
    candidate_id = trade_setup_candidate_id("fvg_retest", "M5", 1)
    probabilities = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
    probabilities[[NO_TRADE_ID, candidate_id]] = [0.25, 0.75]

    result = evaluate_model(
        _FixedSetupModel(schema, candidate_id, probabilities),
        bars,
        features,
        env=env,
        strategy_actions=True,
        trade_setup_actions=True,
    )
    run_dir = save_run(
        run_dir=tmp_path / "model-choice-trace",
        train_result=result,
        train_metrics=calculate_metrics(
            result["equity"],
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `evaluate_provider`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.rollout.trained_policy_rollout`

**Purpose:** Evaluate a backend-neutral decision provider through the trading environment.

**Exact API:** {py:obj}`evaluation.rollout.trained_policy_rollout.evaluate_provider` · **Source:** [evaluation/rollout/trained_policy_rollout.py:996](../../../../evaluation/rollout/trained_policy_rollout.py#L996)

**Inputs and outputs:**

- **Args:**

  ```text
  provider: Decision provider that maps observations to actions.
  bars: Market bars to process.
  features: Feature DataFrame indexed by bar timestamp.
  **kwargs: Keyword arguments forwarded to the provider.
  ```

- **Returns:**

  ```text
  Evaluation output dictionary for the provider's policy.
  ```

- **Raises:**

  ```text
  TypeError: If ``provider`` does not implement the DecisionProvider interface.
  ```

**Observed usage:**

1. [test fixture: `test_evaluate_provider_uses_the_same_trading_rollout`](../../../../tests/unit/evaluation/test_rollout.py#L442)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    provider = SB3DecisionProvider(
        _ScriptedModel(script),
        input_schema_version=OBSERVATION_SCHEMA_V1,
    )

    result = evaluate_provider(
        provider,
        bars=bars,
        features=features,
        obs_window=obs_window,
        initial_balance=100_000.0,
    )

    assert not result["trades"].empty
    assert result["completed_data_split"] is True
    assert result["equity"].index[0] == bars.index[obs_window]
    assert len(result["equity"]) == len(bars) - obs_window + 1
# … caller assertions omitted …
```

2. [test fixture: `test_evaluate_provider_rejects_object_without_provider_metadata`](../../../../tests/unit/evaluation/test_rollout.py#L877)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_evaluate_provider_rejects_object_without_provider_metadata() -> None:
    with pytest.raises(TypeError, match="requires a DecisionProvider implementation"):
        evaluate_provider(object(), pd.DataFrame(), pd.DataFrame())
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
