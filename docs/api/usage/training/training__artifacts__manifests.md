# Training · `artifacts.manifests`

This page contains 9 public callable records owned by `training.artifacts.manifests`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `action_schema_manifest`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Return the declared action coordinate names and flags, never inferred from the action width.

**Exact API:** {py:obj}`training.artifacts.manifests.action_schema_manifest` · **Source:** [training/artifacts/manifests.py:259](../../../../training/artifacts/manifests.py#L259)

**Inputs and outputs:**

- **Args:**

  ```text
  env: Environment whose action schema is read.
  ```

- **Returns:**

  ```text
  The action schema mapping, or ``None`` when the environment declares none.
  ```

**Observed usage:**

1. [test fixture: `test_build_agent_discrete_keeps_categorical_ent_coef`](../../../../tests/unit/models/test_ppo_log_std.py#L291)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_build_agent_discrete_keeps_categorical_ent_coef() -> None:
    from training.artifacts.manifests import action_schema_manifest

    env = make_env(continuous=False)
    model = build_agent(env, _ppo_cfg(), arch="tcn", algo="ppo")
    schema = build_discrete_trading_action_schema()
    assert model.ent_coef == pytest.approx(0.01)
    assert getattr(model.policy, "log_std", None) is None
    assert env.action_schema.to_dict() == schema.to_dict()
    assert model._action_schema == schema.to_dict()
    assert action_schema_manifest(env) == schema.to_dict()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `action_space_width`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Return the width of the environment's action space.

**Exact API:** {py:obj}`training.artifacts.manifests.action_space_width` · **Source:** [training/artifacts/manifests.py:239](../../../../training/artifacts/manifests.py#L239)

**Inputs and outputs:**

- **Args:**

  ```text
  env: Environment whose action space is read.
  ```

- **Returns:**

  ```text
  The discrete action count, or the first dimension of a vector action space; ``None`` when neither is available.
  ```

**Observed usage:**

1. [test fixture: `test_manifest_serializes_gym_observation_and_action_dimensions_with_fallbacks`](../../../../tests/unit/training/test_training_reporting_contracts.py#L99)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "seq_mask": [12],
        "account": [5],
        "trade_setup_mask": [109],
        "candidate_mask": [217],
    }
    assert action_space_width(env) == 6
    assert (
        action_space_width(type("DiscreteEnv", (), {"action_space": spaces.Discrete(20)})()) == 20
    )

    no_account = type(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `build_training_log`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Build the ``training_log.json`` mapping from one run's results.

**Exact API:** {py:obj}`training.artifacts.manifests.build_training_log` · **Source:** [training/artifacts/manifests.py:44](../../../../training/artifacts/manifests.py#L44)

**Inputs and outputs:**

- **Args:**

  ```text
  seed: Seed of the run.
  mvp: Whether the run used the capped MVP configuration.
  algo: Learning algorithm name.
  arch: Encoder architecture name.
  reward: Legacy CLI reward selector, such as the DSR or sweep shaping choice.
  timesteps: Training timesteps executed.
  train_bars: Number of training bars.
  test_bars: Number of test bars.
  test_m: Test metrics, or ``None`` when report-only evaluation was not run.
  test_result: Report-only result, or ``None`` when it was not evaluated.
  environment_reward_mode: Reward objective used by the environment.
  equity_log_growth_scale: Scale of the log-growth equity objective.
  equity_log_growth_peak_dd_weight: Penalty per peak drawdown percentage point in the log-growth objective.
  equity_log_growth_daily_dd_weight: Penalty per daily drawdown percentage point in the log-growth objective.
  equity_log_growth_daily_room_weight: Penalty weight for increases of the daily-loss room potential; zero disables it.
  equity_log_growth_max_loss_room_weight: Penalty weight for increases of the maximum-loss room potential; zero disables it.
  equity_log_growth_daily_room_start: Fraction of the daily-loss limit that may be used before the daily room penalty starts.
  equity_log_growth_daily_room_end: Fraction of the daily-loss limit at which the daily room potential reaches one.
  equity_log_growth_max_loss_room_start: Fraction of the maximum-loss limit that may be used before the max-loss room penalty starts.
  equity_log_growth_max_loss_room_end: Fraction of the maximum-loss limit at which the max-loss room potential reaches one.
  equity_log_growth_entry_friction_weight: Reward penalty per entry ordinal above the free entries within one session; zero disables entry friction.
  equity_log_growth_entry_friction_free: Number of entries per session that carry no entry friction.
  equity_log_growth_realized_r_weight: Nonnegative weight on the net R multiple realized on the step a trade closes; zero disables the term.
  equity_log_growth_breach_penalty: Negative penalty applied to a new hard risk event.
  train_result: Training-split result mapping, or ``None``.
  strategy: Strategy name used to select or evaluate trades.
  strategy_actions: Whether the strategy supplies actions.
  action_space_width: Width of the action space, or ``None``.
  observation_account_dim: Account observation dimension, or ``None``.
  observation_space_shapes: Observation stream shapes keyed by stream name.
  action_schema: Action schema mapping, or ``None``.
  observation_schema: Observation schema mapping, or ``None``.
  env_flags: Environment flags recorded when provided.
  oos_role: Role of the report-only split: ``final_report_only`` or ``development_only``.
  ```

- **Returns:**

  ```text
  The training log mapping.
  ```

- **Raises:**

  ```text
  ValueError: When the test metrics and the report-only result are not both present or both absent.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_training_log(seed=..., mvp=..., algo=..., arch=..., reward=..., timesteps=..., train_bars=..., test_bars=..., test_m=..., test_result=..., environment_reward_mode=..., equity_log_growth_scale=..., equity_log_growth_peak_dd_weight=..., equity_log_growth_daily_dd_weight=..., equity_log_growth_daily_room_weight=..., equity_log_growth_max_loss_room_weight=..., equity_log_growth_daily_room_start=..., equity_log_growth_daily_room_end=..., equity_log_growth_max_loss_room_start=..., equity_log_growth_max_loss_room_end=..., equity_log_growth_entry_friction_weight=..., equity_log_growth_entry_friction_free=..., equity_log_growth_realized_r_weight=..., equity_log_growth_breach_penalty=..., train_result=..., strategy=..., strategy_actions=..., action_space_width=..., observation_account_dim=..., observation_space_shapes=..., action_schema=..., observation_schema=..., env_flags=..., oos_role=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `entry_funnel_by_split`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Build separately labelled train and report-only test entry funnels.

**Exact API:** {py:obj}`training.artifacts.manifests.entry_funnel_by_split` · **Source:** [training/artifacts/manifests.py:19](../../../../training/artifacts/manifests.py#L19)

**Inputs and outputs:**

- **Args:**

  ```text
  train_result: Training-split result mapping, or ``None``.
  test_result: Report-only test result mapping, or ``None``.
  ```

- **Returns:**

  ```text
  Mapping from split name to that split's entry funnel.
  ```

**Observed usage:**

1. [production caller: `aggregate_seed_results`](../../../../training/artifacts/aggregation.py#L242)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    aggregated["early_abort_reason"] = abort_reasons[0] if abort_reasons else ""
    aggregated["timesteps_completed"] = seed_results[-1]["model_num_timesteps"]

    first = seed_results[0]
    aggregated["entry_funnel_seed"] = int(first["seed"])
    aggregated["entry_funnel_by_split"] = entry_funnel_by_split(
        first.get("train_result"), first.get("test_result")
    )

    evaluation_cfg = getattr(cfg, "evaluation", None)
    development_only = (
        evaluation_cfg.get("development_only", False) is True
        if evaluation_cfg is not None
# … caller assertions omitted …
```

2. [production caller: `build_training_log`](../../../../training/artifacts/manifests.py#L222)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            if test_result is not None and test_result.get("fail_time") is not None
            else None
        ),
        "timestamp": datetime.now().isoformat(),
    }
    log_dict["entry_funnel_by_split"] = entry_funnel_by_split(train_result, test_result)
    if action_space_width is not None:
        log_dict["action_space_width"] = action_space_width
    if observation_account_dim is not None:
        log_dict["observation_account_dim"] = observation_account_dim
    if observation_space_shapes is not None:
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `observation_account_dim`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Return the width of the account observation block in the environment's observation space.

**Exact API:** {py:obj}`training.artifacts.manifests.observation_account_dim` · **Source:** [training/artifacts/manifests.py:618](../../../../training/artifacts/manifests.py#L618)

**Inputs and outputs:**

- **Args:**

  ```text
  env: Environment whose observation space is read.
  ```

- **Returns:**

  ```text
  The account block length, or ``0`` when the observation space has no account block.
  ```

**Observed usage:**

1. [test fixture: `test_manifest_serializes_gym_observation_and_action_dimensions_with_fallbacks`](../../../../tests/unit/training/test_training_reporting_contracts.py#L91)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ),
            "action_space": spaces.Box(-1.0, 1.0, (6,)),
        },
    )()

    assert observation_account_dim(env) == 5
    assert observation_space_shapes(env) == {
        "seq": [12, 7],
        "seq_mask": [12],
        "account": [5],
        "trade_setup_mask": [109],
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `observation_schema_manifest`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Return the explicit meanings of the account observation coordinates.

**Exact API:** {py:obj}`training.artifacts.manifests.observation_schema_manifest` · **Source:** [training/artifacts/manifests.py:276](../../../../training/artifacts/manifests.py#L276)

**Inputs and outputs:**

- **Args:**

  ```text
  env: Environment whose observation schema is read.
  ```

- **Returns:**

  ```text
  The observation schema mapping, or ``None`` when the environment declares none.
  ```

**Observed usage:**

1. [test fixture: `test_training_observation_manifest_records_trade_setup_mask_schema`](../../../../tests/unit/models/test_trade_setup_observation_schema.py#L44)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        trade_setup_actions=True,
        completed_htf_history_enabled=True,
        feature_validity_channels=False,
    )

    manifest = observation_schema_manifest(env)

    assert manifest is not None
    assert manifest["version"] == "account-state-v1"
    assert manifest["trade_setup_observation"] == trade_setup_observation_schema()
    assert manifest["effective_policy_input_schema"]["version"] == "policy-input-streams-v1"
```

2. [test fixture: `test_effective_policy_input_manifest_records_a_bc_runtime_streams`](../../../../tests/unit/models/test_trade_setup_observation_schema.py#L114)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        trade_setup_actions=True,
        completed_htf_history_enabled=history_enabled,
        feature_validity_channels=True,
    )

    manifest = observation_schema_manifest(env)
    assert manifest is not None
    effective = manifest["effective_policy_input_schema"]

    assert effective["completed_htf_history_enabled"] is expected_history
    assert [stream["sequence_key"] for stream in effective["streams"]] == expected_keys
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `observation_space_shapes`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Return every observation branch shape for the run manifest.

**Exact API:** {py:obj}`training.artifacts.manifests.observation_space_shapes` · **Source:** [training/artifacts/manifests.py:636](../../../../training/artifacts/manifests.py#L636)

**Inputs and outputs:**

- **Args:**

  ```text
  env: Environment whose state is read or updated.
  ```

- **Returns:**

  ```text
  Mapping from ``str`` keys to ``list[int]`` values.
  ```

**Observed usage:**

1. [test fixture: `test_manifest_serializes_gym_observation_and_action_dimensions_with_fallbacks`](../../../../tests/unit/training/test_training_reporting_contracts.py#L92)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "action_space": spaces.Box(-1.0, 1.0, (6,)),
        },
    )()

    assert observation_account_dim(env) == 5
    assert observation_space_shapes(env) == {
        "seq": [12, 7],
        "seq_mask": [12],
        "account": [5],
        "trade_setup_mask": [109],
        "candidate_mask": [217],
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `sequence_feature_schema_manifest`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Return the ordered source-column record kept for sequence compatibility.

**Exact API:** {py:obj}`training.artifacts.manifests.sequence_feature_schema_manifest` · **Source:** [training/artifacts/manifests.py:409](../../../../training/artifacts/manifests.py#L409)

**Inputs and outputs:**

- **Args:**

  ```text
  env: Environment whose selected source columns are read.
  ```

- **Returns:**

  ```text
  The sequence feature schema mapping.
  ```

- **Raises:**

  ```text
  RuntimeError: When the training environment does not expose sequence feature columns.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = sequence_feature_schema_manifest(env=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`

## `training_protocol_manifest`

**Kind:** function · **Status:** stable · **Owner:** `training.artifacts.manifests`

**Purpose:** Persist the effective optimizer, reward, and risk protocol of a training run for later reproduction.

**Exact API:** {py:obj}`training.artifacts.manifests.training_protocol_manifest` · **Source:** [training/artifacts/manifests.py:434](../../../../training/artifacts/manifests.py#L434)

**Inputs and outputs:**

- **Args:**

  ```text
  model: Trained model whose optimizer settings are recorded.
  cfg: Resolved run configuration.
  args: Parsed command-line arguments of the run.
  seed: Seed of the run.
  requested_steps: Timesteps requested for the run.
  algo: Learning algorithm name.
  ```

- **Returns:**

  ```text
  The protocol mapping, including the quality lineage and constrained-RL settings.
  ```

- **Raises:**

  ```text
  ValueError: When ``algo`` is not a supported training algorithm.
  ```

**Observed usage:**

1. [test fixture: `test_training_protocol_records_growth_scale`](../../../../tests/unit/training/test_sustainable_growth_variant_resolution.py#L191)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "ftmo": {},
            "constrained_rl": {"enabled": False},
        }
    )
    model = SimpleNamespace(n_envs=2, n_steps=4, num_timesteps=8, ent_coef=0.001)
    manifest = training_protocol_manifest(
        model=model,
        cfg=cfg,
        args=SimpleNamespace(reward="sweep", mvp=True, allow_locked_oos_for_selection=True),
        seed=50,
        requested_steps=8,
    )
    assert manifest["reward"]["mode"] == "equity_log_growth_drawdown"
    assert manifest["reward"]["selector"] == "sweep"
    assert manifest["reward"]["equity_log_growth_scale"] == 25.0
    assert manifest["reward"]["equity_log_growth_peak_dd_weight"] == 0.75
    assert manifest["reward"]["equity_log_growth_daily_dd_weight"] == 1.25
# … caller assertions omitted …
```

2. [test fixture: `test_sac_training_protocol_uses_sac_fields_without_ppo_geometry`](../../../../tests/unit/training/test_sustainable_growth_variant_resolution.py#L230)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "constrained_rl": {"enabled": False},
        }
    )
    model = SimpleNamespace(n_envs=2, num_timesteps=8)

    manifest = training_protocol_manifest(
        model=model,
        cfg=cfg,
        args=SimpleNamespace(reward="dsr"),
        seed=50,
        requested_steps=8,
        algo="sac",
    )

    assert manifest["algorithm"] == "sac"
    assert manifest["sac"]["buffer_size"] == 64
    assert manifest["sac"]["entropy_coefficient"] == "auto"
    assert manifest["action_distribution"] == "squashed_diagonal_gaussian"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/training/index`
