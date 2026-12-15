# Decisioning · `actions`

This page contains 13 public callable records owned by `decisioning.actions`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ActionSchema`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Ordered continuous and categorical action-coordinate contract.

**Exact API:** {py:obj}`decisioning.actions.ActionSchema` · **Source:** [decisioning/actions.py:119](../../../../decisioning/actions.py#L119)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `build_action_schema`](../../../../decisioning/actions.py#L250)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if has_tp_mode:
        coordinates.append("tp_mode")
    if has_simplex:
        coordinates.extend(("z1", "z2"))
    coordinates.append("exit")
    return ActionSchema(
        names=tuple(coordinates),
        has_direction=has_direction,
        has_sl_mode=has_sl_mode,
        has_tp_mode=has_tp_mode,
        has_multi_tp=has_multi_tp,
        has_simplex=has_simplex,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DiscreteActionSchema`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Named categorical actions for the legacy 20-action trading interface.

**Exact API:** {py:obj}`decisioning.actions.DiscreteActionSchema` · **Source:** [decisioning/actions.py:23](../../../../decisioning/actions.py#L23)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `build_discrete_trading_action_schema`](../../../../decisioning/actions.py#L103)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        for direction in ("long", "short")
        for risk in risk_levels
        for rr in rr_levels
    )
    names.append("exit")
    return DiscreteActionSchema(tuple(names))
```

2. [production caller: `build_direction_action_schema`](../../../../decisioning/actions.py#L112)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def build_direction_action_schema() -> DiscreteActionSchema:
    return DiscreteActionSchema(
        ("flat", "long", "short"),
        version=DIRECTION_ACTION_SCHEMA_VERSION,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `build_action_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Build the ordered action schema for a selected set of strategy controls.

**Exact API:** {py:obj}`decisioning.actions.build_action_schema` · **Source:** [decisioning/actions.py:213](../../../../decisioning/actions.py#L213)

**Inputs and outputs:**

- **Args:**

  ```text
  has_direction: Include an explicit long/short coordinate.
  has_sl_mode: Include stop-loss mode selection.
  has_tp_mode: Include take-profit mode selection.
  has_multi_tp: Include multiple target selection.
  has_simplex: Include simplex target-allocation coordinates.
  ```

- **Returns:**

  ```text
  Schema with canonical coordinate order and version.
  ```

- **Raises:**

  ```text
  ValueError: If ``has_simplex`` is set without ``has_multi_tp``.
  ```

**Observed usage:**

1. [test fixture: `_overlay_tape`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L426)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _overlay_tape(flags: dict[str, bool], combo_index: int, allow_ema: bool) -> dict[str, Any]:
    expected_schema = build_action_schema(
        has_direction=flags["has_direction"],
        has_sl_mode=flags["has_sl_mode"],
        has_tp_mode=flags["has_tp_mode"],
        has_multi_tp=flags["has_multi_tp"],
        has_simplex=flags["has_simplex"],
    )
    env = _overlay_env(flags, allow_ema)
    assert tuple(env.action_schema.names) == expected_schema.names
    rng = np.random.default_rng([SEED, combo_index, int(allow_ema)])
    row = _overlay_reference_row()
    cases = []
# … caller assertions omitted …
```

2. [test fixture: `_schema_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L680)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _schema_entries() -> dict[str, Any]:
    overlay = []
    for flags in _overlay_flag_sets():
        schema = build_action_schema(**flags)
        canonical = _canonical(schema.version, schema.key, schema.names)
        overlay.append(
            {
                "flags": flags,
                "version": schema.version,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `build_action_schema_from_config`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Build the configured action schema shared by training, replay, and reports.

**Exact API:** {py:obj}`decisioning.actions.build_action_schema_from_config` · **Source:** [decisioning/actions.py:260](../../../../decisioning/actions.py#L260)

**Inputs and outputs:**

- **Args:**

  ```text
  env_config: Environment action settings from the resolved run config.
  ```

- **Returns:**

  ```text
  Discrete, continuous-coordinate, or trade-setup schema matching the configuration.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction_only_actions`` is combined with another
      action mode, or ``agent_entry_execution`` is set without
      ``trade_setup_actions``.
  ```

**Observed usage:**

1. [test fixture: `test_configured_trade_setup_schema_includes_selected_entry_execution`](../../../../tests/unit/decisioning/test_action_schema_config.py#L11)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_configured_trade_setup_schema_includes_selected_entry_execution() -> None:
    schema = build_action_schema_from_config(
        {
            "trade_setup_actions": True,
            "agent_entry_execution": True,
            "allow_agent_sl_mode": True,
            "allow_agent_tp_mode": True,
            "allow_multi_tp": False,
        }
    )

    assert schema == build_trade_setup_action_schema(
        has_sl_mode=True,
        has_tp_mode=True,
        has_multi_tp=False,
# … caller assertions omitted …
```

2. [test fixture: `test_configured_market_only_trade_setup_omits_execution_controls`](../../../../tests/unit/decisioning/test_action_schema_config.py#L30)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_configured_market_only_trade_setup_omits_execution_controls() -> None:
    schema = build_action_schema_from_config(
        {"trade_setup_actions": True, "agent_entry_execution": False}
    )

    assert schema == build_trade_setup_action_schema(
        has_entry_execution=False,
        has_sl_mode=True,
    )
    assert "entry_execution" not in schema.indices
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `build_direction_action_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Describe the flat/long/short categorical entry contract.

**Exact API:** {py:obj}`decisioning.actions.build_direction_action_schema` · **Source:** [decisioning/actions.py:106](../../../../decisioning/actions.py#L106)

**Inputs and outputs:**

- **Returns:**

  ```text
  Versioned schema with flat, long, and short categorical actions.
  ```

**Observed usage:**

1. [production caller: `build_action_schema_from_config`](../../../../decisioning/actions.py#L289)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                "agent_entry_execution",
                "continuous_actions",
            )
        ):
            raise ValueError("direction_only_actions cannot be combined with other action modes")
        return build_direction_action_schema()
    if bool(env_config.get("trade_setup_actions", False)):
        from decisioning.trade_setup import build_trade_setup_action_schema

        return build_trade_setup_action_schema(
            has_sl_mode=bool(env_config.get("allow_agent_sl_mode", True)),
# … caller assertions omitted …
```

2. [production caller: `_initialize_action_and_episode_contracts`](../../../../simulation/environment/action_episode_initialization.py#L187)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        self.limit_order_require_trade_through = bool(limit_order_require_trade_through)
        if self.agent_entry_execution and not self.trade_setup_actions:
            raise ValueError("env.agent_entry_execution requires env.trade_setup_actions=true")

        if self.direction_only_actions:
            self.action_schema = build_direction_action_schema()
            self.action_space = spaces.Discrete(self.action_schema.width)
        elif self.trade_setup_actions:
            self.action_schema = build_trade_setup_action_schema(
                has_sl_mode=self.allow_agent_sl_mode,
                has_tp_mode=self.allow_agent_tp_mode,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `build_discrete_trading_action_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Describe the exact categorical menu used by ``TradingEnv`` Discrete(20).

**Exact API:** {py:obj}`decisioning.actions.build_discrete_trading_action_schema` · **Source:** [decisioning/actions.py:74](../../../../decisioning/actions.py#L74)

**Inputs and outputs:**

- **Args:**

  ```text
  n_actions: Number of choices; only 20 is supported.
  ```

- **Returns:**

  ```text
  Schema with the 20 ordered category names.
  ```

- **Raises:**

  ```text
  ValueError: If ``n_actions`` is not 20.
  ```

**Observed usage:**

1. [test fixture: `_schema_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L714)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                "names": list(ts_schema.names),
                "canonical": canonical,
                "fingerprint": _fingerprint_hex(canonical),
            }
        )
    discrete = build_discrete_trading_action_schema(20)
    discrete_canonical = _canonical(DISCRETE_TRADING_SCHEMA_VERSION, "discrete-20", discrete.names)
    return {
        "fingerprint_algorithm": "fnv1a-64",
        "discrete": {
            "version": DISCRETE_TRADING_SCHEMA_VERSION,
# … caller assertions omitted …
```

2. [test fixture: `build_fixture`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L1480)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    invalid = _invalid_cases()
    _verify_invalid_cases(invalid)
    frame_rows = sorted(
        {case["mask"]["row"] for tape in trade_setup_tapes for case in tape["cases"]} - {None}
    )
    discrete = build_discrete_trading_action_schema(20)
    invalid_for_json = [
        {**case, "action": [_json_number(value) for value in case["action"]]} for case in invalid
    ]
    return {
        "fixture": "qrl-decisioning-schema",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `ActionSchema.indices`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Map every coordinate name to its position in the action vector.

**Exact API:** {py:obj}`decisioning.actions.ActionSchema.indices` · **Source:** [decisioning/actions.py:150](../../../../decisioning/actions.py#L150)

**Inputs and outputs:**

- **Returns:**

  ```text
  Coordinate name mapped to its index. With multi-TP, ``target`` is
  an alias for the ``tp1_sel`` index.
  ```

**Observed usage:**

1. [test fixture: `test_decision_log_uses_action_schema_indices`](../../../../tests/integration/test_action_schema_contract.py#L34)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_decision_log_uses_action_schema_indices(flags: dict[str, bool]) -> None:
    schema = build_action_schema(**flags)
    raw = np.linspace(-0.9, 0.9, schema.width, dtype=np.float32)
    unit = (raw + 1.0) / 2.0
    record = _decision_from_action(raw, unit, schema)
    for name, idx in schema.indices.items():
        if name == "target":
            assert record["action_target"] == pytest.approx(raw[idx])
        else:
            assert record[f"action_{name}"] == pytest.approx(raw[idx])
    assert record["exit_u"] == pytest.approx(unit[schema.indices["exit"]])
```

2. [test fixture: `test_action_schema_flag_combinations_have_unique_coordinates`](../../../../tests/unit/decisioning/test_trade_setup_properties.py#L106)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        has_simplex=has_simplex,
    )

    assert len(schema.names) == schema.width == len(set(schema.names))
    assert schema.names[0] == "trade_setup"
    assert schema.indices["trade_setup"] == 0
    assert ("sl_mode" in schema.names) is has_sl
    assert ("tp_mode" in schema.names) is has_tp
    assert ("z1" in schema.names) is has_simplex
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `ActionSchema.key`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Return the canonical key describing the enabled coordinate flags.

**Exact API:** {py:obj}`decisioning.actions.ActionSchema.key` · **Source:** [decisioning/actions.py:163](../../../../decisioning/actions.py#L163)

**Inputs and outputs:**

- **Returns:**

  ```text
  A short canonical key for known flag combinations (such as ``"5"``
  or ``"12"``), else ``"v2:"`` followed by the five flags as 0 or 1.
  ```

**Observed usage:**

1. [test fixture: `_schema_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L681)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _schema_entries() -> dict[str, Any]:
    overlay = []
    for flags in _overlay_flag_sets():
        schema = build_action_schema(**flags)
        canonical = _canonical(schema.version, schema.key, schema.names)
        overlay.append(
            {
                "flags": flags,
                "version": schema.version,
                "key": schema.key,
# … caller assertions omitted …
```

2. [test fixture: `_checkpoint_cases`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L953)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        for expected in family:
            other = next(
                (
                    schema
                    for schema in family
                    if schema.width == expected.width and schema.key != expected.key
                ),
                None,
            )
            variants: list[tuple[str, int, str | None, str | None]] = [
                ("exact", expected.width, expected.version, expected.key),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `ActionSchema.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Return the complete JSON-safe coordinate contract.

**Exact API:** {py:obj}`decisioning.actions.ActionSchema.to_dict` · **Source:** [decisioning/actions.py:193](../../../../decisioning/actions.py#L193)

**Inputs and outputs:**

- **Returns:**

  ```text
  JSON-safe mapping with version, key, width, ordered ``coordinates``,
  and the five ``has_*`` flags.
  ```

**Observed usage:**

1. [test fixture: `test_action_schema_flag_combinations_keep_order_and_json_contract`](../../../../tests/unit/decisioning/test_trade_setup_properties.py#L156)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        expected_coordinates.append("tp_mode")
    if has_simplex:
        expected_coordinates.extend(("z1", "z2"))
    expected_coordinates.append("exit")

    serialized = json.loads(json.dumps(schema.to_dict()))
    expected_contract = {
        "version": schema.version,
        "key": schema.key,
        "width": len(expected_coordinates),
        "coordinates": expected_coordinates,
# … caller assertions omitted …
```

2. [test fixture: `test_discrete_checkpoint_requires_and_validates_named_categories`](../../../../tests/unit/models/test_action_schema_checkpoint.py#L113)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_discrete_checkpoint_requires_and_validates_named_categories() -> None:
    schema = build_discrete_trading_action_schema()
    model = SimpleNamespace(action_space=spaces.Discrete(schema.width), policy=SimpleNamespace())
    with pytest.raises(ValueError, match="unversioned discrete"):
        validate_model_discrete_action_schema(model, schema, schema.to_dict())

    bind_discrete_action_schema(model, schema)

    assert validate_model_discrete_action_schema(model, schema, schema.to_dict()) == "verified"
    assert model._action_schema["coordinates"][0] == "hold"
    assert model._action_schema["coordinates"][1] == "enter_long_risk_low_rr_low"
    assert model._action_schema["coordinates"][10] == "enter_short_risk_low_rr_low"
    assert model._action_schema["coordinates"][-1] == "exit"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `ActionSchema.width`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Return the number of action coordinates.

**Exact API:** {py:obj}`decisioning.actions.ActionSchema.width` · **Source:** [decisioning/actions.py:141](../../../../decisioning/actions.py#L141)

**Inputs and outputs:**

- **Returns:**

  ```text
  ``len(names)``.
  ```

**Observed usage:**

1. [test fixture: `_strict_trade_setup_tape`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L581)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            has_multi_tp=flags["has_multi_tp"],
            has_simplex=flags["has_simplex"],
            has_entry_execution=flags["has_entry_execution"],
        )
        for _ in range(4):
            values = [float(v) for v in rng.uniform(-1.0, 1.0, schema.width)]
            entry = None
            if flags["has_entry_execution"]:
                choice = decode_trade_setup_execution_choice(
                    values, schema, max_limit_offset_atr=2.0, max_limit_ttl_bars=5
                )
# … caller assertions omitted …
```

2. [test fixture: `_invalid_cases`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L653)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
        cases.append(
            {
                "path": "trade_setup",
                "flags": flags,
                "action": [0.0] * (schema.width - 1),
                "expect": "width_mismatch",
            }
        )
        bad = [0.0] * schema.width
        bad[0] = float("inf")
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DiscreteActionSchema.key`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Return the stable key for this categorical action menu.

**Exact API:** {py:obj}`decisioning.actions.DiscreteActionSchema.key` · **Source:** [decisioning/actions.py:44](../../../../decisioning/actions.py#L44)

**Inputs and outputs:**

- **Returns:**

  ```text
  ``"discrete-<width>"``.
  ```

**Observed usage:**

1. [test fixture: `test_versioned_continuous_checkpoint_restores_policy_layout_metadata`](../../../../tests/unit/learning/test_action_schema_validation_contracts.py#L99)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_versioned_continuous_checkpoint_restores_policy_layout_metadata() -> None:
    schema = build_action_schema()
    model = _continuous_model(
        schema.width,
        _action_schema_version=schema.version,
        _action_layout_key=schema.key,
    )

    assert validate_model_action_schema(model, schema) is None
    assert model.policy._action_schema_version == schema.version
    assert model.policy._action_layout_key == schema.key
```

2. [test fixture: `test_discrete_legacy_schema_needs_exact_layout_opt_in_and_is_labeled`](../../../../tests/unit/learning/test_action_schema_validation_contracts.py#L119)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    disposition = validate_model_discrete_action_schema(
        model,
        schema,
        source_schema=None,
        allow_legacy=True,
        legacy_layout_key=schema.key,
    )

    assert disposition == "legacy_unverified"
    assert model._action_schema["checkpoint_metadata"] == disposition
    assert model.policy._action_schema == model._action_schema
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DiscreteActionSchema.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Return the complete ordered category contract.

**Exact API:** {py:obj}`decisioning.actions.DiscreteActionSchema.to_dict` · **Source:** [decisioning/actions.py:52](../../../../decisioning/actions.py#L52)

**Inputs and outputs:**

- **Returns:**

  ```text
  JSON-safe mapping with ``kind`` ``"discrete"``, version, key,
  width, ordered ``coordinates``, and all ``has_*`` flags false.
  ```

**Observed usage:**

1. [test fixture: `__init__`](../../../../tests/unit/evaluation/test_rollout.py#L46)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def __init__(self, script: dict[int, int], default: int = 0):
    self.script = script
    self.default = default
    self.t = 0
    self.action_space: spaces.Space[Any] = spaces.Discrete(20)
    self._action_schema: dict[str, object] = build_discrete_trading_action_schema().to_dict()
```

2. [test fixture: `test_evaluate_provider_uses_the_same_trading_rollout`](../../../../tests/unit/evaluation/test_rollout.py#L442)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert result["equity"].index[0] == bars.index[obs_window]
    assert len(result["equity"]) == len(bars) - obs_window + 1
    typed_decisions = result["policy_decisions"]["typed_decision"].dropna()
    assert len(typed_decisions) == result["n_steps"]
    assert all(record["provider_id"] == "sb3-policy" for record in typed_decisions)
    expected_schema = build_discrete_trading_action_schema().to_dict()
    assert all(
        record["action_schema"]["version"] == expected_schema["version"]
        for record in typed_decisions
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DiscreteActionSchema.width`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.actions`

**Purpose:** Number of categorical choices in the discrete action space.

**Exact API:** {py:obj}`decisioning.actions.DiscreteActionSchema.width` · **Source:** [decisioning/actions.py:35](../../../../decisioning/actions.py#L35)

**Inputs and outputs:**

- **Returns:**

  ```text
  ``len(names)``.
  ```

**Observed usage:**

1. [test fixture: `_schema_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L721)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    return {
        "fingerprint_algorithm": "fnv1a-64",
        "discrete": {
            "version": DISCRETE_TRADING_SCHEMA_VERSION,
            "key": "discrete-20",
            "width": discrete.width,
            "names": list(discrete.names),
            "canonical": discrete_canonical,
            "fingerprint": _fingerprint_hex(discrete_canonical),
        },
        "overlay": overlay,
# … caller assertions omitted …
```

2. [test fixture: `build_fixture`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L1491)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "version": 1,
        "source": "generated from the Python reference by tests/integration/parity/test_native_decisioning_fixture.py",
        "schemas": _schema_entries(),
        "catalog": _catalog_entries(),
        "observations": _observation_entries(),
        "discrete_tape": [{"index": i, "name": discrete.names[i]} for i in range(discrete.width)],
        "discrete_decode_tape": _discrete_decode_tape(),
        "overlay_tapes": overlay_tapes,
        "entry_idea_frame": _entry_idea_frame_entries(frame_rows),
        "trade_setup_tapes": trade_setup_tapes,
        "strict_trade_setup_tapes": _strict_trade_setup_tape(),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`
