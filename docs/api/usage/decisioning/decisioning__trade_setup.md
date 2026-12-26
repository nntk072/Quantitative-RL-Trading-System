# Decisioning · `trade_setup`

This page contains 23 public callable records owned by `decisioning.trade_setup`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TradeSetupActionSchema`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Versioned Box action layout whose first coordinate selects a setup.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupActionSchema` · **Source:** [decisioning/trade_setup.py:242](../../../../decisioning/trade_setup.py#L242)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_technical_rule_uses_only_an_eligible_candidate_in_signal_direction`](../../../../tests/unit/evaluation/test_matched_setup_baseline_cli.py#L475)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_technical_rule_uses_only_an_eligible_candidate_in_signal_direction() -> None:
    policy_type = getattr(rollout_package, "TechnicalRuleSetupPolicy", None)
    assert policy_type is not None, "matched technical-rule policy is missing"
    schema = TradeSetupActionSchema(
        names=("trade_setup", "risk"),
        has_sl_mode=False,
        has_tp_mode=False,
        has_multi_tp=False,
        has_simplex=False,
    )
    long_id = trade_setup_candidate_id(TRADE_SETUP_IDEAS[0], TRADE_SETUP_TIMEFRAMES[0], 1)
    short_id = trade_setup_candidate_id(TRADE_SETUP_IDEAS[0], TRADE_SETUP_TIMEFRAMES[0], -1)
    policy = policy_type(schema, signals=[0.0, 1.0, -1.0, 1.0], first_bar_index=1)
    mask = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
    mask[NO_TRADE_ID] = 1.0
# … caller assertions omitted …
```

2. [test fixture: `test_tier0_rollout_returns_synthetic_trade_equity_and_seeded_policy_metadata`](../../../../tests/unit/evaluation/test_matched_setup_baseline_cli.py#L554)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    index = pd.date_range("2025-01-02 15:00", periods=3, freq="min", tz="UTC")
    bars = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=index)
    features = pd.DataFrame({"synthetic_feature": [0.0, 0.5, 1.0]}, index=index)
    tickbook = SimpleNamespace(content_sha256=lambda: "synthetic-tickbook-hash")
    action_schema = TradeSetupActionSchema(
        names=("trade_setup", "risk"),
        has_sl_mode=False,
        has_tp_mode=False,
        has_multi_tp=False,
        has_simplex=False,
    )
    construction: dict[str, Any] = {}

    class SyntheticEnvironment:
        def __init__(
            self,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupCandidate`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** One stable policy choice: idea, setup timeframe, direction, or no-trade.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupCandidate` · **Source:** [decisioning/trade_setup.py:170](../../../../decisioning/trade_setup.py#L170)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `_catalog`](../../../../decisioning/trade_setup.py#L557)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _catalog() -> tuple[TradeSetupCandidate, ...]:
    candidates = [TradeSetupCandidate(NO_TRADE_ID, None, None, 0)]
    for direction in TRADE_SETUP_DIRECTIONS:
        for idea in TRADE_SETUP_IDEAS:
            for timeframe in TRADE_SETUP_TIMEFRAMES:
                candidates.append(TradeSetupCandidate(len(candidates), idea, timeframe, direction))
    return tuple(candidates)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupExecutionChoice`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Decoded market/limit choice and its conditional limit controls.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupExecutionChoice` · **Source:** [decisioning/trade_setup.py:196](../../../../decisioning/trade_setup.py#L196)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `decode_trade_setup_execution_choice`](../../../../decisioning/trade_setup.py#L444)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    order_type = "market" if values[indices["entry_execution"]] < 0.0 else "limit"
    unit_offset = 0.5 * (values[indices["limit_offset_atr"]] + 1.0)
    unit_ttl = 0.5 * (values[indices["limit_ttl_bars"]] + 1.0)
    max_ttl = int(max_limit_ttl_bars)
    ttl_bars = 1 + min(int(unit_ttl * max_ttl), max_ttl - 1)
    return TradeSetupExecutionChoice(
        order_type=order_type,
        limit_offset_atr=unit_offset * float(max_limit_offset_atr),
        ttl_bars=ttl_bars,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupGeometryChoice`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Decoded stop/target geometry and position-management coordinates.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupGeometryChoice` · **Source:** [decisioning/trade_setup.py:211](../../../../decisioning/trade_setup.py#L211)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_geometry_event_record_preserves_explicit_modes_and_coordinates`](../../../../tests/unit/simulation/test_backtest_execution_contracts.py#L76)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_geometry_event_record_preserves_explicit_modes_and_coordinates() -> None:
    from decisioning.trade_setup import TradeSetupGeometryChoice

    choice = TradeSetupGeometryChoice(
        stop_anchor_fraction=0.25,
        target_fraction=0.75,
        target_selections=(0.2, 0.3, 0.5),
        simplex_logits=(0.1, -0.1),
        exit_mode="ema_21",
        sl_mode="trailing",
        sl_mode_explicit=True,
        has_sl_mode=True,
        tp_mode="breakeven",
        tp_mode_explicit=True,
        has_tp_mode=True,
    )

    assert _geometry_action_record(None) is None
    assert _geometry_action_record(choice) == {
        "stop_anchor_fraction": 0.25,
        "target_fraction": 0.75,
# … caller assertions omitted …
```

2. [production caller: `decode_trade_setup_geometry_choice`](../../../../decisioning/trade_setup.py#L536)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            to_unit(indices["tp_mode"]), default_tp_mode, tp_mode_defer_threshold
        )
        if schema.has_tp_mode
        else (default_tp_mode, False)
    )
    return TradeSetupGeometryChoice(
        stop_anchor_fraction=float(stop_fraction),
        target_fraction=float(target_fraction),
        target_selections=target_selections,
        simplex_logits=simplex_logits,
        exit_mode=exit_mode,
        sl_mode=sl_mode,
        sl_mode_explicit=sl_mode_explicit,
        has_sl_mode=schema.has_sl_mode,
        tp_mode=tp_mode,
        tp_mode_explicit=tp_mode_explicit,
        has_tp_mode=schema.has_tp_mode,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `build_trade_setup_action_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Create the versioned action layout for primary trade-setup selection.

**Exact API:** {py:obj}`decisioning.trade_setup.build_trade_setup_action_schema` · **Source:** [decisioning/trade_setup.py:343](../../../../decisioning/trade_setup.py#L343)

**Inputs and outputs:**

- **Args:**

  ```text
  has_sl_mode: Include a stop-mode coordinate.
  has_tp_mode: Include a target-mode coordinate.
  has_multi_tp: Include three target-selection coordinates.
  has_simplex: Include simplex coordinates ``z1`` and ``z2``.
  has_entry_execution: Whether the policy chooses market or limit entry.
  ```

- **Returns:**

  ```text
  Schema whose first coordinate is ``trade_setup`` and last is ``exit``;
  the entry-execution layout uses its own version.
  ```

- **Raises:**

  ```text
  ValueError: If ``has_simplex`` is set without ``has_multi_tp``.
  ```

**Observed usage:**

1. [test fixture: `test_action_selected_partial_tp_uses_first_source_tick_and_reconciles_ledger`](../../../../tests/integration/backtest/test_action_driven_partial_tp_tick_ledger.py#L79)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    candidate_id = trade_setup_candidate_id("fvg_retest", "M1", 1)
    features.loc[index[1:], "entry_idea_fvg_retest_M1_long"] = 1.0
    features.loc[index[1:], "fvg_bull_active"] = 1.0
    features.loc[index[1:], "fvg_bull_retest_confirmed_at_time_ns"] = index[1].value
    features.loc[index[1:], "fvg_bull_retest_origin_time_ns"] = index[0].value
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_multi_tp=True)
    market_action, no_trade_action = _actions(schema, candidate_id)

    entry_tick = index[2] + pd.Timedelta(milliseconds=1)
    first_tp_crossing = index[2] + pd.Timedelta(seconds=20)
    terminal_tick = index[-1] + pd.Timedelta(minutes=1, milliseconds=2)
# … caller assertions omitted …
```

2. [test fixture: `_backtest_inputs`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L119)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    candidate_id = trade_setup_candidate_id("fvg_retest", "M1", 1)
    features.loc[index[1:], "entry_idea_fvg_retest_M1_long"] = 1.0
    features.loc[index[1:], "fvg_bull_active"] = 1.0
    features.loc[index[1:], "fvg_bull_retest_confirmed_at_time_ns"] = index[1].value
    features.loc[index[1:], "fvg_bull_retest_origin_time_ns"] = index[0].value
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
    choice = _action(schema, candidate_id=candidate_id, limit=True)
    return (
        bars,
        features,
        TickBook(np.array([], dtype=np.int64), np.array([]), np.array([])),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `candidate_geometry_observation_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Describe the versioned fixed-width candidate geometry observations.

**Exact API:** {py:obj}`decisioning.trade_setup.candidate_geometry_observation_schema` · **Source:** [decisioning/trade_setup.py:115](../../../../decisioning/trade_setup.py#L115)

**Inputs and outputs:**

- **Args:**

  ```text
  candidate_timeframes: Timeframes that contribute eligible setup candidates.
  completed_htf_history_enabled: Whether completed HTF history is part of the policy input.
  ```

- **Returns:**

  ```text
  Schema fields for candidate IDs, features, eligibility mask, and entry
  types. Only candidates whose setup timeframe is listed are eligible.
  ```

**Observed usage:**

1. [test fixture: `test_candidate_geometry_observation_schema_versions_fixed_slot_contract`](../../../../tests/unit/decisioning/test_candidate_geometry_contract.py#L42)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_candidate_geometry_observation_schema_versions_fixed_slot_contract() -> None:
    schema = candidate_geometry_observation_schema()
    assert schema["candidate_count"] == 217
    assert schema["feature_names"] == list(CANDIDATE_GEOMETRY_FEATURE_NAMES)
    assert schema["no_trade_slot"] == 0
    assert schema["candidate_ids_key"] == "candidate_ids"
    assert schema["candidate_features_key"] == "candidate_features"
    assert schema["candidate_mask_key"] == "candidate_mask"
```

2. [test fixture: `test_candidate_geometry_observation_schema_round_trip_and_mismatch`](../../../../tests/unit/decisioning/test_candidate_geometry_schema_validation.py#L12)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_candidate_geometry_observation_schema_round_trip_and_mismatch() -> None:
    expected = candidate_geometry_observation_schema()
    validate_candidate_geometry_observation_schema(expected, expected)

    mutated = dict(expected)
    candidate_count = expected["candidate_count"]
    assert isinstance(candidate_count, int)
    mutated["candidate_count"] = candidate_count - 1
    with pytest.raises(ValueError, match="candidate geometry observation schema"):
        validate_candidate_geometry_observation_schema(mutated, expected)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `candidate_geometry_slot`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Return the stable candidate slot for a setup and entry type.

**Exact API:** {py:obj}`decisioning.trade_setup.candidate_geometry_slot` · **Source:** [decisioning/trade_setup.py:53](../../../../decisioning/trade_setup.py#L53)

**Inputs and outputs:**

- **Args:**

  ```text
  candidate_id: Nonzero executable setup identifier.
  entry_type: Entry hypothesis, either ``market`` or ``limit``.
  ```

- **Returns:**

  ```text
  Stable action slot for the setup and entry-type pair.
  ```

- **Raises:**

  ```text
  ValueError: If ``candidate_id`` is not an integer in the executable
      range ``[1, TRADE_SETUP_CATEGORY_COUNT)`` or ``entry_type`` is unsupported.
  ```

**Observed usage:**

1. [test fixture: `_catalog_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L795)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "box_tape": [
            [float(v), trade_setup_id_from_box(float(v))]
            for v in np.random.default_rng([SEED, 3]).uniform(-1.0, 1.0, 200)
        ]
        + [[1.0, trade_setup_id_from_box(1.0)], [-1.0, trade_setup_id_from_box(-1.0)]],
        "slot_check": [candidate_geometry_slot(1, "market"), candidate_geometry_slot(1, "limit")],
    }
```

2. [test fixture: `_replay_enabled_geometry`](../../../../tests/integration/parity/test_semantic_oracle_env_scenarios.py#L269)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        mask = build_candidate_geometry_observation(env)["candidate_mask"]
    true_indices = [int(i) for i in np.flatnonzero(mask)]
    if "mask_true_indices" in expect:
        assert true_indices == expect["mask_true_indices"], f"{sid}: {true_indices}"
    if "candidate_market_slot_eligible" in expect:
        slot = candidate_geometry_slot(SECOND_DAY_CANDIDATE, "market")
        assert bool(mask[slot]), f"{sid}: market slot {slot} not eligible"
        assert bool(mask[0]), f"{sid}: no-trade slot must always be eligible"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `candidate_geometry_slot_count`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Return the fixed slot count including no-trade and entry hypotheses.

**Exact API:** {py:obj}`decisioning.trade_setup.candidate_geometry_slot_count` · **Source:** [decisioning/trade_setup.py:84](../../../../decisioning/trade_setup.py#L84)

**Inputs and outputs:**

- **Returns:**

  ```text
  Total action slots across no-trade and all setup-entry combinations.
  ```

**Observed usage:**

1. [test fixture: `_catalog_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L773)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _catalog_entries() -> dict[str, Any]:
    slots = []
    for slot in range(candidate_geometry_slot_count()):
        setup_id, entry = candidate_geometry_slot_semantics(slot)
        slots.append([setup_id, entry])
    return {
        "category_count": TRADE_SETUP_CATEGORY_COUNT,
        "slot_count": candidate_geometry_slot_count(),
# … caller assertions omitted …
```

2. [test fixture: `_replay`](../../../../tests/integration/parity/test_semantic_oracle_env_scenarios.py#L394)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        if sid == "G2-disabled-ignores-setup-ids":
            disabled._trade_setup_candidate_ids = [1, 2]
        assert _mask_indices(disabled) == expect["mask_true_indices"]
        if "width" in expect:
            width = build_candidate_geometry_observation(disabled)["candidate_mask"].shape[0]
            assert width == candidate_geometry_slot_count()
        return
    raise AssertionError(f"no replay for scenario {sid!r}")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `candidate_geometry_slot_semantics`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Decode a nonzero candidate slot to its setup ID and entry type.

**Exact API:** {py:obj}`decisioning.trade_setup.candidate_geometry_slot_semantics` · **Source:** [decisioning/trade_setup.py:94](../../../../decisioning/trade_setup.py#L94)

**Inputs and outputs:**

- **Args:**

  ```text
  slot: Candidate-geometry action slot to decode.
  ```

- **Returns:**

  ```text
  Setup identifier and entry type; slot zero maps to ``(NO_TRADE_ID, "market")``.
  ```

- **Raises:**

  ```text
  ValueError: If ``slot`` is not an integer within the slot count.
  ```

**Observed usage:**

1. [test fixture: `_catalog_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L774)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _catalog_entries() -> dict[str, Any]:
    slots = []
    for slot in range(candidate_geometry_slot_count()):
        setup_id, entry = candidate_geometry_slot_semantics(slot)
        slots.append([setup_id, entry])
    return {
        "category_count": TRADE_SETUP_CATEGORY_COUNT,
        "slot_count": candidate_geometry_slot_count(),
        "no_trade_id": NO_TRADE_ID,
# … caller assertions omitted …
```

2. [test fixture: `test_candidate_geometry_slots_round_trip_the_full_setup_entry_pair`](../../../../tests/unit/decisioning/test_candidate_geometry_contract.py#L17)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_candidate_geometry_slots_round_trip_the_full_setup_entry_pair() -> None:
    assert candidate_geometry_slot_count() == 217
    assert candidate_geometry_slot_semantics(0) == (0, "market")
    for candidate_id in range(1, 109):
        for entry_type in CANDIDATE_GEOMETRY_ENTRY_TYPES:
            slot = candidate_geometry_slot(candidate_id, entry_type)
            assert candidate_geometry_slot_semantics(slot) == (candidate_id, entry_type)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `decode_trade_setup_execution_choice`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Decode policy coordinates into an order type, ATR offset, and TTL.

**Exact API:** {py:obj}`decisioning.trade_setup.decode_trade_setup_execution_choice` · **Source:** [decisioning/trade_setup.py:395](../../../../decisioning/trade_setup.py#L395)

**Inputs and outputs:**

- **Args:**

  ```text
  action: Policy action coordinates in schema order.
  schema: Action schema that defines coordinate positions and width.
  max_limit_offset_atr: Largest available limit offset in ATR units.
  max_limit_ttl_bars: Largest allowed order lifetime in M1 bars.
  ```

- **Returns:**

  ```text
  Chosen order type, ATR offset, and integer TTL. A raw
  ``entry_execution`` value below zero selects market; zero or above
  selects limit.
  ```

- **Raises:**

  ```text
  ValueError: If the schema has no entry-execution coordinates, either
      maximum is invalid, the action width differs from the schema, or an
      action value is non-finite or outside ``[-1, 1]``.
  ```

**Observed usage:**

1. [test fixture: `_strict_trade_setup_tape`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L584)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
        for _ in range(4):
            values = [float(v) for v in rng.uniform(-1.0, 1.0, schema.width)]
            entry = None
            if flags["has_entry_execution"]:
                choice = decode_trade_setup_execution_choice(
                    values, schema, max_limit_offset_atr=2.0, max_limit_ttl_bars=5
                )
                entry = {
                    "order_type": choice.order_type,
                    "limit_offset_atr": choice.limit_offset_atr,
                    "ttl_bars": choice.ttl_bars,
                }
# … caller assertions omitted …
```

2. [test fixture: `test_entry_execution_action_decodes_market_and_conditional_limit_controls`](../../../../tests/unit/decisioning/test_trade_setup_contract.py#L108)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    indices = schema.indices
    action[indices["entry_execution"]] = -0.01
    action[indices["limit_offset_atr"]] = 1.0
    action[indices["limit_ttl_bars"]] = -1.0

    market = decode_trade_setup_execution_choice(
        action,
        schema,
        max_limit_offset_atr=1.5,
        max_limit_ttl_bars=60,
    )

    assert market.order_type == "market"
    assert market.limit_offset_atr == pytest.approx(1.5)
    assert market.ttl_bars == 1

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `decode_trade_setup_geometry_choice`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Decode the setup action's stop, target, and exit coordinates.

**Exact API:** {py:obj}`decisioning.trade_setup.decode_trade_setup_geometry_choice` · **Source:** [decisioning/trade_setup.py:451](../../../../decisioning/trade_setup.py#L451)

**Inputs and outputs:**

- **Args:**

  ```text
  action: Policy action coordinates in schema order.
  schema: Action schema that defines coordinate positions and features.
  allow_ema_exit: Whether the policy can select EMA-based exits.
  default_sl_mode: Stop mode used when the policy defers its choice.
  default_tp_mode: Target mode used when the policy defers its choice.
  sl_mode_defer_threshold: Center-band width that defers the stop-mode choice.
  tp_mode_defer_threshold: Center-band width that defers the target-mode choice.
  ```

- **Returns:**

  ```text
  Decoded stop, target, exit, and management-mode settings. A mode is
  explicit only when its coordinate lies at least the defer threshold
  from the center; the exit coordinate selects ``ema_21`` at or above
  the midpoint when EMA exits are allowed.
  ```

- **Raises:**

  ```text
  ValueError: If the action width differs from the schema, or a value is
      non-finite or outside ``[-1, 1]``.
  ```

**Observed usage:**

1. [test fixture: `_strict_trade_setup_tape`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L592)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                entry = {
                    "order_type": choice.order_type,
                    "limit_offset_atr": choice.limit_offset_atr,
                    "ttl_bars": choice.ttl_bars,
                }
            geometry = decode_trade_setup_geometry_choice(
                values,
                schema,
                allow_ema_exit=True,
                default_sl_mode="fixed",
                default_tp_mode="fixed",
            )
            tape.append(
                {
                    "flags": flags,
                    "values": values,
                    "entry": entry,
# … caller assertions omitted …
```

2. [test fixture: `test_setup_geometry_decoder_maps_stop_target_and_exit_coordinates`](../../../../tests/unit/decisioning/test_trade_setup_contract.py#L196)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    action = [0.0] * schema.width
    action[schema.indices["stop"]] = -0.5
    action[schema.indices["target"]] = 0.6
    action[schema.indices["exit"]] = -0.6

    choice = decode_trade_setup_geometry_choice(action, schema)

    assert choice.stop_anchor_fraction == pytest.approx(0.5)
    assert choice.target_fraction == pytest.approx(0.8)
    assert choice.target_selections is None
    assert choice.simplex_logits is None
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `trade_setup_candidate`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Return a setup entry by ID, rejecting unknown IDs.

**Exact API:** {py:obj}`decisioning.trade_setup.trade_setup_candidate` · **Source:** [decisioning/trade_setup.py:572](../../../../decisioning/trade_setup.py#L572)

**Inputs and outputs:**

- **Args:**

  ```text
  candidate_id: Catalog ID; must be a non-bool integer.
  ```

- **Returns:**

  ```text
  The catalog entry for ``candidate_id``.
  ```

- **Raises:**

  ```text
  TypeError: If ``candidate_id`` is not an integer.
  ValueError: If it is outside the catalog.
  ```

**Observed usage:**

1. [test fixture: `test_strategy_order_uses_setup_floor_for_stops_and_all_timeframes_for_targets`](../../../../tests/integration/backtest/test_entry_levels.py#L333)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        last_swing_high=107.5,
        M3_last_swing_high=108.0,
        M5_last_swing_high=109.0,
        H1_last_swing_high=110.0,
    )
    trade_setup = trade_setup_candidate(trade_setup_candidate_id("fvg_retest", "M5", 1))
    geometry = place_strategy_order(
        _Menu(),
        direction=1,
        entry_price=100.0,
        feat_row=row,
# … caller assertions omitted …
```

2. [test fixture: `test_standard_deviation_trade_setup_uses_its_own_timeframe_level_one_stop`](../../../../tests/integration/backtest/test_entry_levels.py#L371)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        M5_last_swing_low=94.0,
        H1_last_swing_low=90.0,
        M5_last_swing_high=105.0,
        H1_last_swing_high=108.0,
    )
    trade_setup = trade_setup_candidate(trade_setup_candidate_id("standard_deviation", "M5", 1))
    geometry = place_strategy_order(
        _Menu(),
        direction=1,
        entry_price=100.0,
        feat_row=row,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `trade_setup_candidate_id`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Resolve an exact idea/timeframe/direction tuple to its stable ID.

**Exact API:** {py:obj}`decisioning.trade_setup.trade_setup_candidate_id` · **Source:** [decisioning/trade_setup.py:592](../../../../decisioning/trade_setup.py#L592)

**Inputs and outputs:**

- **Args:**

  ```text
  idea: Entry idea name from ``TRADE_SETUP_IDEAS``.
  setup_timeframe: Setup timeframe; case-insensitive.
  direction: Signed trade direction: 1 for long and -1 for short.
  ```

- **Returns:**

  ```text
  The stable catalog ID.
  ```

- **Raises:**

  ```text
  ValueError: If the combination is not in the catalog.
  ```

**Observed usage:**

1. [test fixture: `test_action_selected_partial_tp_uses_first_source_tick_and_reconciles_ledger`](../../../../tests/integration/backtest/test_action_driven_partial_tp_tick_ledger.py#L74)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    features["atr_5"] = 1.0
    features["last_swing_low"] = 19_990.0
    features["last_swing_high"] = 20_012.0
    features["asian_high"] = 20_014.0
    features["london_high"] = 20_016.0
    candidate_id = trade_setup_candidate_id("fvg_retest", "M1", 1)
    features.loc[index[1:], "entry_idea_fvg_retest_M1_long"] = 1.0
    features.loc[index[1:], "fvg_bull_active"] = 1.0
    features.loc[index[1:], "fvg_bull_retest_confirmed_at_time_ns"] = index[1].value
    features.loc[index[1:], "fvg_bull_retest_origin_time_ns"] = index[0].value
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_multi_tp=True)
# … caller assertions omitted …
```

2. [test fixture: `_backtest_inputs`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L114)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        0.0,
        index=index,
        columns=[name for _, name in trade_setup_candidate_feature_columns()],
    )
    features["atr_5"] = 1.0
    candidate_id = trade_setup_candidate_id("fvg_retest", "M1", 1)
    features.loc[index[1:], "entry_idea_fvg_retest_M1_long"] = 1.0
    features.loc[index[1:], "fvg_bull_active"] = 1.0
    features.loc[index[1:], "fvg_bull_retest_confirmed_at_time_ns"] = index[1].value
    features.loc[index[1:], "fvg_bull_retest_origin_time_ns"] = index[0].value
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `trade_setup_center`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Encode an ID at the center of its equal-width Box interval.

**Exact API:** {py:obj}`decisioning.trade_setup.trade_setup_center` · **Source:** [decisioning/trade_setup.py:614](../../../../decisioning/trade_setup.py#L614)

**Inputs and outputs:**

- **Args:**

  ```text
  candidate_id: Catalog ID.
  ```

- **Returns:**

  ```text
  ``2 * (id + 0.5) / count - 1``, the interval center in ``[-1, 1]``.
  ```

- **Raises:**

  ```text
  TypeError: If ``candidate_id`` is not an integer.
  ValueError: If it is outside the catalog.
  ```

**Observed usage:**

1. [test fixture: `_actions`](../../../../tests/integration/backtest/test_action_driven_partial_tp_tick_ledger.py#L33)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _actions(schema: Any, candidate_id: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    action = np.zeros(schema.width, dtype=np.float32)
    action[schema.indices["trade_setup"]] = trade_setup_center(candidate_id)
    action[schema.indices["stop"]] = -0.4
    action[schema.indices["risk"]] = -1.0
    action[schema.indices["tp1_sel"]] = -1.0
    action[schema.indices["tp2_sel"]] = -0.3
    action[schema.indices["tp3_sel"]] = 1.0
    if "sl_mode" in schema.indices:
        action[schema.indices["sl_mode"]] = -1.0
    action[schema.indices["exit"]] = -1.0
    no_trade = np.zeros(schema.width, dtype=np.float32)
    no_trade[schema.indices["trade_setup"]] = trade_setup_center(NO_TRADE_ID)
    return action, no_trade
```

2. [test fixture: `_action`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L76)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    candidate_id: int,
    limit: bool,
) -> Array:
    values = np.zeros(schema.width, dtype=np.float32)
    indices = schema.indices
    values[indices["trade_setup"]] = trade_setup_center(candidate_id)
    values[indices["entry_execution"]] = 1.0 if limit else -1.0
    values[indices["limit_offset_atr"]] = -1.0  # at the causal decision close
    values[indices["limit_ttl_bars"]] = -1.0  # one bar
    values[indices["stop"]] = -0.4
    values[indices["target"]] = 0.8
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `trade_setup_id_from_box`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Decode a finite normalized Box value to its stable category.

**Exact API:** {py:obj}`decisioning.trade_setup.trade_setup_id_from_box` · **Source:** [decisioning/trade_setup.py:631](../../../../decisioning/trade_setup.py#L631)

**Inputs and outputs:**

- **Args:**

  ```text
  value: Box coordinate in ``[-1, 1]``.
  ```

- **Returns:**

  ```text
  Category ID from splitting ``[-1, 1]`` into equal-width intervals; the
  upper edge maps to the last category.
  ```

- **Raises:**

  ```text
  ValueError: If ``value`` is non-finite or outside ``[-1, 1]``.
  ```

**Observed usage:**

1. [test fixture: `test_random_setup_baseline_uses_shared_rollout_decision_trace`](../../../../tests/integration/evaluation/test_random_eligible_setup_rollout.py#L128)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert decisions["selected_timeframe"].eq("M5").all()
    assert decisions["selected_direction"].eq(1).all()
    assert decisions["action_trade_setup"].notna().all()
    assert decisions.apply(
        lambda row: (
            trade_setup_id_from_box(float(row["action_trade_setup"]))
            == int(row["trade_setup_candidate_id"])
        ),
        axis=1,
    ).all()

# … caller assertions omitted …
```

2. [test fixture: `_catalog_entries`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L791)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "candidate_feature_columns": [[cid, name] for cid, name in _candidate_columns()],
        "centers": [trade_setup_center(i) for i in range(TRADE_SETUP_CATEGORY_COUNT)],
        "slot_semantics": slots,
        "entry_types": list(CANDIDATE_GEOMETRY_ENTRY_TYPES),
        "box_tape": [
            [float(v), trade_setup_id_from_box(float(v))]
            for v in np.random.default_rng([SEED, 3]).uniform(-1.0, 1.0, 200)
        ]
        + [[1.0, trade_setup_id_from_box(1.0)], [-1.0, trade_setup_id_from_box(-1.0)]],
        "slot_check": [candidate_geometry_slot(1, "market"), candidate_geometry_slot(1, "limit")],
    }
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `trade_setup_observation_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Describe the canonical eligibility mask recorded by new checkpoints.

**Exact API:** {py:obj}`decisioning.trade_setup.trade_setup_observation_schema` · **Source:** [decisioning/trade_setup.py:653](../../../../decisioning/trade_setup.py#L653)

**Inputs and outputs:**

- **Args:**

  ```text
  candidate_timeframes: Timeframes that contribute eligible setup candidates.
  completed_htf_history_enabled: Whether completed HTF history is part of the policy input.
  ```

- **Returns:**

  ```text
  Schema fields for the eligible candidate IDs and the mask semantics;
  no-trade is always eligible.
  ```

**Observed usage:**

1. [test fixture: `test_action_and_observation_schemas_use_canonical_coordinates`](../../../../tests/unit/decisioning/test_trade_setup_contract.py#L66)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "exit",
    )
    assert action_schema.indices["trade_setup"] == 0
    assert action_schema.to_dict()["kind"] == "trade_setup_overlay"
    assert action_schema.to_dict()["has_trade_setup"] is True
    assert trade_setup_observation_schema()["mask_key"] == "trade_setup_mask"
```

2. [test fixture: `__init__`](../../../../tests/unit/learning/test_candidate_geometry_agent.py#L65)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
        self.action_space = spaces.Box(-1.0, 1.0, (self.action_schema.width,), dtype=np.float32)
        self.trade_setup_actions = True
        self.candidate_geometry_actions = True
        self.strategy_actions = True
        self.trade_setup_observation_schema = trade_setup_observation_schema()
        self.candidate_geometry_observation_schema = candidate_geometry_observation_schema()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `validate_candidate_geometry_observation_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Reject checkpoints whose price-aware candidate tensor semantics differ.

**Exact API:** {py:obj}`decisioning.trade_setup.validate_candidate_geometry_observation_schema` · **Source:** [decisioning/trade_setup.py:703](../../../../decisioning/trade_setup.py#L703)

**Inputs and outputs:**

- **Args:**

  ```text
  actual_schema: Candidate-geometry schema recorded on the checkpoint.
  expected_schema: Candidate-geometry schema required by the configured environment.
  ```

- **Raises:**

  ```text
  ValueError: If the two schemas are not equal.
  ```

**Observed usage:**

1. [test fixture: `test_candidate_geometry_observation_schema_round_trip_and_mismatch`](../../../../tests/unit/decisioning/test_candidate_geometry_schema_validation.py#L13)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_candidate_geometry_observation_schema_round_trip_and_mismatch() -> None:
    expected = candidate_geometry_observation_schema()
    validate_candidate_geometry_observation_schema(expected, expected)

    mutated = dict(expected)
    candidate_count = expected["candidate_count"]
    assert isinstance(candidate_count, int)
    mutated["candidate_count"] = candidate_count - 1
    with pytest.raises(ValueError, match="candidate geometry observation schema"):
        validate_candidate_geometry_observation_schema(mutated, expected)
```

2. [test fixture: `test_candidate_geometry_schema_is_absent_for_non_price_aware_checkpoint`](../../../../tests/unit/decisioning/test_candidate_geometry_schema_validation.py#L24)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_candidate_geometry_schema_is_absent_for_non_price_aware_checkpoint() -> None:
    validate_candidate_geometry_observation_schema(None, None)
    with pytest.raises(ValueError, match="candidate geometry observation schema"):
        validate_candidate_geometry_observation_schema(
            None, candidate_geometry_observation_schema()
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `validate_trade_setup_observation_schema`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Reject checkpoints whose setup eligibility semantics differ from config.

**Exact API:** {py:obj}`decisioning.trade_setup.validate_trade_setup_observation_schema` · **Source:** [decisioning/trade_setup.py:685](../../../../decisioning/trade_setup.py#L685)

**Inputs and outputs:**

- **Args:**

  ```text
  actual_schema: Schema recorded on the checkpoint.
  expected_schema: Schema required by the configured environment.
  ```

- **Raises:**

  ```text
  ValueError: If the two schemas are not equal.
  ```

**Observed usage:**

1. [test fixture: `test_trade_setup_observation_schema_is_checkpoint_checked`](../../../../tests/unit/models/test_trade_setup_observation_schema.py#L21)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trade_setup_observation_schema_is_checkpoint_checked() -> None:
    expected = trade_setup_observation_schema()
    model = SimpleNamespace(_trade_setup_observation_schema=expected)
    validate_trade_setup_observation_schema(model._trade_setup_observation_schema, expected)
    validate_trade_setup_observation_schema(None, None)

    with pytest.raises(ValueError, match="trade setup observation schema"):
        validate_trade_setup_observation_schema(None, expected)
    with pytest.raises(ValueError, match="trade setup observation schema"):
        validate_trade_setup_observation_schema(model._trade_setup_observation_schema, None)
```

2. [test fixture: `test_candidate_masks_are_history_independent_and_timeframe_scoped`](../../../../tests/unit/simulation/test_environment/test_trade_setup_observation.py#L179)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        == c_env.trade_setup_observation_schema["eligible_candidate_ids"]
    )
    assert not b_env.trade_setup_observation_schema["completed_htf_history_enabled"]
    assert c_env.trade_setup_observation_schema["completed_htf_history_enabled"]
    with pytest.raises(ValueError, match="schema differs"):
        validate_trade_setup_observation_schema(
            b_env.trade_setup_observation_schema, c_env.trade_setup_observation_schema
        )

    b_env._obs_features_arr[:] = 0.0
    np.testing.assert_array_equal(b_env._trade_setup_mask_for_step(), b_mask)

    a_env = TradingEnv(**{**common, "trade_setup_candidate_timeframes": ("M1",), "mtf": False})
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupActionSchema.indices`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Map each action-coordinate name to its ordered index.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupActionSchema.indices` · **Source:** [decisioning/trade_setup.py:273](../../../../decisioning/trade_setup.py#L273)

**Inputs and outputs:**

- **Returns:**

  ```text
  Coordinate name mapped to its index. With multi-TP, ``target`` is
  an alias for ``tp1_sel``.
  ```

**Observed usage:**

1. [test fixture: `_actions`](../../../../tests/integration/backtest/test_action_driven_partial_tp_tick_ledger.py#L33)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _actions(schema: Any, candidate_id: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    action = np.zeros(schema.width, dtype=np.float32)
    action[schema.indices["trade_setup"]] = trade_setup_center(candidate_id)
    action[schema.indices["stop"]] = -0.4
    action[schema.indices["risk"]] = -1.0
    action[schema.indices["tp1_sel"]] = -1.0
    action[schema.indices["tp2_sel"]] = -0.3
    action[schema.indices["tp3_sel"]] = 1.0
    if "sl_mode" in schema.indices:
        action[schema.indices["sl_mode"]] = -1.0
    action[schema.indices["exit"]] = -1.0
    no_trade = np.zeros(schema.width, dtype=np.float32)
    no_trade[schema.indices["trade_setup"]] = trade_setup_center(NO_TRADE_ID)
    return action, no_trade
```

2. [test fixture: `_action`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L75)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    *,
    candidate_id: int,
    limit: bool,
) -> Array:
    values = np.zeros(schema.width, dtype=np.float32)
    indices = schema.indices
    values[indices["trade_setup"]] = trade_setup_center(candidate_id)
    values[indices["entry_execution"]] = 1.0 if limit else -1.0
    values[indices["limit_offset_atr"]] = -1.0  # at the causal decision close
    values[indices["limit_ttl_bars"]] = -1.0  # one bar
    values[indices["stop"]] = -0.4
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupActionSchema.key`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Return the canonical key for the configured coordinate flags.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupActionSchema.key` · **Source:** [decisioning/trade_setup.py:286](../../../../decisioning/trade_setup.py#L286)

**Inputs and outputs:**

- **Returns:**

  ```text
  ``"trade_setup:"`` followed by the coordinate names joined with ``_``.
  ```

**Observed usage:**

1. [test fixture: `test_versioned_provider_action_keeps_one_contract_through_env_and_backtest`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L211)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        np.asarray([19_999.5]),
        np.asarray([19_999.75]),
    )
    action_schema_ref = ActionSchemaRef(
        version=schema.version,
        key=schema.key,
        coordinates=schema.names,
        kind="continuous",
    )
    checkpoint = SimpleNamespace(
        action_space=spaces.Box(-1.0, 1.0, (schema.width,), dtype=np.float32),
# … caller assertions omitted …
```

2. [test fixture: `_overlay_tape`](../../../../tests/integration/parity/test_native_decisioning_fixture.py#L465)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    return {
        "flags": flags,
        "allow_ema_exit": allow_ema,
        "schema": {
            "version": expected_schema.version,
            "key": expected_schema.key,
            "width": expected_schema.width,
            "names": list(expected_schema.names),
        },
        "params": _overlay_params(env, flags),
        "cases": cases,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupActionSchema.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Return the versioned action contract as JSON-compatible data.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupActionSchema.to_dict` · **Source:** [decisioning/trade_setup.py:294](../../../../decisioning/trade_setup.py#L294)

**Inputs and outputs:**

- **Returns:**

  ```text
  JSON-safe mapping with kind, version, key, width, coordinate
  names, categorical and conditional coordinates, feature flags, and
  the entry-execution semantics (``None`` when not enabled).
  ```

**Observed usage:**

1. [test fixture: `test_versioned_provider_action_keeps_one_contract_through_env_and_backtest`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L220)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    checkpoint = SimpleNamespace(
        action_space=spaces.Box(-1.0, 1.0, (schema.width,), dtype=np.float32),
        policy=SimpleNamespace(),
        _action_schema_version=schema.version,
        _action_layout_key=schema.key,
        _action_schema=schema.to_dict(),
        predict=lambda _observation, *, deterministic: (limit_action, None),
    )
    validate_model_action_schema(checkpoint, schema)
    assert checkpoint._action_schema == schema.to_dict() | {"checkpoint_metadata": "versioned"}
    provider = SB3DecisionProvider(checkpoint, input_schema_version="trade-setup-observation-v2")
# … caller assertions omitted …
```

2. [test fixture: `test_matched_runner_accepts_deterministic_structure_rule_without_checkpoint`](../../../../tests/integration/evaluation/test_matched_setup_baselines.py#L327)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    result = outputs["priority_fvg"]
    expected_candidate = trade_setup_candidate_id("fvg_retest", "M5", 1)

    assert result["policy_metadata"]["policy_source"] == "deterministic_rule"
    assert result["policy_metadata"]["policy_id"] == "structure_priority_setup_v1"
    assert result["policy_metadata"]["action_schema"] == schema.to_dict()
    assert result["policy_metadata"]["risk_sizing"]["policy_risk_coordinate_is_constant"] is True
    assert set(result["decisions"]["trade_setup_candidate_id"]) == {expected_candidate}

    bundle_path = write_matched_setup_baseline_bundle(
        outputs,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupActionSchema.width`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Return the number of action coordinates.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupActionSchema.width` · **Source:** [decisioning/trade_setup.py:264](../../../../decisioning/trade_setup.py#L264)

**Inputs and outputs:**

- **Returns:**

  ```text
  ``len(names)``.
  ```

**Observed usage:**

1. [test fixture: `_actions`](../../../../tests/integration/backtest/test_action_driven_partial_tp_tick_ledger.py#L32)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _actions(schema: Any, candidate_id: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    action = np.zeros(schema.width, dtype=np.float32)
    action[schema.indices["trade_setup"]] = trade_setup_center(candidate_id)
    action[schema.indices["stop"]] = -0.4
    action[schema.indices["risk"]] = -1.0
    action[schema.indices["tp1_sel"]] = -1.0
    action[schema.indices["tp2_sel"]] = -0.3
    action[schema.indices["tp3_sel"]] = 1.0
    if "sl_mode" in schema.indices:
        action[schema.indices["sl_mode"]] = -1.0
    action[schema.indices["exit"]] = -1.0
    no_trade = np.zeros(schema.width, dtype=np.float32)
    no_trade[schema.indices["trade_setup"]] = trade_setup_center(NO_TRADE_ID)
    return action, no_trade
```

2. [test fixture: `_action`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L74)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    schema: TradeSetupActionSchema,
    *,
    candidate_id: int,
    limit: bool,
) -> Array:
    values = np.zeros(schema.width, dtype=np.float32)
    indices = schema.indices
    values[indices["trade_setup"]] = trade_setup_center(candidate_id)
    values[indices["entry_execution"]] = 1.0 if limit else -1.0
    values[indices["limit_offset_atr"]] = -1.0  # at the causal decision close
    values[indices["limit_ttl_bars"]] = -1.0  # one bar
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TradeSetupCandidate.is_no_trade`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.trade_setup`

**Purpose:** Return whether this candidate represents the no-trade choice.

**Exact API:** {py:obj}`decisioning.trade_setup.TradeSetupCandidate.is_no_trade` · **Source:** [decisioning/trade_setup.py:186](../../../../decisioning/trade_setup.py#L186)

**Inputs and outputs:**

- **Returns:**

  ```text
  True when ``candidate_id`` equals ``NO_TRADE_ID``.
  ```

**Observed usage:**

1. [test fixture: `test_candidate_ids_and_semantics_round_trip_for_the_full_catalog`](../../../../tests/unit/decisioning/test_trade_setup_contract.py#L25)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_candidate_ids_and_semantics_round_trip_for_the_full_catalog() -> None:
    assert TRADE_SETUP_CATEGORY_COUNT == len(TRADE_SETUP_CANDIDATES) == 109
    assert trade_setup_candidate(NO_TRADE_ID).is_no_trade

    for candidate_id, candidate in enumerate(TRADE_SETUP_CANDIDATES):
        assert candidate.candidate_id == candidate_id
        assert trade_setup_id_from_box(trade_setup_center(candidate_id)) == candidate_id
        if candidate.is_no_trade:
# … caller assertions omitted …
```

2. [tutorial example: `trade_setup_policy · code cell 2`](../../../../docs/tutorials/notebooks/advanced/trade_setup_policy.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
from collections import Counter

from decisioning.trade_setup import (
    NO_TRADE_ID,
    TRADE_SETUP_CATEGORY_COUNT,
    TRADE_SETUP_IDEAS,
    TRADE_SETUP_TIMEFRAMES,
    trade_setup_candidate,
    trade_setup_candidate_id,
    trade_setup_center,
)

print(
    "categories:",
    TRADE_SETUP_CATEGORY_COUNT,
    "ideas:",
    TRADE_SETUP_IDEAS,
    "timeframes:",
    TRADE_SETUP_TIMEFRAMES,
)
no_trade = trade_setup_candidate(NO_TRADE_ID)
po3_h1_long_id = trade_setup_candidate_id("po3", "H1", 1)
po3_h1_long = trade_setup_candidate(po3_h1_long_id)
print("no trade:", no_trade)
print("PO3 H1 long:", po3_h1_long, "box center:", round(trade_setup_center(po3_h1_long_id), 4))
assert TRADE_SETUP_CATEGORY_COUNT == 109
assert no_trade.is_no_trade
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`
