# Decisioning · `contracts`

This page contains 12 public callable records owned by `decisioning.contracts`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ActionSchemaRef`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Names and version of the action layout used by a decision.

**Exact API:** {py:obj}`decisioning.contracts.ActionSchemaRef` · **Source:** [decisioning/contracts.py:15](../../../../decisioning/contracts.py#L15)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_versioned_provider_action_keeps_one_contract_through_env_and_backtest`](../../../../tests/integration/backtest/test_agent_selected_entry_execution.py#L209)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    tickbook = TickBook(
        np.asarray([tick_time.value], dtype=np.int64),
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
        policy=SimpleNamespace(),
        _action_schema_version=schema.version,
        _action_layout_key=schema.key,
# … caller assertions omitted …
```

2. [test fixture: `test_structured_conversion_requires_exact_coordinate_set`](../../../../tests/integration/test_sb3_adapter.py#L163)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    decision = SB3DecisionProvider(model, input_schema_version="observation-v1").predict(_input())
    assert isinstance(decision.action, StructuredAction)

    inconsistent = Decision(
        action=StructuredAction({"risk": 0.1}),
        action_schema=ActionSchemaRef(
            version="overlay-v2", key="2", coordinates=("risk", "target"), kind="continuous"
        ),
    )
    with pytest.raises(ValueError, match="coordinates disagree"):
        to_policy_action(inconsistent)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `ContinuousAction`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** A scalar continuous action in the provider's declared action schema.

**Exact API:** {py:obj}`decisioning.contracts.ContinuousAction` · **Source:** [decisioning/contracts.py:58](../../../../decisioning/contracts.py#L58)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_policy_action_conversion_rejects_actions_that_disagree_with_schema`](../../../../tests/integration/test_sb3_adapter.py#L181)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_action_conversion_rejects_actions_that_disagree_with_schema(
    decision: Decision,
) -> None:
    with pytest.raises(ValueError):
        to_policy_action(decision)
```

2. [test fixture: `test_continuous_and_structured_actions_enforce_schema_shape_and_finiteness`](../../../../tests/unit/decisioning/test_contracts.py#L55)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_continuous_and_structured_actions_enforce_schema_shape_and_finiteness() -> None:
    scalar = ActionSchemaRef("v1", "position", ("position",), "continuous")
    with pytest.raises(ValueError, match="one-coordinate"):
        to_policy_action(
            Decision(ContinuousAction(0.5), ActionSchemaRef("v1", "pair", ("x", "y"), "continuous"))
        )
    with pytest.raises(ValueError, match="finite"):
        to_policy_action(Decision(ContinuousAction(float("inf")), scalar))
    with pytest.raises(ValueError, match="requires a continuous"):
        to_policy_action(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `Decision`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** A semantic action and the schema that defines its meaning.

**Exact API:** {py:obj}`decisioning.contracts.Decision` · **Source:** [decisioning/contracts.py:83](../../../../decisioning/contracts.py#L83)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_structured_conversion_requires_exact_coordinate_set`](../../../../tests/integration/test_sb3_adapter.py#L161)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        np.asarray([0.1, 0.2], dtype=np.float32),
    )
    decision = SB3DecisionProvider(model, input_schema_version="observation-v1").predict(_input())
    assert isinstance(decision.action, StructuredAction)

    inconsistent = Decision(
        action=StructuredAction({"risk": 0.1}),
        action_schema=ActionSchemaRef(
            version="overlay-v2", key="2", coordinates=("risk", "target"), kind="continuous"
        ),
    )
    with pytest.raises(ValueError, match="coordinates disagree"):
        to_policy_action(inconsistent)
```

2. [test fixture: `test_policy_action_conversion_rejects_actions_that_disagree_with_schema`](../../../../tests/integration/test_sb3_adapter.py#L174)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_action_conversion_rejects_actions_that_disagree_with_schema(
    decision: Decision,
) -> None:
    with pytest.raises(ValueError):
        to_policy_action(decision)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DecisionArtifactRef`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Stable identifier for a persisted provider or model bundle.

**Exact API:** {py:obj}`decisioning.contracts.DecisionArtifactRef` · **Source:** [decisioning/contracts.py:115](../../../../decisioning/contracts.py#L115)

**Inputs and outputs:**

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DecisionArtifactRef(...)
```

**Lifecycle context:** Stable identifier for a persisted provider or model bundle.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DecisionInput`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** An observation plus its versioned semantic schema.

**Exact API:** {py:obj}`decisioning.contracts.DecisionInput` · **Source:** [decisioning/contracts.py:32](../../../../decisioning/contracts.py#L32)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_input`](../../../../tests/integration/test_sb3_adapter.py#L38)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _input(schema_version: str = "observation-v1") -> DecisionInput:
    return DecisionInput({"seq": np.zeros((2, 3), dtype=np.float32)}, schema_version)
```

2. [test fixture: `test_rule_based_provider_enforces_input_and_action_schema_metadata`](../../../../tests/unit/decisioning/test_contracts.py#L87)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        return expected

    provider = RuleBasedDecisionProvider(rule, metadata)

    assert provider.metadata == metadata
    assert provider.predict(DecisionInput({}, "obs-v1"), deterministic=False) == expected
    with pytest.raises(ValueError, match="observation schema"):
        provider.predict(DecisionInput({}, "obs-v2"))

    wrong_action = Decision(
        DiscreteAction(0, "hold"), ActionSchemaRef("v1", "other", ("hold",), "discrete")
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DecisionProvider`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Produces one schema-validated decision for each observation.

**Exact API:** {py:obj}`decisioning.contracts.DecisionProvider` · **Source:** [decisioning/contracts.py:129](../../../../decisioning/contracts.py#L129)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DecisionProvider(...)
```

**Lifecycle context:** Produces one schema-validated decision for each observation.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DiscreteAction`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** A categorical choice with its stable category name.

**Exact API:** {py:obj}`decisioning.contracts.DiscreteAction` · **Source:** [decisioning/contracts.py:45](../../../../decisioning/contracts.py#L45)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_discrete_provider_names_action_and_preserves_determinism`](../../../../tests/integration/test_sb3_adapter.py#L52)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    provider = SB3DecisionProvider(model, input_schema_version="observation-v1")

    decision = provider.predict(_input(), deterministic=False)

    assert decision.action == DiscreteAction(index=1, name="enter_long")
    assert to_policy_action(decision) == 1
    assert model.calls[0][1] is False
    assert provider.metadata.action_schema.coordinates == names
```

2. [test fixture: `test_policy_action_conversion_rejects_actions_that_disagree_with_schema`](../../../../tests/integration/test_sb3_adapter.py#L175)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_policy_action_conversion_rejects_actions_that_disagree_with_schema(
    decision: Decision,
) -> None:
    with pytest.raises(ValueError):
        to_policy_action(decision)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `PredictorMetadata`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Backend-neutral description of a provider's input and output.

**Exact API:** {py:obj}`decisioning.contracts.PredictorMetadata` · **Source:** [decisioning/contracts.py:96](../../../../decisioning/contracts.py#L96)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_rule_based_provider_enforces_input_and_action_schema_metadata`](../../../../tests/unit/decisioning/test_contracts.py#L78)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_rule_based_provider_enforces_input_and_action_schema_metadata() -> None:
    action_schema = ActionSchemaRef("v1", "actions", ("hold",), "discrete")
    metadata = PredictorMetadata("rule", "rule", "rules", "obs-v1", action_schema)
    expected = Decision(DiscreteAction(0, "hold"), action_schema)

    def rule(_input: DecisionInput) -> Decision:
        return expected

# … caller assertions omitted …
```

2. [test fixture: `__init__`](../../../../tests/unit/evaluation/test_decision_provider_rollout.py#L28)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def __init__(self, action: Decision) -> None:
    self.action = action
    self.inputs: list[tuple[DecisionInput, bool]] = []
    self.metadata = PredictorMetadata(
        provider_id="test",
        model_family="test-provider",
        training_paradigm="test",
        input_schema_version="obs-v1",
        action_schema=ActionSchemaRef(
            version="test-v1", key="test", coordinates=("action",), kind="test"
        ),
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `StructuredAction`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Named continuous coordinates from a versioned action schema.

**Exact API:** {py:obj}`decisioning.contracts.StructuredAction` · **Source:** [decisioning/contracts.py:69](../../../../decisioning/contracts.py#L69)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_box_provider_returns_named_structured_coordinates_in_schema_order`](../../../../tests/integration/test_sb3_adapter.py#L87)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_box_provider_returns_named_structured_coordinates_in_schema_order() -> None:
    coordinates = ("direction", "risk", "target")
    model = _Policy(
        spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        {"version": "overlay-v2", "key": "3", "coordinates": coordinates},
        np.asarray([0.25, -0.5, 1.0], dtype=np.float32),
    )
    provider = SB3DecisionProvider(model, input_schema_version="observation-v1")

    decision = provider.predict(_input())

    assert decision.action == StructuredAction({"direction": 0.25, "risk": -0.5, "target": 1.0})
    np.testing.assert_array_equal(to_policy_action(decision), [0.25, -0.5, 1.0])
```

2. [test fixture: `test_structured_conversion_requires_exact_coordinate_set`](../../../../tests/integration/test_sb3_adapter.py#L162)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    decision = SB3DecisionProvider(model, input_schema_version="observation-v1").predict(_input())
    assert isinstance(decision.action, StructuredAction)

    inconsistent = Decision(
        action=StructuredAction({"risk": 0.1}),
        action_schema=ActionSchemaRef(
            version="overlay-v2", key="2", coordinates=("risk", "target"), kind="continuous"
        ),
    )
    with pytest.raises(ValueError, match="coordinates disagree"):
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `to_policy_action`

**Kind:** function · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Convert a decision back to the action representation expected by Gym.

**Exact API:** {py:obj}`decisioning.contracts.to_policy_action` · **Source:** [decisioning/contracts.py:154](../../../../decisioning/contracts.py#L154)

**Inputs and outputs:**

- **Args:**

  ```text
  decision: Decision whose action must agree with its action schema.
  ```

- **Returns:**

  ```text
  The integer category index for a discrete decision, otherwise a float32
  array ordered by the schema coordinates.
  ```

- **Raises:**

  ```text
  ValueError: If the schema lacks a version, key, or coordinates, has
      duplicate coordinates, does not match the action type, or the
      action has an out-of-range index, a mismatched name or coordinate
      set, or non-finite values.
  ```

**Observed usage:**

1. [test fixture: `test_discrete_provider_names_action_and_preserves_determinism`](../../../../tests/integration/test_sb3_adapter.py#L53)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    provider = SB3DecisionProvider(model, input_schema_version="observation-v1")

    decision = provider.predict(_input(), deterministic=False)

    assert decision.action == DiscreteAction(index=1, name="enter_long")
    assert to_policy_action(decision) == 1
    assert model.calls[0][1] is False
    assert provider.metadata.action_schema.coordinates == names
```

2. [test fixture: `test_box_provider_returns_named_structured_coordinates_in_schema_order`](../../../../tests/integration/test_sb3_adapter.py#L88)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_box_provider_returns_named_structured_coordinates_in_schema_order() -> None:
    coordinates = ("direction", "risk", "target")
    model = _Policy(
        spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        {"version": "overlay-v2", "key": "3", "coordinates": coordinates},
        np.asarray([0.25, -0.5, 1.0], dtype=np.float32),
    )
    provider = SB3DecisionProvider(model, input_schema_version="observation-v1")

    decision = provider.predict(_input())

    assert decision.action == StructuredAction({"direction": 0.25, "risk": -0.5, "target": 1.0})
    np.testing.assert_array_equal(to_policy_action(decision), [0.25, -0.5, 1.0])
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DecisionProvider.metadata`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Describe the input and output contract implemented by this provider.

**Exact API:** {py:obj}`decisioning.contracts.DecisionProvider.metadata` · **Source:** [decisioning/contracts.py:133](../../../../decisioning/contracts.py#L133)

**Inputs and outputs:**

- **Returns:**

  ```text
  Provider id, input schema version, and action schema.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DecisionProvider(...)
value = instance.metadata
```

**Lifecycle context:** This callable participates in `DecisionProvider`: Produces one schema-validated decision for each observation. Related public lifecycle methods: {py:obj}`decisioning.contracts.DecisionProvider.metadata`, {py:obj}`decisioning.contracts.DecisionProvider.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `DecisionProvider.predict`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.contracts`

**Purpose:** Produce an action for one versioned decision input.

**Exact API:** {py:obj}`decisioning.contracts.DecisionProvider.predict` · **Source:** [decisioning/contracts.py:141](../../../../decisioning/contracts.py#L141)

**Inputs and outputs:**

- **Args:**

  ```text
  input: Observation and schema identity to evaluate.
  deterministic: Select the deterministic policy action when supported.
  ```

- **Returns:**

  ```text
  Versioned decision output compatible with the input contract.
  ```

**Observed usage:**

1. [production caller: `action_fn`](../../../../evaluation/rollout/provider.py#L48)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def action_fn(observation: dict[str, Any]) -> int | float | np.ndarray[Any, Any]:
    decision = provider.predict(
        DecisionInput(observation=observation, schema_version=input_schema_version),
        deterministic=deterministic,
    )
    if decision_callback is not None:
        decision_callback(decision)
    action = to_policy_action(decision)
    if strategy_actions:
        return np.asarray(action, dtype=np.float32).reshape(-1)
    values = np.asarray(action, dtype=np.float32).reshape(-1)
    if continuous_actions:
        return float(values[0])
    return int(values[0])
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`
