# Evaluation · `rollout.technical_rule_setup`

This page contains 7 public callable records owned by `evaluation.rollout.technical_rule_setup`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TechnicalRuleSetupPolicy`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.rollout.technical_rule_setup`

**Purpose:** Apply a causal technical direction only to an eligible setup candidate.

**Exact API:** {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupPolicy` · **Source:** [evaluation/rollout/technical_rule_setup.py:19](../../../../evaluation/rollout/technical_rule_setup.py#L19)

**Observed usage:**

1. [test fixture: `test_technical_rule_uses_the_same_eligible_setup_rollout`](../../../../tests/integration/evaluation/test_matched_setup_baselines.py#L380)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        has_tp_mode=bool(cfg.env.allow_agent_tp_mode),
        has_multi_tp=bool(cfg.env.allow_multi_tp),
        has_simplex=bool(cfg.env.allow_multi_tp and cfg.env.allow_simplex),
    )
    model = TechnicalRuleSetupRolloutModel(
        TechnicalRuleSetupPolicy(
            schema,
            signals=np.ones(len(bars), dtype=np.float64),
            first_bar_index=1,
        )
    )

    outputs = evaluate_tier0_setup_baselines(
        cfg,
        bars,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `TechnicalRuleSetupRolloutModel`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.rollout.technical_rule_setup`

**Purpose:** Expose the fixed technical rule through the trained-policy rollout API.

**Exact API:** {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel` · **Source:** [evaluation/rollout/technical_rule_setup.py:147](../../../../evaluation/rollout/technical_rule_setup.py#L147)

**Observed usage:**

1. [test fixture: `test_technical_rule_uses_the_same_eligible_setup_rollout`](../../../../tests/integration/evaluation/test_matched_setup_baselines.py#L379)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        has_sl_mode=bool(cfg.env.allow_agent_sl_mode),
        has_tp_mode=bool(cfg.env.allow_agent_tp_mode),
        has_multi_tp=bool(cfg.env.allow_multi_tp),
        has_simplex=bool(cfg.env.allow_multi_tp and cfg.env.allow_simplex),
    )
    model = TechnicalRuleSetupRolloutModel(
        TechnicalRuleSetupPolicy(
            schema,
            signals=np.ones(len(bars), dtype=np.float64),
            first_bar_index=1,
        )
    )

    outputs = evaluate_tier0_setup_baselines(
        cfg,
        bars,
        features,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `TechnicalRuleSetupPolicy.metadata`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.rollout.technical_rule_setup`

**Purpose:** Return fixed rule settings and permitted decision-time information.

**Exact API:** {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupPolicy.metadata` · **Source:** [evaluation/rollout/technical_rule_setup.py:109](../../../../evaluation/rollout/technical_rule_setup.py#L109)

**Inputs and outputs:**

- **Returns:**

  ```text
  The validated metadata required by the caller.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TechnicalRuleSetupPolicy(...)
result = instance.metadata()
```

**Lifecycle context:** This callable participates in `TechnicalRuleSetupPolicy`: Apply a causal technical direction only to an eligible setup candidate. Related public lifecycle methods: {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupPolicy.metadata`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `TechnicalRuleSetupRolloutModel.hybrid_action_coordinates`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.rollout.technical_rule_setup`

**Purpose:** Return action-coordinate names expected by the policy.

**Exact API:** {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.hybrid_action_coordinates` · **Source:** [evaluation/rollout/technical_rule_setup.py:168](../../../../evaluation/rollout/technical_rule_setup.py#L168)

**Inputs and outputs:**

- **Returns:**

  ```text
  The result values defined by this operation.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TechnicalRuleSetupRolloutModel(...)
value = instance.hybrid_action_coordinates
```

**Lifecycle context:** This callable participates in `TechnicalRuleSetupRolloutModel`: Expose the fixed technical rule through the trained-policy rollout API. Related public lifecycle methods: {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.hybrid_action_coordinates`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy_metadata`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `TechnicalRuleSetupRolloutModel.policy`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.rollout.technical_rule_setup`

**Purpose:** Return this adapter as the policy-compatible rollout object.

**Exact API:** {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy` · **Source:** [evaluation/rollout/technical_rule_setup.py:159](../../../../evaluation/rollout/technical_rule_setup.py#L159)

**Inputs and outputs:**

- **Returns:**

  ```text
  The result required by the caller.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TechnicalRuleSetupRolloutModel(...)
value = instance.policy
```

**Lifecycle context:** This callable participates in `TechnicalRuleSetupRolloutModel`: Expose the fixed technical rule through the trained-policy rollout API. Related public lifecycle methods: {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.hybrid_action_coordinates`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy_metadata`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `TechnicalRuleSetupRolloutModel.policy_metadata`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.rollout.technical_rule_setup`

**Purpose:** Return metadata describing the wrapped deterministic policy.

**Exact API:** {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy_metadata` · **Source:** [evaluation/rollout/technical_rule_setup.py:177](../../../../evaluation/rollout/technical_rule_setup.py#L177)

**Inputs and outputs:**

- **Returns:**

  ```text
  The validated metadata required by the caller.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TechnicalRuleSetupRolloutModel(...)
value = instance.policy_metadata
```

**Lifecycle context:** This callable participates in `TechnicalRuleSetupRolloutModel`: Expose the fixed technical rule through the trained-policy rollout API. Related public lifecycle methods: {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.hybrid_action_coordinates`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy_metadata`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `TechnicalRuleSetupRolloutModel.predict`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.rollout.technical_rule_setup`

**Purpose:** Predict one action and return the standard absent-state value.

**Exact API:** {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.predict` · **Source:** [evaluation/rollout/technical_rule_setup.py:185](../../../../evaluation/rollout/technical_rule_setup.py#L185)

**Inputs and outputs:**

- **Args:**

  ```text
  observation: Current observation supplied to the rollout policy.
  deterministic: Whether action selection is requested to be deterministic.
  ```

- **Returns:**

  ```text
  The result values defined by this operation.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TechnicalRuleSetupRolloutModel(...)
result = instance.predict(observation=..., deterministic=...)
```

**Lifecycle context:** This callable participates in `TechnicalRuleSetupRolloutModel`: Expose the fixed technical rule through the trained-policy rollout API. Related public lifecycle methods: {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.hybrid_action_coordinates`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.policy_metadata`, {py:obj}`evaluation.rollout.technical_rule_setup.TechnicalRuleSetupRolloutModel.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
