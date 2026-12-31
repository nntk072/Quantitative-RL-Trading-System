# Decisioning · `adapters.tabular`

This page contains 4 public callable records owned by `decisioning.adapters.tabular`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TabularDecisionProvider`

**Kind:** class · **Status:** stable · **Owner:** `decisioning.adapters.tabular`

**Purpose:** Decode fitted classifier probabilities into schema-validated discrete actions.

**Exact API:** {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider` · **Source:** [decisioning/adapters/tabular.py:37](../../../../decisioning/adapters/tabular.py#L37)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TabularDecisionProvider(classifier=..., feature_names=..., input_schema_version=..., action_schema=..., provider_id=..., model_id=..., class_to_action=...)
```

**Lifecycle context:** Decode fitted classifier probabilities into schema-validated discrete actions.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TabularDecisionProvider.metadata`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.adapters.tabular`

**Purpose:** Return the provider's declared inference contract.

**Exact API:** {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.metadata` · **Source:** [decisioning/adapters/tabular.py:97](../../../../decisioning/adapters/tabular.py#L97)

**Inputs and outputs:**

- **Returns:**

  ```text
  Provider identity, input schema version, and discrete action schema.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TabularDecisionProvider(...)
value = instance.metadata
```

**Lifecycle context:** This callable participates in `TabularDecisionProvider`: Decode fitted classifier probabilities into schema-validated discrete actions. Related public lifecycle methods: {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.metadata`, {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.model_id`, {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TabularDecisionProvider.model_id`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.adapters.tabular`

**Purpose:** Return the identity of the fitted classifier bundle.

**Exact API:** {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.model_id` · **Source:** [decisioning/adapters/tabular.py:106](../../../../decisioning/adapters/tabular.py#L106)

**Inputs and outputs:**

- **Returns:**

  ```text
  Stable model identifier supplied at construction.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TabularDecisionProvider(...)
value = instance.model_id
```

**Lifecycle context:** This callable participates in `TabularDecisionProvider`: Decode fitted classifier probabilities into schema-validated discrete actions. Related public lifecycle methods: {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.metadata`, {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.model_id`, {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`

## `TabularDecisionProvider.predict`

**Kind:** method · **Status:** stable · **Owner:** `decisioning.adapters.tabular`

**Purpose:** Return the action with the greatest predicted class probability.

**Exact API:** {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.predict` · **Source:** [decisioning/adapters/tabular.py:114](../../../../decisioning/adapters/tabular.py#L114)

**Inputs and outputs:**

- **Args:**

  ```text
  input: Versioned observation whose keys and order match ``feature_names``.
  deterministic: Accepted for provider parity; this adapter always uses argmax.
  ```

- **Returns:**

  ```text
  Decision carrying the provider's action schema and the mapped class action.
  ```

- **Raises:**

  ```text
  ValueError: If input schema, features, or classifier probabilities are invalid or
      the classifier's class set changed after construction.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TabularDecisionProvider(...)
result = instance.predict(input=..., deterministic=...)
```

**Lifecycle context:** This callable participates in `TabularDecisionProvider`: Decode fitted classifier probabilities into schema-validated discrete actions. Related public lifecycle methods: {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.metadata`, {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.model_id`, {py:obj}`decisioning.adapters.tabular.TabularDecisionProvider.predict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/decisioning/index`
