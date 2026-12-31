# Trading · `execution.futures_profile`

This page contains 2 public callable records owned by `trading.execution.futures_profile`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `FuturesExecutionProfile`

**Kind:** class · **Status:** stable · **Owner:** `trading.execution.futures_profile`

**Purpose:** Explicit source-bound units, account terms, and simulator fill-model identity.

**Exact API:** {py:obj}`trading.execution.futures_profile.FuturesExecutionProfile` · **Source:** [trading/execution/futures_profile.py:27](../../../../trading/execution/futures_profile.py#L27)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FuturesExecutionProfile(...)
```

**Lifecycle context:** Explicit source-bound units, account terms, and simulator fill-model identity.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FuturesExecutionProfile.multiplier_per_lot`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.futures_profile`

**Purpose:** Return the instrument multiplier scaled by the exact lot mapping.

**Exact API:** {py:obj}`trading.execution.futures_profile.FuturesExecutionProfile.multiplier_per_lot` · **Source:** [trading/execution/futures_profile.py:52](../../../../trading/execution/futures_profile.py#L52)

**Inputs and outputs:**

- **Returns:**

  ```text
  Exact USD value per price point for one configured lot.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FuturesExecutionProfile(...)
value = instance.multiplier_per_lot
```

**Lifecycle context:** This callable participates in `FuturesExecutionProfile`: Explicit source-bound units, account terms, and simulator fill-model identity. Related public lifecycle methods: {py:obj}`trading.execution.futures_profile.FuturesExecutionProfile.multiplier_per_lot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
