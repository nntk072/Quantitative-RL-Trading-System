# Models · `encoders.tcn_regime`

This page contains 2 public callable records owned by `models.encoders.tcn_regime`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TCNRegimeEncoder`

**Kind:** class · **Status:** stable · **Owner:** `models.encoders.tcn_regime`

**Purpose:** TCN encoder that appends a masked completed-D1 regime embedding to its features.

**Exact API:** {py:obj}`models.encoders.tcn_regime.TCNRegimeEncoder` · **Source:** [models/encoders/tcn_regime.py:15](../../../../models/encoders/tcn_regime.py#L15)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TCNRegimeEncoder(observation_space=..., **kwargs)
```

**Lifecycle context:** TCN encoder that appends a masked completed-D1 regime embedding to its features.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `TCNRegimeEncoder.forward`

**Kind:** method · **Status:** stable · **Owner:** `models.encoders.tcn_regime`

**Purpose:** Concatenate the TCN features with the masked regime embedding.

**Exact API:** {py:obj}`models.encoders.tcn_regime.TCNRegimeEncoder.forward` · **Source:** [models/encoders/tcn_regime.py:60](../../../../models/encoders/tcn_regime.py#L60)

**Inputs and outputs:**

- **Args:**

  ```text
  observations: Mapping with ``seq``, ``account``, ``regime``, and ``regime_mask``
      tensors. ``regime`` and ``regime_mask`` have shape ``[batch, len(REGIME_FEATURES)]``.
  ```

- **Returns:**

  ```text
  Tensor ``[batch, features_dim]``: the TCN features followed by the regime embedding.
  The embedding is zero for rows whose ``regime_mask`` has no valid entry.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TCNRegimeEncoder(...)
result = instance.forward(observations=...)
```

**Lifecycle context:** This callable participates in `TCNRegimeEncoder`: TCN encoder that appends a masked completed-D1 regime embedding to its features. Related public lifecycle methods: {py:obj}`models.encoders.tcn_regime.TCNRegimeEncoder.forward`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`
