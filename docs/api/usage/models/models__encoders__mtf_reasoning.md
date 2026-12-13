# Models · `encoders.mtf_reasoning`

This page contains 2 public callable records owned by `models.encoders.mtf_reasoning`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `MTFReasoningEncoder`

**Kind:** class · **Status:** stable · **Owner:** `models.encoders.mtf_reasoning`

**Purpose:** MTF encoder whose per-stream TCN tokens are mixed by one cross-timeframe attention layer.

**Exact API:** {py:obj}`models.encoders.mtf_reasoning.MTFReasoningEncoder` · **Source:** [models/encoders/mtf_reasoning.py:13](../../../../models/encoders/mtf_reasoning.py#L13)

**Observed usage:**

1. [test fixture: `test_efficient_encoders_reduce_parameters_and_keep_production_output_width`](../../../../tests/unit/models/test_mtf_efficient_encoders.py#L274)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_efficient_encoders_reduce_parameters_and_keep_production_output_width() -> None:
    baseline = MTFReasoningEncoder(
        _space(), latent_dim=16, channels=(8, 8), dropout=0.0, attention_heads=4
    )
    baseline_parameters = sum(parameter.numel() for parameter in baseline.parameters())
    for factory in _encoder_factories():
        encoder = factory()
        assert sum(parameter.numel() for parameter in encoder.parameters()) < baseline_parameters

# … caller assertions omitted …
```

2. [test fixture: `test_mtf_reasoning_encoder_rejects_incompatible_attention_width`](../../../../tests/unit/models/test_mtf_efficient_encoders.py#L438)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_mtf_reasoning_encoder_rejects_incompatible_attention_width() -> None:
    with pytest.raises(ValueError, match="divisible by attention_heads"):
        MTFReasoningEncoder(
            _space(),
            latent_dim=10,
            channels=(8, 8),
            dropout=0.0,
            attention_heads=4,
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `MTFReasoningEncoder.forward`

**Kind:** method · **Status:** stable · **Owner:** `models.encoders.mtf_reasoning`

**Purpose:** Encode each present timeframe stream and pool the attended tokens over valid streams.

**Exact API:** {py:obj}`models.encoders.mtf_reasoning.MTFReasoningEncoder.forward` · **Source:** [models/encoders/mtf_reasoning.py:90](../../../../models/encoders/mtf_reasoning.py#L90)

**Inputs and outputs:**

- **Args:**

  ```text
  observations: Mapping with each configured stream's ``seq`` ``[batch, time, features]``
      and ``seq_mask`` ``[batch, time]`` pair, plus ``account`` ``[batch, account_dim]``.
  ```

- **Returns:**

  ```text
  Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the pooled cross-timeframe latent
  followed by the account embedding.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MTFReasoningEncoder(...)
result = instance.forward(observations=...)
```

**Lifecycle context:** This callable participates in `MTFReasoningEncoder`: MTF encoder whose per-stream TCN tokens are mixed by one cross-timeframe attention layer. Related public lifecycle methods: {py:obj}`models.encoders.mtf_reasoning.MTFReasoningEncoder.forward`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`
