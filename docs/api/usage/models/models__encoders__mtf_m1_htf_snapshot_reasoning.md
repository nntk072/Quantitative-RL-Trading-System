# Models · `encoders.mtf_m1_htf_snapshot_reasoning`

This page contains 3 public callable records owned by `models.encoders.mtf_m1_htf_snapshot_reasoning`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `M1TCNHTFSnapshotReasoningEncoder`

**Kind:** class · **Status:** stable · **Owner:** `models.encoders.mtf_m1_htf_snapshot_reasoning`

**Purpose:** M1 TCN plus one snapshot token per higher timeframe, built from its latest valid row.

**Exact API:** {py:obj}`models.encoders.mtf_m1_htf_snapshot_reasoning.M1TCNHTFSnapshotReasoningEncoder` · **Source:** [models/encoders/mtf_m1_htf_snapshot_reasoning.py:19](../../../../models/encoders/mtf_m1_htf_snapshot_reasoning.py#L19)

**Observed usage:**

1. [test fixture: `_encoder_factories`](../../../../tests/unit/models/test_mtf_efficient_encoders.py#L77)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _encoder_factories() -> tuple[Callable[[], Any], ...]:
    common: dict[str, Any] = {
        "channels": (8, 8),
        "dropout": 0.0,
        "attention_heads": 4,
        "feedforward_dim": 32,
    }
    return (
        lambda: SharedTCNMTFReasoningEncoder(_space(), latent_dim=16, adapter_dim=5, **common),
        lambda: M1TCNHTFLiteReasoningEncoder(_space(), latent_dim=16, adapter_dim=4, **common),
        lambda: M1TCNHTFSnapshotReasoningEncoder(_space(), latent_dim=16, adapter_dim=4, **common),
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `M1TCNHTFSnapshotReasoningEncoder.encoder_provenance`

**Kind:** method · **Status:** stable · **Owner:** `models.encoders.mtf_m1_htf_snapshot_reasoning`

**Purpose:** Describe this encoder's architecture and snapshot stream for checkpoint provenance.

**Exact API:** {py:obj}`models.encoders.mtf_m1_htf_snapshot_reasoning.M1TCNHTFSnapshotReasoningEncoder.encoder_provenance` · **Source:** [models/encoders/mtf_m1_htf_snapshot_reasoning.py:92](../../../../models/encoders/mtf_m1_htf_snapshot_reasoning.py#L92)

**Inputs and outputs:**

- **Returns:**

  ```text
  Dict with ``encoder_id``, ``adapter_width``, ``branch_count``, ``shared_core``,
  ``token_dim``, ``latent_dim``, ``attention_heads``, ``attention_feedforward_dim``,
  and ``htf_summary_type`` (``"latest_valid_snapshot_shared_mlp"``).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = M1TCNHTFSnapshotReasoningEncoder(...)
value = instance.encoder_provenance
```

**Lifecycle context:** This callable participates in `M1TCNHTFSnapshotReasoningEncoder`: M1 TCN plus one snapshot token per higher timeframe, built from its latest valid row. Related public lifecycle methods: {py:obj}`models.encoders.mtf_m1_htf_snapshot_reasoning.M1TCNHTFSnapshotReasoningEncoder.encoder_provenance`, {py:obj}`models.encoders.mtf_m1_htf_snapshot_reasoning.M1TCNHTFSnapshotReasoningEncoder.forward`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `M1TCNHTFSnapshotReasoningEncoder.forward`

**Kind:** method · **Status:** stable · **Owner:** `models.encoders.mtf_m1_htf_snapshot_reasoning`

**Purpose:** Encode the M1 history and attend over the M1 and higher-timeframe snapshot tokens.

**Exact API:** {py:obj}`models.encoders.mtf_m1_htf_snapshot_reasoning.M1TCNHTFSnapshotReasoningEncoder.forward` · **Source:** [models/encoders/mtf_m1_htf_snapshot_reasoning.py:112](../../../../models/encoders/mtf_m1_htf_snapshot_reasoning.py#L112)

**Inputs and outputs:**

- **Args:**

  ```text
  observations: Mapping with the M1 ``seq`` ``[batch, time, features]`` and
      ``seq_mask`` pair, each higher-timeframe ``seq_<tf>``/``mask_<tf>`` pair, and
      ``account`` ``[batch, account_dim]``.
  ```

- **Returns:**

  ```text
  Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the fused token latent followed by the
  account embedding.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = M1TCNHTFSnapshotReasoningEncoder(...)
result = instance.forward(observations=...)
```

**Lifecycle context:** This callable participates in `M1TCNHTFSnapshotReasoningEncoder`: M1 TCN plus one snapshot token per higher timeframe, built from its latest valid row. Related public lifecycle methods: {py:obj}`models.encoders.mtf_m1_htf_snapshot_reasoning.M1TCNHTFSnapshotReasoningEncoder.encoder_provenance`, {py:obj}`models.encoders.mtf_m1_htf_snapshot_reasoning.M1TCNHTFSnapshotReasoningEncoder.forward`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`
