# Models · `encoders.tcn`

This page contains 6 public callable records owned by `models.encoders.tcn`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `LegacyTCNEncoderV1`

**Kind:** class · **Status:** compatibility-only · **Owner:** `models.encoders.tcn`

**Purpose:** Archived Sep-2026 TCN layout retained for explicit 4D checkpoint migration.

**Exact API:** {py:obj}`models.encoders.tcn.LegacyTCNEncoderV1` · **Source:** [models/encoders/tcn.py:89](../../../../models/encoders/tcn.py#L89)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = LegacyTCNEncoderV1(observation_space=..., seq_len=..., n_features=..., latent_dim=..., channels=..., kernel_size=..., dropout=...)
```

**Lifecycle context:** Archived Sep-2026 TCN layout retained for explicit 4D checkpoint migration.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `TCNEncoder`

**Kind:** class · **Status:** stable · **Owner:** `models.encoders.tcn`

**Purpose:** Dilated causal TCN that maps a sequence window to a latent vector.

**Exact API:** {py:obj}`models.encoders.tcn.TCNEncoder` · **Source:** [models/encoders/tcn.py:161](../../../../models/encoders/tcn.py#L161)

**Inputs and outputs:**

- **Args:**

  ```text
  seq_len: Observation window length in bars.
  n_features: Number of input features per bar.
  latent_dim: Width of the encoded sequence representation.
  channels: Output width for each successive temporal convolution block.
  kernel_size: Width of each temporal convolution kernel.
  dropout: Dropout probability inside each temporal block.
  account_dim: Expected account width, validated against the observation space.
      ``None`` infers the width from the observation space.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TCNEncoder(observation_space=..., seq_len=..., n_features=..., latent_dim=..., channels=..., kernel_size=..., dropout=..., account_dim=...)
```

**Lifecycle context:** Dilated causal TCN that maps a sequence window to a latent vector.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `LegacyTCNEncoderV1`

**Kind:** class · **Status:** compatibility-only · **Owner:** `models.encoders.tcn`

**Purpose:** Archived Sep-2026 TCN layout retained for explicit 4D checkpoint migration.

**Exact API:** {py:obj}`models.encoders.tcn.LegacyTCNEncoderV1` · **Source:** [models/encoders/tcn.py:89](../../../../models/encoders/tcn.py#L89)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = LegacyTCNEncoderV1(observation_space=..., seq_len=..., n_features=..., latent_dim=..., channels=..., kernel_size=..., dropout=...)
```

**Lifecycle context:** Archived Sep-2026 TCN layout retained for explicit 4D checkpoint migration.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `LegacyTCNEncoderV1.forward`

**Kind:** method · **Status:** compatibility-only · **Owner:** `models.encoders.tcn`

**Purpose:** Encode the legacy sequence and account layout.

**Exact API:** {py:obj}`models.encoders.tcn.LegacyTCNEncoderV1.forward` · **Source:** [models/encoders/tcn.py:142](../../../../models/encoders/tcn.py#L142)

**Inputs and outputs:**

- **Args:**

  ```text
  observations: Mapping with ``seq`` ``[batch, time, features]`` and
      ``account`` ``[batch, account_dim]``. ``seq_mask`` is not read, so
      left padding is convolved over.
  ```

- **Returns:**

  ```text
  Tensor ``[batch, latent_dim + account_dim]``: the projected last-step latent
  followed by the raw account vector.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = LegacyTCNEncoderV1(...)
result = instance.forward(observations=...)
```

**Lifecycle context:** This callable participates in `LegacyTCNEncoderV1`: Archived Sep-2026 TCN layout retained for explicit 4D checkpoint migration. Related public lifecycle methods: {py:obj}`models.encoders.tcn.LegacyTCNEncoderV1.forward`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `TCNEncoder.forward`

**Kind:** method · **Status:** stable · **Owner:** `models.encoders.tcn`

**Purpose:** Encode sequence and account observations with a temporal convolutional network.

**Exact API:** {py:obj}`models.encoders.tcn.TCNEncoder.forward` · **Source:** [models/encoders/tcn.py:232](../../../../models/encoders/tcn.py#L232)

**Inputs and outputs:**

- **Args:**

  ```text
  observations: Mapping with ``seq`` ``[batch, time, features]`` and
      ``account`` ``[batch, account_dim]``. An optional ``seq_mask`` marks real timesteps.
  ```

- **Returns:**

  ```text
  Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the latent followed by the account embedding.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TCNEncoder(...)
result = instance.forward(observations=...)
```

**Lifecycle context:** This callable participates in `TCNEncoder`: Dilated causal TCN that maps a sequence window to a latent vector. Related public lifecycle methods: {py:obj}`models.encoders.tcn.TCNEncoder.receptive_field`, {py:obj}`models.encoders.tcn.TCNEncoder.forward`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`

## `TCNEncoder.receptive_field`

**Kind:** method · **Status:** stable · **Owner:** `models.encoders.tcn`

**Purpose:** Bars visible at the last timestep for the configured kernel and dilations.

**Exact API:** {py:obj}`models.encoders.tcn.TCNEncoder.receptive_field` · **Source:** [models/encoders/tcn.py:224](../../../../models/encoders/tcn.py#L224)

**Inputs and outputs:**

- **Returns:**

  ```text
  Receptive field in bars: ``1 + 2 * (kernel_size - 1) * sum(dilations)``.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TCNEncoder(...)
value = instance.receptive_field
```

**Lifecycle context:** This callable participates in `TCNEncoder`: Dilated causal TCN that maps a sequence window to a latent vector. Related public lifecycle methods: {py:obj}`models.encoders.tcn.TCNEncoder.receptive_field`, {py:obj}`models.encoders.tcn.TCNEncoder.forward`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/models`
- Generated package reference: {doc}`../../generated/models/index`
