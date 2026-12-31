# Features · `pipeline.walkforward_feature_fitting`

This page contains 2 public callable records owned by `features.pipeline.walkforward_feature_fitting`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_walkforward_fold_features`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.walkforward_feature_fitting`

**Purpose:** Refit normalization on one fold with causal warm-up bars.

**Exact API:** {py:obj}`features.pipeline.walkforward_feature_fitting.build_walkforward_fold_features` · **Source:** [features/pipeline/walkforward_feature_fitting.py:118](../../../../features/pipeline/walkforward_feature_fitting.py#L118)

**Inputs and outputs:**

- **Args:**

  ```text
  primary: Primary-instrument M1 bars, unique and ascending.
  secondary: Secondary-instrument M1 bars, or ``None``.
  cfg: Run configuration passed to the feature build.
  fold_train_bars: Bars whose index selects the training rows; the normalization fit uses only
      these.
  fold_validation_bars: Bars whose index selects the validation rows; all must come after the
      training rows.
  cache_dir: Directory for the fold's feature cache.
  symbol: Instrument symbol used in the cache path.
  timeframe_bars: Cached primary timeframe bars used to preserve source fields.
  secondary_timeframe_bars: Cached secondary timeframe bars used for aligned features.
  futures_identity: Optional futures mapping, calendar, roll rule, and ledger cache identity.
  asset_class: Source asset class; futures feature inputs require ``futures_identity``.
  ```

- **Returns:**

  ```text
  ``(train features, validation features, cache path)``. The cache path is keyed by the
  content
  hash of the fold's bars and training mask.
  ```

- **Raises:**

  ```text
  ValueError: If any of the bar frames is empty, ``primary`` is not unique and ascending, the
      fold
      indices are not contained in ``primary``, or the training rows do not strictly precede
      and stay disjoint from the validation rows.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_walkforward_fold_features(primary=..., secondary=..., cfg=..., fold_train_bars=..., fold_validation_bars=..., cache_dir=..., symbol=..., timeframe_bars=..., secondary_timeframe_bars=..., futures_identity=..., asset_class=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `build_walkforward_fold_features`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.walkforward_feature_fitting`

**Purpose:** Refit normalization on one fold with causal warm-up bars.

**Exact API:** {py:obj}`features.pipeline.walkforward_feature_fitting.build_walkforward_fold_features` · **Source:** [features/pipeline/walkforward_feature_fitting.py:118](../../../../features/pipeline/walkforward_feature_fitting.py#L118)

**Inputs and outputs:**

- **Args:**

  ```text
  primary: Primary-instrument M1 bars, unique and ascending.
  secondary: Secondary-instrument M1 bars, or ``None``.
  cfg: Run configuration passed to the feature build.
  fold_train_bars: Bars whose index selects the training rows; the normalization fit uses only
      these.
  fold_validation_bars: Bars whose index selects the validation rows; all must come after the
      training rows.
  cache_dir: Directory for the fold's feature cache.
  symbol: Instrument symbol used in the cache path.
  timeframe_bars: Cached primary timeframe bars used to preserve source fields.
  secondary_timeframe_bars: Cached secondary timeframe bars used for aligned features.
  futures_identity: Optional futures mapping, calendar, roll rule, and ledger cache identity.
  asset_class: Source asset class; futures feature inputs require ``futures_identity``.
  ```

- **Returns:**

  ```text
  ``(train features, validation features, cache path)``. The cache path is keyed by the
  content
  hash of the fold's bars and training mask.
  ```

- **Raises:**

  ```text
  ValueError: If any of the bar frames is empty, ``primary`` is not unique and ascending, the
      fold
      indices are not contained in ``primary``, or the training rows do not strictly precede
      and stay disjoint from the validation rows.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_walkforward_fold_features(primary=..., secondary=..., cfg=..., fold_train_bars=..., fold_validation_bars=..., cache_dir=..., symbol=..., timeframe_bars=..., secondary_timeframe_bars=..., futures_identity=..., asset_class=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
