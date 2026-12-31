# Features · `pipeline.session_context_features`

This page contains 2 public callable records owned by `features.pipeline.session_context_features`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ensure_london_atr_distances`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.session_context_features`

**Purpose:** Add London ATR distances when the PD-context pair is absent.

**Exact API:** {py:obj}`features.pipeline.session_context_features.ensure_london_atr_distances` · **Source:** [features/pipeline/session_context_features.py:8](../../../../features/pipeline/session_context_features.py#L8)

**Inputs and outputs:**

- **Args:**

  ```text
  feat: Feature matrix; it is not modified.
  close: Close prices, aligned to ``feat`` by index.
  ```

- **Returns:**

  ```text
  ``feat`` unchanged when ``ctx_london_high_dist_atr`` and ``ctx_london_low_dist_atr`` already
  exist or ``london_high``, ``london_low`` or ``atr_5`` is missing; otherwise a copy with the
  two
  distance columns added. Non-positive ``atr_5`` yields NaN.
  ```

**Observed usage:**

1. [test fixture: `test_ensure_london_atr_distances_returns_input_when_prereqs_missing`](../../../../tests/unit/features/test_fold_normalize.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_ensure_london_atr_distances_returns_input_when_prereqs_missing() -> None:
    from features.pipeline.session_context_features import ensure_london_atr_distances

    frame = pd.DataFrame({"other": [1.0, 2.0]})
    close = pd.Series([100.0, 101.0])
    out = ensure_london_atr_distances(frame, close)
    assert out is frame
```

2. [production caller: `build_features`](../../../../features/pipeline/feature_matrix_builder.py#L1087)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if need_trader_ctx:
        trader_ctx = build_trader_context_features(feat)
        for col in trader_ctx.columns:
            feat[col] = trader_ctx[col]

    feat = ensure_london_atr_distances(feat, primary["close"])
    # Retain decision price for opt-in setup-entry gating but exclude it from
    # the model observation sequence.
    if feat_cfg is not None and bool(getattr(feat_cfg, "include_previous_session_pd", False)):
        feat["decision_close"] = primary["close"].reindex(feat.index)
    session = OmegaConf.select(cfg, "session") if cfg is not None else None
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `ensure_london_atr_distances`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.session_context_features`

**Purpose:** Add London ATR distances when the PD-context pair is absent.

**Exact API:** {py:obj}`features.pipeline.session_context_features.ensure_london_atr_distances` · **Source:** [features/pipeline/session_context_features.py:8](../../../../features/pipeline/session_context_features.py#L8)

**Inputs and outputs:**

- **Args:**

  ```text
  feat: Feature matrix; it is not modified.
  close: Close prices, aligned to ``feat`` by index.
  ```

- **Returns:**

  ```text
  ``feat`` unchanged when ``ctx_london_high_dist_atr`` and ``ctx_london_low_dist_atr`` already
  exist or ``london_high``, ``london_low`` or ``atr_5`` is missing; otherwise a copy with the
  two
  distance columns added. Non-positive ``atr_5`` yields NaN.
  ```

**Observed usage:**

1. [test fixture: `test_ensure_london_atr_distances_returns_input_when_prereqs_missing`](../../../../tests/unit/features/test_fold_normalize.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_ensure_london_atr_distances_returns_input_when_prereqs_missing() -> None:
    from features.pipeline.session_context_features import ensure_london_atr_distances

    frame = pd.DataFrame({"other": [1.0, 2.0]})
    close = pd.Series([100.0, 101.0])
    out = ensure_london_atr_distances(frame, close)
    assert out is frame
```

2. [production caller: `build_features`](../../../../features/pipeline/feature_matrix_builder.py#L1087)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if need_trader_ctx:
        trader_ctx = build_trader_context_features(feat)
        for col in trader_ctx.columns:
            feat[col] = trader_ctx[col]

    feat = ensure_london_atr_distances(feat, primary["close"])
    # Retain decision price for opt-in setup-entry gating but exclude it from
    # the model observation sequence.
    if feat_cfg is not None and bool(getattr(feat_cfg, "include_previous_session_pd", False)):
        feat["decision_close"] = primary["close"].reindex(feat.index)
    session = OmegaConf.select(cfg, "session") if cfg is not None else None
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
