# Features · `pipeline.feature_matrix_builder`

This page contains 2 public callable records owned by `features.pipeline.feature_matrix_builder`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_features`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_matrix_builder`

**Purpose:** Build the full feature matrix for the primary instrument.

**Exact API:** {py:obj}`features.pipeline.feature_matrix_builder.build_features` · **Source:** [features/pipeline/feature_matrix_builder.py:236](../../../../features/pipeline/feature_matrix_builder.py#L236)

**Inputs and outputs:**

- **Args:**

  ```text
  primary: Cleaned, session-filtered M1 DataFrame (US100).
  secondary: US500 M1 DataFrame for SMT divergence (optional but recommended).
  cfg: Full OmegaConf config; ``cfg.features`` sub-node is used.
  train_mask: Boolean Series aligned to primary index; True = training bar.
  cache_path: If given, save/load feature parquet here.
  force: Ignore existing cache.
  normalization_mode: Normalization behavior used for continuous feature columns.
  timeframe_bars: Optional precomputed primary bars indexed by timeframe.
  secondary_timeframe_bars: Optional precomputed correlated-symbol bars by timeframe.
  timeframe_available_at: Source M1 ``available_at`` values keyed by HTF timeframe;
      required for futures HTF values to become visible.
  timeframe_source_complete: Explicit source completeness flags keyed by timeframe;
      incomplete or missing values keep futures HTF buckets unavailable.
  fit_state_path: Persist the train-only normalization fit state beside this run/cache.
  fitted_normalization_state: Apply a previously captured state without refitting.
  cache_required: Fail unless the exact existing cache and fit state validate.
  futures_identity: Futures mapping, selected calendar revision, roll rule, and resolved-ledger cache identity.
  asset_class: Source asset class. When omitted, use ``cfg.data.asset_class``
      if present, otherwise ``"non_futures"``. Futures inputs require a
      valid ``futures_identity``; explicit classes must match the identity.
  ```

- **Returns:**

  ```text
  Feature matrix (``pd.DataFrame``) indexed by the primary bars that remain after dropping all-NaN rows, with string column names. A valid cache hit returns the cached matrix without rebuilding it.
  ```

- **Raises:**

  ```text
  ValueError: If both ``fit_state_path`` and ``fitted_normalization_state`` are given.
  ValueError: If ``cache_required`` is set and ``force`` is set or ``cache_path`` is ``None``.
  FileNotFoundError: If ``cache_required`` is set and ``cache_path`` does not exist.
  ValueError: If ``fit_state_path`` is given without ``train_mask``.
  ValueError: If the supplied normalization state has an unsupported schema, a configuration hash that differs from the effective configuration, a mode or window that differs from the request, non-mapping stage fits, a stage with a mode or window that differs from the run contract, or no fit for a required stage or the matrix.
  ValueError: If ``cache_required`` is set and the cache, its identity hash, or its fit state does not validate.
  ValueError: If the entry-idea retracement bounds do not satisfy ``0 <= low < high <= 1``.
  ValueError: If an entry-idea timeframe is not in ``TIMEFRAME_CONFIG``.
  ValueError: If futures inputs lack a valid ``FuturesFeatureIdentity`` or the
      asset class conflicts with the configured class or identity.
  ValueError: If the built matrix has duplicate column names.
  RuntimeError: If fit state is being persisted but the builder did not capture the matrix normalization fit.
  ```

**Observed usage:**

1. [test fixture: `test_missing_cached_d1_fit_rebuilds_source_normalization_state`](../../../../tests/unit/features/test_feature_matrix_builder_remaining_contracts.py#L80)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    cfg.features.zscore_window = 3
    train_mask = pd.Series(np.arange(len(primary)) < 160, index=primary.index)
    cache_path = tmp_path / "features.parquet"
    fit_state_path = tmp_path / "normalization.json"

    original = build_features(
        primary,
        cfg=cfg,
        train_mask=train_mask,
        timeframe_bars={"D1": daily},
        cache_path=cache_path,
        fit_state_path=fit_state_path,
        force=True,
    )
    damaged_state: dict[str, Any] = json.loads(fit_state_path.read_text(encoding="utf-8"))
    assert "source:D1" in damaged_state["stages"]
    del damaged_state["stages"]["source:D1"]
    fit_state_path.write_text(json.dumps(damaged_state), encoding="utf-8")

# … caller assertions omitted …
```

2. [test fixture: `test_empty_secondary_timeframe_keeps_m1_smt_and_skips_only_that_htf_block`](../../../../tests/unit/features/test_feature_matrix_builder_remaining_contracts.py#L135)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    cfg.features.structure.enabled = False
    cfg.features.smt.enabled = True
    cfg.features.smt.timeframes = ["M1", "M5"]
    cfg.features.zscore_window = 10

    features = build_features(
        primary,
        secondary=secondary,
        cfg=cfg,
        secondary_timeframe_bars={"M5": empty_m5},
        force=True,
    )

    assert "smt_corr" in features
    assert "M5_smt_corr" not in features
    assert not any(str(column).startswith("M1_") for column in features.columns)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `build_features`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_matrix_builder`

**Purpose:** Build the full feature matrix for the primary instrument.

**Exact API:** {py:obj}`features.pipeline.feature_matrix_builder.build_features` · **Source:** [features/pipeline/feature_matrix_builder.py:236](../../../../features/pipeline/feature_matrix_builder.py#L236)

**Inputs and outputs:**

- **Args:**

  ```text
  primary: Cleaned, session-filtered M1 DataFrame (US100).
  secondary: US500 M1 DataFrame for SMT divergence (optional but recommended).
  cfg: Full OmegaConf config; ``cfg.features`` sub-node is used.
  train_mask: Boolean Series aligned to primary index; True = training bar.
  cache_path: If given, save/load feature parquet here.
  force: Ignore existing cache.
  normalization_mode: Normalization behavior used for continuous feature columns.
  timeframe_bars: Optional precomputed primary bars indexed by timeframe.
  secondary_timeframe_bars: Optional precomputed correlated-symbol bars by timeframe.
  timeframe_available_at: Source M1 ``available_at`` values keyed by HTF timeframe;
      required for futures HTF values to become visible.
  timeframe_source_complete: Explicit source completeness flags keyed by timeframe;
      incomplete or missing values keep futures HTF buckets unavailable.
  fit_state_path: Persist the train-only normalization fit state beside this run/cache.
  fitted_normalization_state: Apply a previously captured state without refitting.
  cache_required: Fail unless the exact existing cache and fit state validate.
  futures_identity: Futures mapping, selected calendar revision, roll rule, and resolved-ledger cache identity.
  asset_class: Source asset class. When omitted, use ``cfg.data.asset_class``
      if present, otherwise ``"non_futures"``. Futures inputs require a
      valid ``futures_identity``; explicit classes must match the identity.
  ```

- **Returns:**

  ```text
  Feature matrix (``pd.DataFrame``) indexed by the primary bars that remain after dropping all-NaN rows, with string column names. A valid cache hit returns the cached matrix without rebuilding it.
  ```

- **Raises:**

  ```text
  ValueError: If both ``fit_state_path`` and ``fitted_normalization_state`` are given.
  ValueError: If ``cache_required`` is set and ``force`` is set or ``cache_path`` is ``None``.
  FileNotFoundError: If ``cache_required`` is set and ``cache_path`` does not exist.
  ValueError: If ``fit_state_path`` is given without ``train_mask``.
  ValueError: If the supplied normalization state has an unsupported schema, a configuration hash that differs from the effective configuration, a mode or window that differs from the request, non-mapping stage fits, a stage with a mode or window that differs from the run contract, or no fit for a required stage or the matrix.
  ValueError: If ``cache_required`` is set and the cache, its identity hash, or its fit state does not validate.
  ValueError: If the entry-idea retracement bounds do not satisfy ``0 <= low < high <= 1``.
  ValueError: If an entry-idea timeframe is not in ``TIMEFRAME_CONFIG``.
  ValueError: If futures inputs lack a valid ``FuturesFeatureIdentity`` or the
      asset class conflicts with the configured class or identity.
  ValueError: If the built matrix has duplicate column names.
  RuntimeError: If fit state is being persisted but the builder did not capture the matrix normalization fit.
  ```

**Observed usage:**

1. [test fixture: `test_missing_cached_d1_fit_rebuilds_source_normalization_state`](../../../../tests/unit/features/test_feature_matrix_builder_remaining_contracts.py#L80)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    cfg.features.zscore_window = 3
    train_mask = pd.Series(np.arange(len(primary)) < 160, index=primary.index)
    cache_path = tmp_path / "features.parquet"
    fit_state_path = tmp_path / "normalization.json"

    original = build_features(
        primary,
        cfg=cfg,
        train_mask=train_mask,
        timeframe_bars={"D1": daily},
        cache_path=cache_path,
        fit_state_path=fit_state_path,
        force=True,
    )
    damaged_state: dict[str, Any] = json.loads(fit_state_path.read_text(encoding="utf-8"))
    assert "source:D1" in damaged_state["stages"]
    del damaged_state["stages"]["source:D1"]
    fit_state_path.write_text(json.dumps(damaged_state), encoding="utf-8")

# … caller assertions omitted …
```

2. [test fixture: `test_empty_secondary_timeframe_keeps_m1_smt_and_skips_only_that_htf_block`](../../../../tests/unit/features/test_feature_matrix_builder_remaining_contracts.py#L135)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    cfg.features.structure.enabled = False
    cfg.features.smt.enabled = True
    cfg.features.smt.timeframes = ["M1", "M5"]
    cfg.features.zscore_window = 10

    features = build_features(
        primary,
        secondary=secondary,
        cfg=cfg,
        secondary_timeframe_bars={"M5": empty_m5},
        force=True,
    )

    assert "smt_corr" in features
    assert "M5_smt_corr" not in features
    assert not any(str(column).startswith("M1_") for column in features.columns)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
