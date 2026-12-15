# Features · `pipeline.feature_cache_identity`

This page contains 4 public callable records owned by `features.pipeline.feature_cache_identity`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `feature_cache_content_hash`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_cache_identity`

**Purpose:** Stable short hash for feature-cache invalidation.

**Exact API:** {py:obj}`features.pipeline.feature_cache_identity.feature_cache_content_hash` · **Source:** [features/pipeline/feature_cache_identity.py:21](../../../../features/pipeline/feature_cache_identity.py#L21)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration, or ``None``; the feature, IFVG, cost point size, timezone, and
      session
      settings are hashed, plus the session-schedule file content.
  primary: Primary-instrument bars; the index and the price, volume, spread, and activity
      columns are hashed.
  train_mask: Boolean fit mask, hashed in full, or ``None``.
  secondary: Secondary-instrument bars hashed like ``primary``, or ``None``.
  normalization_mode: Normalization fit mode. The default legacy mode adds nothing to the
      hash, which keeps legacy cache identities unchanged.
  timeframe_bars: Optional per-timeframe primary bars, hashed row by row.
  secondary_timeframe_bars: Optional per-timeframe secondary bars, hashed row by row.
  ```

- **Returns:**

  ```text
  The first 16 hex characters of a SHA-256 digest.
  ```

**Observed usage:**

1. [test fixture: `test_pipeline_development_cutoff_excludes_later_bar_values`](../../../../tests/integration/test_pipeline_splits.py#L362)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert frames[symbol]["M1"]["close"].tolist() == [100.0, 101.0]
    assert frames[symbol]["M1"].index[-1] == pd.Timestamp("2025-12-31 23:59:59+03:00")
    assert not any(value >= 900_001.0 for value in frames[symbol]["M1"]["close"])
    assert not (tmp_path / "cache").exists()

    first_key = feature_cache_content_hash(None, frames[symbol]["M1"])
    testing_path = tmp_path / "testing" / names[symbol]
    testing_path.write_text(
        testing_path.read_text(encoding="utf-8").replace("900001.0", "900999.0"),
        encoding="utf-8",
    )
# … caller assertions omitted …
```

2. [test fixture: `test_feature_cache_key_changes_when_an_undeclared_build_source_changes`](../../../../tests/unit/features/test_feature_source_identity.py#L123)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_feature_cache_key_changes_when_an_undeclared_build_source_changes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "SOURCE_ROOTS", _seeds(project))
    monkeypatch.setattr(registry, "_REPO_ROOT", project)
    frame = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
        index=pd.DatetimeIndex(["2025-01-06 00:00"], tz="UTC"),
    )
    before = feature_cache_content_hash(None, frame)
    assert feature_cache_content_hash(None, frame) == before
    (project / "helper_pkg" / "inner.py").write_text("VALUE = 3\n", encoding="utf-8")
    assert feature_cache_content_hash(None, frame) != before
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `feature_cache_path`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_cache_identity`

**Purpose:** Build ``{symbol}_features_{version}_{hash}.parquet`` under ``cache_dir``.

**Exact API:** {py:obj}`features.pipeline.feature_cache_identity.feature_cache_path` · **Source:** [features/pipeline/feature_cache_identity.py:237](../../../../features/pipeline/feature_cache_identity.py#L237)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_dir: Directory that holds feature caches.
  symbol: Instrument symbol embedded in the file name.
  cfg: Run configuration, hashed as in :func:`feature_cache_content_hash`.
  primary: Primary-instrument bars, hashed.
  train_mask: Boolean fit mask, hashed, or ``None``.
  secondary: Secondary-instrument bars, hashed, or ``None``.
  normalization_mode: Normalization fit mode, hashed.
  timeframe_bars: Optional per-timeframe primary bars, hashed.
  secondary_timeframe_bars: Optional per-timeframe secondary bars, hashed.
  ```

- **Returns:**

  ```text
  The cache path. No file is created or read.
  ```

**Observed usage:**

1. [production caller: `build_walkforward_fold_features`](../../../../features/pipeline/walkforward_feature_fitting.py#L111)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert_train_only_fit(
        FOLD_NORMALIZATION,
        fit_times=[int(t.value) for t in context_primary.index[fold_mask.to_numpy()]],
        train_cutoff=int(validation_index.min().value) - 1,
    )
    cache = feature_cache_path(
        cache_dir,
        symbol,
        cfg,
        context_primary,
        train_mask=fold_mask,
        secondary=context_secondary,
        normalization_mode="frozen_fold",
        timeframe_bars=context_timeframe_bars,
        secondary_timeframe_bars=context_secondary_timeframe_bars,
    )
    from features import build_features

    features = build_features(
        context_primary,
        secondary=context_secondary,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `feature_cache_content_hash`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_cache_identity`

**Purpose:** Stable short hash for feature-cache invalidation.

**Exact API:** {py:obj}`features.pipeline.feature_cache_identity.feature_cache_content_hash` · **Source:** [features/pipeline/feature_cache_identity.py:21](../../../../features/pipeline/feature_cache_identity.py#L21)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: Run configuration, or ``None``; the feature, IFVG, cost point size, timezone, and
      session
      settings are hashed, plus the session-schedule file content.
  primary: Primary-instrument bars; the index and the price, volume, spread, and activity
      columns are hashed.
  train_mask: Boolean fit mask, hashed in full, or ``None``.
  secondary: Secondary-instrument bars hashed like ``primary``, or ``None``.
  normalization_mode: Normalization fit mode. The default legacy mode adds nothing to the
      hash, which keeps legacy cache identities unchanged.
  timeframe_bars: Optional per-timeframe primary bars, hashed row by row.
  secondary_timeframe_bars: Optional per-timeframe secondary bars, hashed row by row.
  ```

- **Returns:**

  ```text
  The first 16 hex characters of a SHA-256 digest.
  ```

**Observed usage:**

1. [test fixture: `test_pipeline_development_cutoff_excludes_later_bar_values`](../../../../tests/integration/test_pipeline_splits.py#L362)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert frames[symbol]["M1"]["close"].tolist() == [100.0, 101.0]
    assert frames[symbol]["M1"].index[-1] == pd.Timestamp("2025-12-31 23:59:59+03:00")
    assert not any(value >= 900_001.0 for value in frames[symbol]["M1"]["close"])
    assert not (tmp_path / "cache").exists()

    first_key = feature_cache_content_hash(None, frames[symbol]["M1"])
    testing_path = tmp_path / "testing" / names[symbol]
    testing_path.write_text(
        testing_path.read_text(encoding="utf-8").replace("900001.0", "900999.0"),
        encoding="utf-8",
    )
# … caller assertions omitted …
```

2. [test fixture: `test_feature_cache_key_changes_when_an_undeclared_build_source_changes`](../../../../tests/unit/features/test_feature_source_identity.py#L123)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_feature_cache_key_changes_when_an_undeclared_build_source_changes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "SOURCE_ROOTS", _seeds(project))
    monkeypatch.setattr(registry, "_REPO_ROOT", project)
    frame = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
        index=pd.DatetimeIndex(["2025-01-06 00:00"], tz="UTC"),
    )
    before = feature_cache_content_hash(None, frame)
    assert feature_cache_content_hash(None, frame) == before
    (project / "helper_pkg" / "inner.py").write_text("VALUE = 3\n", encoding="utf-8")
    assert feature_cache_content_hash(None, frame) != before
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `feature_cache_path`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_cache_identity`

**Purpose:** Build ``{symbol}_features_{version}_{hash}.parquet`` under ``cache_dir``.

**Exact API:** {py:obj}`features.pipeline.feature_cache_identity.feature_cache_path` · **Source:** [features/pipeline/feature_cache_identity.py:237](../../../../features/pipeline/feature_cache_identity.py#L237)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_dir: Directory that holds feature caches.
  symbol: Instrument symbol embedded in the file name.
  cfg: Run configuration, hashed as in :func:`feature_cache_content_hash`.
  primary: Primary-instrument bars, hashed.
  train_mask: Boolean fit mask, hashed, or ``None``.
  secondary: Secondary-instrument bars, hashed, or ``None``.
  normalization_mode: Normalization fit mode, hashed.
  timeframe_bars: Optional per-timeframe primary bars, hashed.
  secondary_timeframe_bars: Optional per-timeframe secondary bars, hashed.
  ```

- **Returns:**

  ```text
  The cache path. No file is created or read.
  ```

**Observed usage:**

1. [production caller: `build_walkforward_fold_features`](../../../../features/pipeline/walkforward_feature_fitting.py#L111)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert_train_only_fit(
        FOLD_NORMALIZATION,
        fit_times=[int(t.value) for t in context_primary.index[fold_mask.to_numpy()]],
        train_cutoff=int(validation_index.min().value) - 1,
    )
    cache = feature_cache_path(
        cache_dir,
        symbol,
        cfg,
        context_primary,
        train_mask=fold_mask,
        secondary=context_secondary,
        normalization_mode="frozen_fold",
        timeframe_bars=context_timeframe_bars,
        secondary_timeframe_bars=context_secondary_timeframe_bars,
    )
    from features import build_features

    features = build_features(
        context_primary,
        secondary=context_secondary,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
