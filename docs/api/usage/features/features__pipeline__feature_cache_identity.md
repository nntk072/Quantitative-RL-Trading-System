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

2. [tutorial example: `cache-identity · code cell 2`](../../../../docs/subjects/data-and-features/examples/cache-identity.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
import pandas as pd

from features.pipeline.feature_cache_identity import feature_cache_content_hash

idx = pd.date_range("2026-01-05", periods=3, freq="1min", tz="Etc/GMT-3")
bars = pd.DataFrame(
    {
        "open": [1.0, 2.0, 3.0],
        "high": [2.0, 3.0, 4.0],
        "low": [0.0, 1.0, 2.0],
        "close": [1.5, 2.5, 3.5],
    },
    index=idx,
)
h1 = feature_cache_content_hash(None, bars)
h2 = feature_cache_content_hash(None, bars.copy())
changed = bars.copy()
changed.loc[idx[1], "close"] += 0.25
h3 = feature_cache_content_hash(None, changed)
assert h1 == h2
assert h1 != h3
(h1, h3)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `feature_cache_path`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_cache_identity`

**Purpose:** Build ``{symbol}_features_{version}_{hash}.parquet`` under ``cache_dir``.

**Exact API:** {py:obj}`features.pipeline.feature_cache_identity.feature_cache_path` · **Source:** [features/pipeline/feature_cache_identity.py:158](../../../../features/pipeline/feature_cache_identity.py#L158)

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

1. [production caller: `build_walkforward_fold_features`](../../../../features/pipeline/walkforward_feature_fitting.py#L86)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        str(timeframe).upper(): bars.loc[:last_validation_bar]
        for timeframe, bars in (secondary_timeframe_bars or {}).items()
        if str(timeframe).upper() != "M1"
    }
    fold_mask = pd.Series(context_primary.index.isin(train_index), index=context_primary.index)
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

2. [tutorial example: `cache-identity · code cell 2`](../../../../docs/subjects/data-and-features/examples/cache-identity.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
import pandas as pd

from features.pipeline.feature_cache_identity import feature_cache_content_hash

idx = pd.date_range("2026-01-05", periods=3, freq="1min", tz="Etc/GMT-3")
bars = pd.DataFrame(
    {
        "open": [1.0, 2.0, 3.0],
        "high": [2.0, 3.0, 4.0],
        "low": [0.0, 1.0, 2.0],
        "close": [1.5, 2.5, 3.5],
    },
    index=idx,
)
h1 = feature_cache_content_hash(None, bars)
h2 = feature_cache_content_hash(None, bars.copy())
changed = bars.copy()
changed.loc[idx[1], "close"] += 0.25
h3 = feature_cache_content_hash(None, changed)
assert h1 == h2
assert h1 != h3
(h1, h3)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `feature_cache_path`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.feature_cache_identity`

**Purpose:** Build ``{symbol}_features_{version}_{hash}.parquet`` under ``cache_dir``.

**Exact API:** {py:obj}`features.pipeline.feature_cache_identity.feature_cache_path` · **Source:** [features/pipeline/feature_cache_identity.py:158](../../../../features/pipeline/feature_cache_identity.py#L158)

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

1. [production caller: `build_walkforward_fold_features`](../../../../features/pipeline/walkforward_feature_fitting.py#L86)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        str(timeframe).upper(): bars.loc[:last_validation_bar]
        for timeframe, bars in (secondary_timeframe_bars or {}).items()
        if str(timeframe).upper() != "M1"
    }
    fold_mask = pd.Series(context_primary.index.isin(train_index), index=context_primary.index)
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
