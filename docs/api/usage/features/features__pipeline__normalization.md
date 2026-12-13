# Features · `pipeline.normalization`

This page contains 3 public callable records owned by `features.pipeline.normalization`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `apply_rolling_zscore_state`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.normalization`

**Purpose:** Apply a serialized train-only fit state without refitting on ``df``.

**Exact API:** {py:obj}`features.pipeline.normalization.apply_rolling_zscore_state` · **Source:** [features/pipeline/normalization.py:117](../../../../features/pipeline/normalization.py#L117)

**Inputs and outputs:**

- **Args:**

  ```text
  df: Feature rows to transform using the saved fit state.
  state: Serialized normalization state captured from training data.
  ```

- **Returns:**

  ```text
  Normalized frame with the same rows and columns as ``df``.
  ```

- **Raises:**

  ```text
  ValueError: If the state schema, mode, or window is unsupported, its columns differ from
      ``df``,
      the mean and scale mappings are missing or do not match the columns, one of a column's
      statistics is missing, or a statistic is non-finite or the scale is not positive.
  ```

**Observed usage:**

1. [test fixture: `test_fitted_state_reproduces_frozen_validation_transform`](../../../../tests/unit/features/test_fold_normalize.py#L61)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fitted_state_reproduces_frozen_validation_transform(mode: str) -> None:
    frame = pd.DataFrame({"feature": [10.0, 20.0, 30.0, 40.0, 90.0, 110.0]})
    train_mask = pd.Series([True, True, True, True, False, False])
    state = fit_rolling_zscore_state(frame, train_mask=train_mask, window=2, mode=mode)

    normalized = rolling_zscore(frame, window=2, train_mask=train_mask, mode=mode)
    live = apply_rolling_zscore_state(frame.iloc[4:].copy(), state)

    pd.testing.assert_frame_equal(live, normalized.iloc[4:])
```

2. [test fixture: `test_fitted_state_rejects_changed_feature_order`](../../../../tests/unit/features/test_fold_normalize.py#L75)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fitted_state_rejects_changed_feature_order() -> None:
    frame = pd.DataFrame({"first": [1.0, 2.0], "second": [3.0, 4.0]})
    state = fit_rolling_zscore_state(
        frame,
        train_mask=pd.Series([True, True]),
        window=2,
    )

    with pytest.raises(ValueError, match="columns differ"):
        apply_rolling_zscore_state(frame[["second", "first"]], state)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `fit_rolling_zscore_state`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.normalization`

**Purpose:** Capture the final train-only rolling statistics for inference.

**Exact API:** {py:obj}`features.pipeline.normalization.fit_rolling_zscore_state` · **Source:** [features/pipeline/normalization.py:45](../../../../features/pipeline/normalization.py#L45)

**Inputs and outputs:**

- **Args:**

  ```text
  df: Feature values used to fit the normalization statistics.
  train_mask: Boolean selector identifying training rows.
  window: Number of training observations in each rolling statistic.
  mode: Historical masked-window or frozen-fold fit semantics.
  ```

- **Returns:**

  ```text
  Serializable schema-versioned fit state with final means and scales.
  ```

- **Raises:**

  ```text
  ValueError: If ``mode`` is unknown, ``window`` is not a positive integer, feature column
      names
      are not unique strings, or the mask is invalid (see ``_aligned_training_mask``).
  ```

**Observed usage:**

1. [test fixture: `test_fitted_state_reproduces_frozen_validation_transform`](../../../../tests/unit/features/test_fold_normalize.py#L58)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fitted_state_reproduces_frozen_validation_transform(mode: str) -> None:
    frame = pd.DataFrame({"feature": [10.0, 20.0, 30.0, 40.0, 90.0, 110.0]})
    train_mask = pd.Series([True, True, True, True, False, False])
    state = fit_rolling_zscore_state(frame, train_mask=train_mask, window=2, mode=mode)

    normalized = rolling_zscore(frame, window=2, train_mask=train_mask, mode=mode)
    live = apply_rolling_zscore_state(frame.iloc[4:].copy(), state)

    pd.testing.assert_frame_equal(live, normalized.iloc[4:])
```

2. [test fixture: `test_fitted_state_rejects_changed_feature_order`](../../../../tests/unit/features/test_fold_normalize.py#L68)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fitted_state_rejects_changed_feature_order() -> None:
    frame = pd.DataFrame({"first": [1.0, 2.0], "second": [3.0, 4.0]})
    state = fit_rolling_zscore_state(
        frame,
        train_mask=pd.Series([True, True]),
        window=2,
    )

    with pytest.raises(ValueError, match="columns differ"):
        apply_rolling_zscore_state(frame[["second", "first"]], state)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `rolling_zscore`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.normalization`

**Purpose:** Apply a rolling z-score to each column.

**Exact API:** {py:obj}`features.pipeline.normalization.rolling_zscore` · **Source:** [features/pipeline/normalization.py:177](../../../../features/pipeline/normalization.py#L177)

**Inputs and outputs:**

- **Args:**

  ```text
  df: Feature DataFrame.
  window: Look-back window for mean/std (bars).
  train_mask: Boolean Series; if provided, statistics are computed only from rows
      where mask=True (the training fold).  Test rows are normalised using
      the last known training statistics.
  mode: ``legacy_masked_window`` keeps calendar-row rolling statistics on
      training observations and carries the last fitted statistics through
      held-out rows. ``frozen_fold`` computes rolling statistics across
      training observations and forward-fills the final fitted mean/std
      throughout validation, without validation input.
  ```

- **Returns:**

  ```text
  Normalised DataFrame (same shape as input). A zero standard deviation is replaced by 1.0, so
  constant windows map to zero.
  ```

- **Raises:**

  ```text
  ValueError: If ``mode`` is unknown, ``frozen_fold`` has no ``train_mask``, or the mask is
      invalid (see ``_aligned_training_mask``).
  ```

**Observed usage:**

1. [test fixture: `test_split_raw_price_levels_keeps_ema_levels_out_of_zscore`](../../../../tests/unit/features/test_feature_build_inputs.py#L183)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        index=index,
    )
    train = pd.Series(True, index=index)

    model_features, raw_levels = split_raw_price_levels(features)
    normalized = rolling_zscore(
        model_features, window=60, train_mask=train, mode="legacy_masked_window"
    )
    restored = pd.concat([normalized, raw_levels], axis=1).reindex(columns=features.columns)

    assert list(raw_levels.columns) == ["ema_21"]
    assert "ema_21" not in normalized.columns
    pd.testing.assert_series_equal(restored["ema_21"], features["ema_21"], check_names=False)
# … caller assertions omitted …
```

2. [test fixture: `test_fit_scoped_zscore_ignores_future_poison`](../../../../tests/unit/features/test_feature_cache_and_fit_scope.py#L724)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    idx = pd.date_range("2025-01-01", periods=n, freq="1min", tz="UTC")
    values = np.linspace(0.0, 1.0, n)
    df = pd.DataFrame({"x": values}, index=idx)
    train_mask = pd.Series(np.arange(n) < 100, index=idx)

    clean = rolling_zscore(df, window=20, train_mask=train_mask)
    poisoned = df.copy()
    poisoned.iloc[150:, 0] = 1e6
    scoped = rolling_zscore(poisoned, window=20, train_mask=train_mask)
    pd.testing.assert_series_equal(
        clean.loc[train_mask, "x"],
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
