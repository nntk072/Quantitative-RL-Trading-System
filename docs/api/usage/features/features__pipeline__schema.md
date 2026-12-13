# Features · `pipeline.schema`

This page contains 4 public callable records owned by `features.pipeline.schema`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `select_legacy_obs_columns`

**Kind:** function · **Status:** compatibility-only · **Owner:** `features.pipeline.schema`

**Purpose:** Reproduce the pre-sequence-schema observation filter for explicit legacy replay.

**Exact API:** {py:obj}`features.pipeline.schema.select_legacy_obs_columns` · **Source:** [features/pipeline/schema.py:186](../../../../features/pipeline/schema.py#L186)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature matrix; it is not modified.
  raw_columns: Exact raw column names to drop; columns that match a raw multi-timeframe stem
      are dropped as well.
  ```

- **Returns:**

  ```text
  Numeric columns that remain after the drops.
  ```

**Observed usage:**

1. [production caller: `select_obs_columns`](../../../../features/pipeline/schema.py#L236)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    legacy = select_legacy_obs_columns(features, raw_columns)
    metadata_cols = [
        str(column)
        for column in legacy.columns
        if str(column).endswith(OBSERVATION_METADATA_SUFFIXES)
    ]
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `select_obs_columns`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.schema`

**Purpose:** Select model columns, excluding raw prices, price levels and absolute metadata.

**Exact API:** {py:obj}`features.pipeline.schema.select_obs_columns` · **Source:** [features/pipeline/schema.py:214](../../../../features/pipeline/schema.py#L214)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature matrix; it is not modified.
  raw_columns: Exact raw column names to drop.
  observation_feature_allowlist: Optional exact ordered subset of sequence feature columns.
  ```

- **Returns:**

  ```text
  The selected numeric columns, or exactly the allowlisted columns in the allowlist order.
  ```

- **Raises:**

  ```text
  ValueError: If the allowlist is empty, has duplicates, or names a column that is not an
      observation column.
  ```

**Observed usage:**

1. [test fixture: `test_entry_ideas_are_multi_hot_and_keep_source_timeframes`](../../../../tests/unit/features/test_entry_ideas.py#L59)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        }
    )

    ideas = build_entry_idea_features(source)
    context = entry_idea_context(pd.concat([source, ideas], axis=1).iloc[0], 1)
    model_features = select_obs_columns(ideas)

    assert ideas.loc[0, "entry_idea_long_count"] == 4.0
    assert ideas.loc[0, "entry_idea_overlap_long"] == 1.0
    assert set(ideas.columns).issubset(model_features.columns)
    assert context["ideas"] == ["po3", "order_block", "standard_deviation", "fvg_retest"]
# … caller assertions omitted …
```

2. [test fixture: `test_m1_fvg_signals_are_readable_under_the_unprefixed_primary_names`](../../../../tests/unit/features/test_feature_matrix_builder_remaining_contracts.py#L189)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_m1_fvg_signals_are_readable_under_the_unprefixed_primary_names() -> None:
    primary = _primary_with_daily_sessions()
    cfg = load_config(config_path="config/base/default.yaml")
    cfg.features.htf_timeframes = []
    cfg.features.include_fvg_ifvg = True

    features = build_features(primary, cfg=cfg, force=True)

    for name in ("fvg_retest_bull", "fvg_bear_active", "fvg_bull_low"):
        pd.testing.assert_series_equal(features[name], features[f"M1_{name}"], check_names=False)
    observed = set(map(str, select_obs_columns(features).columns))
    assert not observed & {"fvg_retest_bull", "fvg_bear_active", "fvg_bull_low"}
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `select_legacy_obs_columns`

**Kind:** function · **Status:** compatibility-only · **Owner:** `features.pipeline.schema`

**Purpose:** Reproduce the pre-sequence-schema observation filter for explicit legacy replay.

**Exact API:** {py:obj}`features.pipeline.schema.select_legacy_obs_columns` · **Source:** [features/pipeline/schema.py:186](../../../../features/pipeline/schema.py#L186)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature matrix; it is not modified.
  raw_columns: Exact raw column names to drop; columns that match a raw multi-timeframe stem
      are dropped as well.
  ```

- **Returns:**

  ```text
  Numeric columns that remain after the drops.
  ```

**Observed usage:**

1. [production caller: `select_obs_columns`](../../../../features/pipeline/schema.py#L236)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    legacy = select_legacy_obs_columns(features, raw_columns)
    metadata_cols = [
        str(column)
        for column in legacy.columns
        if str(column).endswith(OBSERVATION_METADATA_SUFFIXES)
    ]
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `select_obs_columns`

**Kind:** function · **Status:** stable · **Owner:** `features.pipeline.schema`

**Purpose:** Select model columns, excluding raw prices, price levels and absolute metadata.

**Exact API:** {py:obj}`features.pipeline.schema.select_obs_columns` · **Source:** [features/pipeline/schema.py:214](../../../../features/pipeline/schema.py#L214)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature matrix; it is not modified.
  raw_columns: Exact raw column names to drop.
  observation_feature_allowlist: Optional exact ordered subset of sequence feature columns.
  ```

- **Returns:**

  ```text
  The selected numeric columns, or exactly the allowlisted columns in the allowlist order.
  ```

- **Raises:**

  ```text
  ValueError: If the allowlist is empty, has duplicates, or names a column that is not an
      observation column.
  ```

**Observed usage:**

1. [test fixture: `test_entry_ideas_are_multi_hot_and_keep_source_timeframes`](../../../../tests/unit/features/test_entry_ideas.py#L59)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        }
    )

    ideas = build_entry_idea_features(source)
    context = entry_idea_context(pd.concat([source, ideas], axis=1).iloc[0], 1)
    model_features = select_obs_columns(ideas)

    assert ideas.loc[0, "entry_idea_long_count"] == 4.0
    assert ideas.loc[0, "entry_idea_overlap_long"] == 1.0
    assert set(ideas.columns).issubset(model_features.columns)
    assert context["ideas"] == ["po3", "order_block", "standard_deviation", "fvg_retest"]
# … caller assertions omitted …
```

2. [test fixture: `test_m1_fvg_signals_are_readable_under_the_unprefixed_primary_names`](../../../../tests/unit/features/test_feature_matrix_builder_remaining_contracts.py#L189)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_m1_fvg_signals_are_readable_under_the_unprefixed_primary_names() -> None:
    primary = _primary_with_daily_sessions()
    cfg = load_config(config_path="config/base/default.yaml")
    cfg.features.htf_timeframes = []
    cfg.features.include_fvg_ifvg = True

    features = build_features(primary, cfg=cfg, force=True)

    for name in ("fvg_retest_bull", "fvg_bear_active", "fvg_bull_low"):
        pd.testing.assert_series_equal(features[name], features[f"M1_{name}"], check_names=False)
    observed = set(map(str, select_obs_columns(features).columns))
    assert not observed & {"fvg_retest_bull", "fvg_bear_active", "fvg_bull_low"}
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
