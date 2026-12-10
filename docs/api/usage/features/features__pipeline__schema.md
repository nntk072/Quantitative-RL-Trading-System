# Features · `pipeline.schema`

This page contains 4 public callable records owned by `features.pipeline.schema`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `select_legacy_obs_columns`

**Kind:** function · **Status:** compatibility-only · **Owner:** `features.pipeline.schema`

**Purpose:** Reproduce the pre-sequence-schema observation filter for explicit legacy replay.

**Exact API:** {py:obj}`features.pipeline.schema.select_legacy_obs_columns` · **Source:** [features/pipeline/schema.py:175](../../../../features/pipeline/schema.py#L175)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature values supplied to the operation.
  raw_columns: Items supplied for the raw columns, in input order.
  ```

- **Returns:**

  ```text
  DataFrame returned by ``select_legacy_obs_columns``.
  ```

**Observed usage:**

1. [production caller: `select_obs_columns`](../../../../features/pipeline/schema.py#L217)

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

**Exact API:** {py:obj}`features.pipeline.schema.select_obs_columns` · **Source:** [features/pipeline/schema.py:202](../../../../features/pipeline/schema.py#L202)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature values supplied to the operation.
  raw_columns: Items supplied for the raw columns, in input order.
  observation_feature_allowlist: Optional exact ordered subset of sequence feature columns.
  ```

- **Returns:**

  ```text
  DataFrame returned by ``select_obs_columns``.
  ```

**Observed usage:**

1. [test fixture: `test_entry_ideas_are_multi_hot_and_keep_source_timeframes`](../../../../tests/unit/features/test_entry_ideas.py#L55)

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

2. [test fixture: `test_obs_columns_rejects_empty_or_duplicate_allowlist`](../../../../tests/unit/features/test_fold_normalize.py#L190)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_obs_columns_rejects_empty_or_duplicate_allowlist() -> None:
    from features.pipeline.schema import select_obs_columns

    frame = pd.DataFrame({"open": [1.0], "close": [1.0]})
    with pytest.raises(ValueError, match="non-empty and unique"):
        select_obs_columns(frame, [], observation_feature_allowlist=[])
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `select_legacy_obs_columns`

**Kind:** function · **Status:** compatibility-only · **Owner:** `features.pipeline.schema`

**Purpose:** Reproduce the pre-sequence-schema observation filter for explicit legacy replay.

**Exact API:** {py:obj}`features.pipeline.schema.select_legacy_obs_columns` · **Source:** [features/pipeline/schema.py:175](../../../../features/pipeline/schema.py#L175)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature values supplied to the operation.
  raw_columns: Items supplied for the raw columns, in input order.
  ```

- **Returns:**

  ```text
  DataFrame returned by ``select_legacy_obs_columns``.
  ```

**Observed usage:**

1. [production caller: `select_obs_columns`](../../../../features/pipeline/schema.py#L217)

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

**Exact API:** {py:obj}`features.pipeline.schema.select_obs_columns` · **Source:** [features/pipeline/schema.py:202](../../../../features/pipeline/schema.py#L202)

**Inputs and outputs:**

- **Args:**

  ```text
  features: Feature values supplied to the operation.
  raw_columns: Items supplied for the raw columns, in input order.
  observation_feature_allowlist: Optional exact ordered subset of sequence feature columns.
  ```

- **Returns:**

  ```text
  DataFrame returned by ``select_obs_columns``.
  ```

**Observed usage:**

1. [test fixture: `test_entry_ideas_are_multi_hot_and_keep_source_timeframes`](../../../../tests/unit/features/test_entry_ideas.py#L55)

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

2. [test fixture: `test_obs_columns_rejects_empty_or_duplicate_allowlist`](../../../../tests/unit/features/test_fold_normalize.py#L190)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_obs_columns_rejects_empty_or_duplicate_allowlist() -> None:
    from features.pipeline.schema import select_obs_columns

    frame = pd.DataFrame({"open": [1.0], "close": [1.0]})
    with pytest.raises(ValueError, match="non-empty and unique"):
        select_obs_columns(frame, [], observation_feature_allowlist=[])
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
