# Evaluation · `market_data.splits.walkforward`

This page contains 2 public callable records owned by `market_data.splits.walkforward`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `WFSplit`

**Kind:** class · **Status:** stable · **Owner:** `market_data.splits.walkforward`

**Purpose:** Indices and metadata for one purged walk-forward fold.

**Exact API:** {py:obj}`market_data.splits.walkforward.WFSplit` · **Source:** [market_data/splits/walkforward.py:22](../../../../market_data/splits/walkforward.py#L22)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `purged_walk_forward`](../../../../market_data/splits/walkforward.py#L89)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        train_end = test_start - embargo_bars
        train_end_purged = max(0, train_end - purge_effective)

        train_idx = np.arange(0, train_end_purged)
        test_idx = np.arange(test_start, test_end)
        yield WFSplit(train_idx=train_idx, test_idx=test_idx, fold=fold)
```

2. [production caller: `purged_walk_forward_legacy`](../../../../market_data/splits/walkforward.py#L144)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        test_idx = np.arange(test_start, test_end)

        if len(test_idx) == 0:
            continue

        yield WFSplit(train_idx=train_idx, test_idx=test_idx, fold=fold)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `purged_walk_forward`

**Kind:** function · **Status:** stable · **Owner:** `market_data.splits.walkforward`

**Purpose:** Yield expanding walk-forward splits with non-overlapping test folds.

**Exact API:** {py:obj}`market_data.splits.walkforward.purged_walk_forward` · **Source:** [market_data/splits/walkforward.py:36](../../../../market_data/splits/walkforward.py#L36)

**Inputs and outputs:**

- **Args:**

  ```text
  n: Total number of samples.
  n_splits: Number of folds.
  test_size: Fraction of ``n`` used as the combined test budget.
  purge_bars: Bars removed from the end of train (feature lookback).
  embargo_bars: Extra gap between train end and test start.
  label_horizon: Extra purge bars for label/episode horizon (added to ``purge_bars``).
  ```

- **Returns:**

  ```text
  Lazy ``Generator[WFSplit, None, None]``; it returns no final value. The splits are
  described under ``Yields``.
  ```

- **Yields:**

  ```text
  :class:`WFSplit` per fold, in chronological order. Nothing is yielded when ``n_splits``
  or ``test_size`` is not positive, ``n`` is not positive, or the leading train region is
  shorter than the purge plus embargo.
  ```

**Observed usage:**

1. [test fixture: `test_purge_and_embargo_guarantees_of_the_existing_splitter`](../../../../tests/unit/features/test_feature_registry_values.py#L215)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_purge_and_embargo_guarantees_of_the_existing_splitter(bars) -> None:
    purge, embargo, horizon = 60, 20, 5
    splits = list(
        purged_walk_forward(
            len(bars),
            n_splits=4,
            test_size=0.2,
            purge_bars=purge,
            embargo_bars=embargo,
            label_horizon=horizon,
        )
    )
    assert len(splits) == 4
    seen: list[Any] = []
    for split in splits:
        gap = int(split.test_idx.min()) - int(split.train_idx.max()) - 1
# … caller assertions omitted …
```

2. [test fixture: `test_purged_walk_forward_yields_expected_splits`](../../../../tests/unit/market_data/test_walkforward.py#L16)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_purged_walk_forward_yields_expected_splits() -> None:
    splits = list(purged_walk_forward(n=1000, n_splits=5))
    assert len(splits) == 5

    for split in splits:
        assert isinstance(split, WFSplit)
        assert split.fold >= 0
        assert len(split.train_idx) > 0
        assert len(split.test_idx) > 0
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
