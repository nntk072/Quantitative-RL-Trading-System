# Features · `microstructure.book`

This page contains 3 public callable records owned by `features.microstructure.book`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `Mbp10FeatureStream`

**Kind:** class · **Status:** stable · **Owner:** `features.microstructure.book`

**Purpose:** Incremental state for complete, ordered MBP-10 source-record groups.

**Exact API:** {py:obj}`features.microstructure.book.Mbp10FeatureStream` · **Source:** [features/microstructure/book.py:348](../../../../features/microstructure/book.py#L348)

**Observed usage:**

1. [test fixture: `test_mbp10_batch_and_stream_updates_produce_identical_features`](../../../../tests/unit/features/test_mbp10_microstructure.py#L202)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_mbp10_batch_and_stream_updates_produce_identical_features() -> None:
    groups = [
        _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8)),
        _two_level_snapshot(1, 101, 2_000, bid0=(101, 12), ask0=(102, 10)),
    ]
    expected = build_mbp10_features(_events(*groups), futures_identity=_identity())
    stream = Mbp10FeatureStream(futures_identity=_identity())
    actual = pd.concat([stream.update(_events(group)) for group in groups], ignore_index=True)
    pd.testing.assert_frame_equal(expected, actual)
```

2. [test fixture: `test_mbp10_failed_batch_does_not_mutate_stream_state`](../../../../tests/unit/features/test_mbp10_microstructure.py#L225)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_mbp10_failed_batch_does_not_mutate_stream_state() -> None:
    stream = Mbp10FeatureStream(futures_identity=_identity())
    baseline = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    stream.update(_events(baseline))
    valid = _two_level_snapshot(1, 101, 1_200, bid0=(101, 11), ask0=(102, 8))
    invalid = _two_level_snapshot(2, 102, 1_300, bid0=(102, 12), ask0=(103, 8))
    invalid[0] = {
        **invalid[0],
        "event_index": cast(int, invalid[0]["event_index"]) + 5,
    }
    with pytest.raises(ValueError, match="slot"):
        stream.update(_events(valid, invalid))
    recovery = _two_level_snapshot(3, 103, 1_500, bid0=(100, 10), ask0=(102, 8))
    recovered = stream.update(_events(recovery))
    assert recovered.iloc[0]["ofi_bid"] == 0
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `build_mbp10_features`

**Kind:** function · **Status:** stable · **Owner:** `features.microstructure.book`

**Purpose:** Build an opt-in feature frame from complete MBP-10 snapshot and reset events.

**Exact API:** {py:obj}`features.microstructure.book.build_mbp10_features` · **Source:** [features/microstructure/book.py:436](../../../../features/microstructure/book.py#L436)

**Inputs and outputs:**

- **Args:**

  ```text
  events: Arrow depth-event table grouped by the Databento MBP-10 record index.
  futures_identity: Contract mapping, selected calendar revision, roll rule, and ledger digest.
  ```

- **Returns:**

  ```text
  Versioned DataFrame with one row per atomic snapshot/reset and explicit missing masks.
  ```

- **Raises:**

  ```text
  ValueError: If the table is malformed or contains deltas, MBO rows, or other channels.
  ```

**Observed usage:**

1. [test fixture: `test_mbp10_snapshot_rows_publish_one_atomic_feature_state`](../../../../tests/unit/features/test_mbp10_microstructure.py#L109)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_mbp10_snapshot_rows_publish_one_atomic_feature_state() -> None:
    first = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8), bid1=None, ask1=None)
    result = build_mbp10_features(_events(first), futures_identity=_identity())
    assert len(result) == 1
    assert result.iloc[0]["available_at_ns"] == 1_000
    assert result.iloc[0]["bid_price_ticks_0"] == 100
    assert result.iloc[0]["ask_price_ticks_0"] == 102
```

2. [test fixture: `test_mbp10_ofi_mlofi_and_microprice_match_hand_computation`](../../../../tests/unit/features/test_mbp10_microstructure.py#L124)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        0, 100, 1_000, bid0=(100, 10), ask0=(102, 8), bid1=(99, 5), ask1=(103, 6)
    )
    current = _two_level_snapshot(
        1, 101, 2_000, bid0=(101, 12), ask0=(102, 10), bid1=(99, 5), ask1=(103, 6)
    )
    result = build_mbp10_features(_events(previous, current), futures_identity=_identity())
    row = result.iloc[1]
    assert row["ofi_bid"] == 12
    assert row["ofi_ask"] == -2
    assert row["mlofi_bid_0"] == pytest.approx(12 / (12 + 5))
    assert row["mlofi_bid_1"] == pytest.approx(0 / (12 + 5))
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `Mbp10FeatureStream.update`

**Kind:** method · **Status:** stable · **Owner:** `features.microstructure.book`

**Purpose:** Apply complete snapshot/reset groups and return one feature row per group.

**Exact API:** {py:obj}`features.microstructure.book.Mbp10FeatureStream.update` · **Source:** [features/microstructure/book.py:365](../../../../features/microstructure/book.py#L365)

**Inputs and outputs:**

- **Args:**

  ```text
  events: Depth events containing only complete MBP-10 source-record groups.
  ```

- **Returns:**

  ```text
  Versioned feature rows ordered by availability.
  ```

- **Raises:**

  ```text
  ValueError: If rows are malformed, deltas, MBO rows, or non-MBP-10 channels.
  ```

**Observed usage:**

1. [test fixture: `test_mbp10_batch_and_stream_updates_produce_identical_features`](../../../../tests/unit/features/test_mbp10_microstructure.py#L203)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_mbp10_batch_and_stream_updates_produce_identical_features() -> None:
    groups = [
        _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8)),
        _two_level_snapshot(1, 101, 2_000, bid0=(101, 12), ask0=(102, 10)),
    ]
    expected = build_mbp10_features(_events(*groups), futures_identity=_identity())
    stream = Mbp10FeatureStream(futures_identity=_identity())
    actual = pd.concat([stream.update(_events(group)) for group in groups], ignore_index=True)
    pd.testing.assert_frame_equal(expected, actual)
```

2. [test fixture: `test_mbp10_failed_batch_does_not_mutate_stream_state`](../../../../tests/unit/features/test_mbp10_microstructure.py#L227)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_mbp10_failed_batch_does_not_mutate_stream_state() -> None:
    stream = Mbp10FeatureStream(futures_identity=_identity())
    baseline = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    stream.update(_events(baseline))
    valid = _two_level_snapshot(1, 101, 1_200, bid0=(101, 11), ask0=(102, 8))
    invalid = _two_level_snapshot(2, 102, 1_300, bid0=(102, 12), ask0=(103, 8))
    invalid[0] = {
        **invalid[0],
        "event_index": cast(int, invalid[0]["event_index"]) + 5,
    }
    with pytest.raises(ValueError, match="slot"):
        stream.update(_events(valid, invalid))
    recovery = _two_level_snapshot(3, 103, 1_500, bid0=(100, 10), ask0=(102, 8))
    recovered = stream.update(_events(recovery))
    assert recovered.iloc[0]["ofi_bid"] == 0
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
