# Features · `technical.swings`

This page contains 3 public callable records owned by `features.technical.swings`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `classify_structure`

**Kind:** function · **Status:** stable · **Owner:** `features.technical.swings`

**Purpose:** Classify accepted swings as HH/HL/LH/LL.

**Exact API:** {py:obj}`features.technical.swings.classify_structure` · **Source:** [features/technical/swings.py:224](../../../../features/technical/swings.py#L224)

**Inputs and outputs:**

- **Args:**

  ```text
  swings: Output of :func:`detect_swings`.
  ```

- **Returns:**

  ```text
  Frame with ``structure`` (string) plus one-hot HH/HL/LH/LL flags.
  ```

**Observed usage:**

1. [test fixture: `test_classify_structure_labels_new_highs_and_lows_against_prior_events`](../../../../tests/unit/features/test_pivots_swings.py#L48)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_classify_structure_labels_new_highs_and_lows_against_prior_events() -> None:
    result = classify_structure(_accepted_swings())

    assert result["structure"].tolist() == ["", "", "", "HH", "HL", "LH", "LL"]
    assert result["hh"].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert result["hl"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert result["lh"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert result["ll"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
```

2. [test fixture: `test_swing_features_are_causal`](../../../../tests/unit/features/test_pivots_swings.py#L259)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_swing_features_are_causal() -> None:
    bars = _pivot_bars()
    piv = detect_pivots(bars, left=2, right=2)
    swings = detect_swings(bars, piv, atr_mult=0.0)
    feat = swing_features(bars, swings, classify_structure(swings))
    trunc = bars.iloc[:8]
    piv_t = detect_pivots(trunc, left=2, right=2)
    sw_t = detect_swings(trunc, piv_t, atr_mult=0.0)
    feat_t = swing_features(trunc, sw_t, classify_structure(sw_t))
    overlap = feat_t.index[:6]
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `detect_pivots`

**Kind:** function · **Status:** stable · **Owner:** `features.technical.swings`

**Purpose:** Detect fractal pivots; features populate only from the confirmation bar.

**Exact API:** {py:obj}`features.technical.swings.detect_pivots` · **Source:** [features/technical/swings.py:26](../../../../features/technical/swings.py#L26)

**Inputs and outputs:**

- **Args:**

  ```text
  df: OHLC frame with a DatetimeIndex.
  left: Bars before the pivot that must be strictly lower/higher.
  right: Confirmation bars after the pivot.
  ```

- **Returns:**

  ```text
  Frame with pivot high/low event, price, extreme, and location columns.
  ```

**Observed usage:**

1. [test fixture: `_batch_swings`](../../../../tests/unit/features/test_streaming_swings.py#L134)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _batch_swings(bars: pd.DataFrame, left: int, right: int, atr_mult: float) -> pd.DataFrame:
    pivots = detect_pivots(bars, left=left, right=right)
    return detect_swings(bars, pivots, atr=atr(bars, period=14), atr_mult=atr_mult)
```

2. [test fixture: `test_pivots_equal_batch_on_synthetic`](../../../../tests/unit/features/test_streaming_swings.py#L142)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_pivots_equal_batch_on_synthetic(left: int, right: int, seed: int) -> None:
    bars = _synthetic(seed)
    batch = detect_pivots(bars, left=left, right=right)
    streamed = _streaming_pivot_frame(bars, left, right)
    pd.testing.assert_frame_equal(streamed, batch[list(PIVOT_COLUMNS)], check_exact=True)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`

## `detect_swings`

**Kind:** function · **Status:** stable · **Owner:** `features.technical.swings`

**Purpose:** ATR-filtered zigzag on confirmed pivots.

**Exact API:** {py:obj}`features.technical.swings.detect_swings` · **Source:** [features/technical/swings.py:86](../../../../features/technical/swings.py#L86)

**Inputs and outputs:**

- **Args:**

  ```text
  df: OHLC frame aligned with ``pivots``.
  pivots: Output of :func:`detect_pivots`.
  atr: ATR series; computed from ``df`` when None.
  atr_mult: Reversal threshold in ATR units.
  ```

- **Returns:**

  ```text
  Frame indexed like ``df`` with accepted swing events, prices, extremes and locations for
  highs
  and lows.
  ```

**Observed usage:**

1. [test fixture: `_batch_swings`](../../../../tests/unit/features/test_streaming_swings.py#L135)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _batch_swings(bars: pd.DataFrame, left: int, right: int, atr_mult: float) -> pd.DataFrame:
    pivots = detect_pivots(bars, left=left, right=right)
    return detect_swings(bars, pivots, atr=atr(bars, period=14), atr_mult=atr_mult)
```

2. [test fixture: `test_non_finite_atr_counts_as_zero_threshold`](../../../../tests/unit/features/test_streaming_swings.py#L176)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_non_finite_atr_counts_as_zero_threshold(atr_mult: float) -> None:
    bars = _synthetic(7)
    atr_values = atr(bars, period=14).copy()
    atr_values.iloc[::5] = np.nan
    batch = detect_swings(
        bars, detect_pivots(bars, left=3, right=3), atr=atr_values, atr_mult=atr_mult
    )
    streamed = run_streaming_swings(bars, atr_values, left=3, right=3, atr_mult=atr_mult)
    pd.testing.assert_frame_equal(streamed, batch[list(SWING_COLUMNS)], check_exact=True)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
