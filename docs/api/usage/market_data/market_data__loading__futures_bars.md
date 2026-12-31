# Market data · `loading.futures_bars`

This page contains 2 public callable records owned by `market_data.loading.futures_bars`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `VerifiedFuturesMinuteBars`

**Kind:** class · **Status:** stable · **Owner:** `market_data.loading.futures_bars`

**Purpose:** Manifest-verified futures bars and the identities used to read them.

**Exact API:** {py:obj}`market_data.loading.futures_bars.VerifiedFuturesMinuteBars` · **Source:** [market_data/loading/futures_bars.py:21](../../../../market_data/loading/futures_bars.py#L21)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `load_verified_futures_minute_bars`](../../../../market_data/loading/futures_bars.py#L142)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    available_at = pd.Series(
        pd.to_datetime(rows["available_at"], utc=True).array,
        index=frame.index,
        name="available_at",
    )
    return VerifiedFuturesMinuteBars(
        dataset=dataset,
        manifest_sha256=dataset.identity,
        futures_feature_identity=dataset.futures_feature_identity,
        roll_opportunity_witnesses=dataset.roll_opportunity_witnesses,
        available_at=available_at,
        bars=frame,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `load_verified_futures_minute_bars`

**Kind:** function · **Status:** stable · **Owner:** `market_data.loading.futures_bars`

**Purpose:** Read exact-tick futures bars after verifying their manifest and all listed bytes.

**Exact API:** {py:obj}`market_data.loading.futures_bars.load_verified_futures_minute_bars` · **Source:** [market_data/loading/futures_bars.py:42](../../../../market_data/loading/futures_bars.py#L42)

**Inputs and outputs:**

- **Args:**

  ```text
  root: Published dataset directory named by its manifest SHA-256.
  instrument_master: Effective-dated specifications used to convert price ticks; its
      semantic content hash must equal the manifest's instrument-master hash.
  expected_manifest_sha256: Required lowercase SHA-256 digest for the exact manifest the
      caller intends to consume.
  expected_futures_feature_identity: Optional identity that must match the manifest before
      its partitions are read.
  ```

- **Returns:**

  ```text
  VerifiedFuturesMinuteBars containing the resolved dataset, exact manifest identity,
  feature identity, UTC-indexed source availability, and M1 OHLCV data with exact ticks.
  ```

- **Raises:**

  ```text
  TypeError: If ``instrument_master`` is not an InstrumentMaster.
  ValueError: If the expected digest is malformed, dataset or instrument identities differ,
      the dataset is not a feature-identified futures-bar dataset, or its bars have mixed or
      invalid identity/order.
  DatasetResolutionError: If the manifest or any listed partition fails resolution or
      content verification.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = load_verified_futures_minute_bars(root=..., instrument_master=..., expected_manifest_sha256=..., expected_futures_feature_identity=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
