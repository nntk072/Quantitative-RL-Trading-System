# Market data · `cache.bars`

This page contains 6 public callable records owned by `market_data.cache.bars`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `bar_cache_is_complete`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.bars`

**Purpose:** Check for a non-empty parquet and structurally valid completion manifest.

**Exact API:** {py:obj}`market_data.cache.bars.bar_cache_is_complete` · **Source:** [market_data/cache/bars.py:50](../../../../market_data/cache/bars.py#L50)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Path of the bar parquet file.
  ```

- **Returns:**

  ```text
  ``True`` only when the parquet matches its manifest and the identity and row-count checks
  pass; ``False`` otherwise.
  ```

**Observed usage:**

1. [test fixture: `test_bar_cache_write_failure_preserves_completed_cache`](../../../../tests/integration/test_bar_cache_manifest.py#L35)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "transform": BAR_CACHE_TRANSFORM_ID,
        "cache_id": "cache:original",
        "inputs": {},
    }
    write_bar_cache(cache_path, original, identity)
    assert bar_cache_is_complete(cache_path)
    original_bytes = cache_path.read_bytes()
    manifest_path = Path(f"{cache_path}.manifest.json")
    original_manifest = manifest_path.read_bytes()

    def fail_parquet_write(self: pd.DataFrame, path: str | Path, **kwargs: object) -> None:
# … caller assertions omitted …
```

2. [test fixture: `test_failed_manifest_publish_cannot_reuse_replaced_parquet`](../../../../tests/integration/test_bar_cache_manifest.py#L68)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "transform": BAR_CACHE_TRANSFORM_ID,
        "cache_id": "cache:manifest-failure",
        "inputs": {},
    }
    write_bar_cache(cache_path, original, identity)
    assert bar_cache_is_complete(cache_path)

    def fail_manifest_write(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated interrupted manifest publish")

    monkeypatch.setattr("market_data.cache.storage.write_json_atomic", fail_manifest_write)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `bar_cache_manifest_path`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.bars`

**Purpose:** Return the completion manifest path associated with a bar parquet.

**Exact API:** {py:obj}`market_data.cache.bars.bar_cache_manifest_path` · **Source:** [market_data/cache/bars.py:38](../../../../market_data/cache/bars.py#L38)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Path of the bar parquet file.
  ```

- **Returns:**

  ```text
  The manifest path, ``<cache_path>.manifest.json``.
  ```

**Observed usage:**

1. [test fixture: `fake_run_pipeline`](../../../../tests/unit/experiments/test_triton_prebuild_cache.py#L60)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        / dataset_name
                        / f"{symbol}_{timeframe}_{BAR_CACHE_VERSION}.parquet"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"prepared")
                    bar_cache_manifest_path(path).write_text(
                        json.dumps(
                            {
                                "identity": {
                                    "schema_version": BAR_CACHE_MANIFEST_SCHEMA_VERSION,
                                    "transform": BAR_CACHE_TRANSFORM_ID,
# … caller assertions omitted …
```

2. [production caller: `bar_cache_is_complete`](../../../../market_data/cache/bars.py#L65)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def bar_cache_is_complete(cache_path: str | Path) -> bool:
    if not parquet_cache_is_complete(cache_path):
        return False
    manifest = json.loads(bar_cache_manifest_path(cache_path).read_text(encoding="utf-8"))
    return bool(
        manifest["identity"].get("schema_version") == BAR_CACHE_MANIFEST_SCHEMA_VERSION
        and manifest["identity"].get("transform") == BAR_CACHE_TRANSFORM_ID
        and manifest["row_count"] > 0
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `bar_cache_path`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.bars`

**Purpose:** Build the canonical bar-cache parquet path from its semantic cache version.

**Exact API:** {py:obj}`market_data.cache.bars.bar_cache_path` · **Source:** [market_data/cache/bars.py:23](../../../../market_data/cache/bars.py#L23)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_dir: Directory that holds bar-cache parquet files.
  symbol: Instrument symbol embedded in the file name.
  timeframe: Bar timeframe label embedded in the file name.
  cache_version: Cache version tag embedded in the file name.
  ```

- **Returns:**

  ```text
  ``<cache_dir>/<symbol>_<timeframe>_<cache_version>.parquet``. No file is created or checked.
  ```

**Observed usage:**

1. [production caller: `run_pipeline`](../../../../market_data/loading/market_data_ingestion.py#L318)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            m1_full = add_session_id(
                m1_full, session_tz=session_tz, source_clock_model=source_clock_model
            )
            for tf in cfg.data.timeframes:
                tf = str(tf)
                cp = bar_cache_path(part_cache, str(symbol), tf, BAR_CACHE_VERSION)
                native_file = timeframe_files.get(tf, {}).get(symbol)
                cache_identity = None
                source_path = m1_path
                if tf != "M1" and native_file:
                    source_path = root / str(native_file)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `build_bar_cache_identity`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.bars`

**Purpose:** Describe every source and configuration input that changes cached bars.

**Exact API:** {py:obj}`market_data.cache.bars.build_bar_cache_identity` · **Source:** [market_data/cache/bars.py:73](../../../../market_data/cache/bars.py#L73)

**Inputs and outputs:**

- **Args:**

  ```text
  dataset_id: Identifier of the source dataset.
  symbol: Instrument symbol.
  timeframe: Bar timeframe label.
  source_identity: Identity of the source bytes the bars were built from.
  timezone: Timezone label used to interpret source timestamps.
  session_timezone: IANA timezone used for session labels.
  source_clock_model: Interpretation of source timestamp wall labels.
  ny_session_end: New York session end label that fixes the session boundary.
  timestamp_convention: Convention the bar timestamps follow (for example open or close).
  price_grid_identity: Identity of the price grid applied to the bars, or ``None`` if none.
  start_inclusive: Optional first local calendar date included in the cache.
  end_inclusive: Optional last local calendar date included in the cache.
  ```

- **Returns:**

  ```text
  Mapping with ``schema_version``, ``transform``, ``cache_id`` and the ``inputs`` that were
  hashed into the id.
  ```

**Observed usage:**

1. [production caller: `run_pipeline`](../../../../market_data/loading/market_data_ingestion.py#L344)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        source_identity = f"native:{input_hash(source_path)}{grid_identity}"
                    else:
                        source_identity = (
                            f"derived-from-M1:{input_hash(source_path)}:{tf}{grid_identity}"
                        )
                    cache_identity = build_bar_cache_identity(
                        dataset_id=dataset_name,
                        symbol=str(symbol),
                        timeframe=tf,
                        source_identity=source_identity,
                        timezone=tz,
                        session_timezone=session_tz,
                        source_clock_model=source_clock_model,
                        ny_session_end=ny_end,
                        timestamp_convention=timestamp_convention,
                        start_inclusive=str(start_date) if start_date else None,
                        end_inclusive=str(source_end_date) if source_end_date else None,
                        price_grid_identity=(
                            price_grid_identity(grid_increment)
                            if grid_increment is not None
                            else None
                        ),
                    )
                cached_frame = (
                    None if force or cache_identity is None else load_bar_cache(cp, cache_identity)
                )
                if cached_frame is not None:
                    df = cached_frame
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `load_bar_cache`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.bars`

**Purpose:** Load a complete bar cache only when its semantic identity and shape match.

**Exact API:** {py:obj}`market_data.cache.bars.load_bar_cache` · **Source:** [market_data/cache/bars.py:138](../../../../market_data/cache/bars.py#L138)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Path of the bar parquet file.
  expected_identity: Identity mapping the stored manifest must equal exactly.
  ```

- **Returns:**

  ```text
  The cached frame, or ``None`` when the cache is missing, incomplete, has a different
  identity, or its index is not strictly increasing and unique.
  ```

**Observed usage:**

1. [test fixture: `test_bar_cache_write_failure_preserves_completed_cache`](../../../../tests/integration/test_bar_cache_manifest.py#L50)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        write_bar_cache(cache_path, original.assign(close=[0.0, 0.0]), {"cache_id": "new"})

    assert cache_path.read_bytes() == original_bytes
    assert manifest_path.read_bytes() == original_manifest
    assert bar_cache_is_complete(cache_path)
    loaded = load_bar_cache(cache_path, identity)
    assert loaded is not None
    pd.testing.assert_frame_equal(loaded, original, check_freq=False)
```

2. [test fixture: `test_failed_manifest_publish_cannot_reuse_replaced_parquet`](../../../../tests/integration/test_bar_cache_manifest.py#L78)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    monkeypatch.setattr("market_data.cache.storage.write_json_atomic", fail_manifest_write)
    with pytest.raises(OSError, match="interrupted manifest"):
        write_bar_cache(cache_path, original.assign(close=[90.0, 91.0]), identity)

    assert not bar_cache_is_complete(cache_path)
    assert load_bar_cache(cache_path, identity) is None
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `write_bar_cache`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.bars`

**Purpose:** Atomically publish a bar parquet cache, then its completion manifest.

**Exact API:** {py:obj}`market_data.cache.bars.write_bar_cache` · **Source:** [market_data/cache/bars.py:154](../../../../market_data/cache/bars.py#L154)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Destination parquet path.
  frame: Bars to write; the index is stored. A later load rejects the cache unless the index
      is unique and ascending.
  identity: Identity mapping recorded in the manifest.
  ```

- **Returns:**

  ```text
  The parquet path that was written.
  ```

- **Raises:**

  ```text
  ValueError: If ``frame`` is empty.
  ```

**Observed usage:**

1. [test fixture: `test_bar_cache_write_failure_preserves_completed_cache`](../../../../tests/integration/test_bar_cache_manifest.py#L34)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "schema_version": BAR_CACHE_MANIFEST_SCHEMA_VERSION,
        "transform": BAR_CACHE_TRANSFORM_ID,
        "cache_id": "cache:original",
        "inputs": {},
    }
    write_bar_cache(cache_path, original, identity)
    assert bar_cache_is_complete(cache_path)
    original_bytes = cache_path.read_bytes()
    manifest_path = Path(f"{cache_path}.manifest.json")
    original_manifest = manifest_path.read_bytes()

# … caller assertions omitted …
```

2. [test fixture: `test_failed_manifest_publish_cannot_reuse_replaced_parquet`](../../../../tests/integration/test_bar_cache_manifest.py#L67)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "schema_version": BAR_CACHE_MANIFEST_SCHEMA_VERSION,
        "transform": BAR_CACHE_TRANSFORM_ID,
        "cache_id": "cache:manifest-failure",
        "inputs": {},
    }
    write_bar_cache(cache_path, original, identity)
    assert bar_cache_is_complete(cache_path)

    def fail_manifest_write(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated interrupted manifest publish")

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
