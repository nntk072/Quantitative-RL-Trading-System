# Market data · `cache.ticks`

This page contains 5 public callable records owned by `market_data.cache.ticks`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_tick_cache_identity`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.ticks`

**Purpose:** Identify source bytes and every setting that changes a TickBook.

**Exact API:** {py:obj}`market_data.cache.ticks.build_tick_cache_identity` · **Source:** [market_data/cache/ticks.py:35](../../../../market_data/cache/ticks.py#L35)

**Inputs and outputs:**

- **Args:**

  ```text
  source_path: Tick source file; stored as its resolved absolute path.
  source_sha256: Content hash of the source file.
  timezone: Timezone label used to interpret source timestamps.
  source_clock_model: Optional source-wall-clock interpretation model.
  session_start: Session start label applied when building the book, or ``None``.
  session_end: Session end label applied when building the book, or ``None``.
  price_grid_identity: Identity of the price grid applied to quotes.
  cache_version: Cache version tag.
  start_inclusive: Optional first local calendar date included in the cache.
  end_inclusive: Optional last local calendar date included in the cache.
  ```

- **Returns:**

  ```text
  Mapping with ``schema_version``, ``transform``, ``cache_id`` and the ``inputs`` that were
  hashed into the id.
  ```

**Observed usage:**

1. [production caller: `build_tick_book`](../../../../market_data/loading/ticks.py#L1379)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        cutoff_end = source_timestamp(cutoff_end)
    if cache_path:
        if diagnostics is not None:
            raise ValueError("pass cache_path=None when collecting TickBook build diagnostics")
        cache_path = Path(cache_path)
        cache_identity = build_tick_cache_identity(
            source_path=path,
            source_sha256=file_sha256(path),
            timezone=tz,
            source_clock_model=source_clock_model,
            session_start=session_start,
            session_end=session_end,
            price_grid_identity=price_grid_identity(price_grid_increment),
            cache_version=TICK_CACHE_VERSION,
            start_inclusive=start_inclusive,
            end_inclusive=end_date,
        )
        cached_frame = None if force else load_tick_cache(cache_path, cache_identity)
        if cached_frame is not None:
            log.info("Loading tick cache: %s", cache_path)
            return TickBook(
                cast(np.ndarray[Any, Any], cached_frame["ts_ns"].to_numpy()),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `load_tick_cache`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.ticks`

**Purpose:** Load a tick cache only when its semantic identity and timestamp order match.

**Exact API:** {py:obj}`market_data.cache.ticks.load_tick_cache` · **Source:** [market_data/cache/ticks.py:114](../../../../market_data/cache/ticks.py#L114)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Path of the tick parquet file.
  expected_identity: Identity mapping the stored manifest must equal exactly.
  ```

- **Returns:**

  ```text
  The cached frame, or ``None`` when the cache is missing, incomplete, has a different
  identity, or ``ts_ns`` is not non-decreasing.
  ```

**Observed usage:**

1. [production caller: `build_tick_book`](../../../../market_data/loading/ticks.py#L1391)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            price_grid_identity=price_grid_identity(price_grid_increment),
            cache_version=TICK_CACHE_VERSION,
            start_inclusive=start_inclusive,
            end_inclusive=end_date,
        )
        cached_frame = None if force else load_tick_cache(cache_path, cache_identity)
        if cached_frame is not None:
            log.info("Loading tick cache: %s", cache_path)
            return TickBook(
                cast(np.ndarray[Any, Any], cached_frame["ts_ns"].to_numpy()),
                cast(np.ndarray[Any, Any], cached_frame["bid"].to_numpy()),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `tick_cache_is_complete`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.ticks`

**Purpose:** Check that a tick parquet has its semantic completion manifest.

**Exact API:** {py:obj}`market_data.cache.ticks.tick_cache_is_complete` · **Source:** [market_data/cache/ticks.py:95](../../../../market_data/cache/ticks.py#L95)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Path of the tick parquet file.
  ```

- **Returns:**

  ```text
  ``True`` when the parquet matches its manifest and the manifest identity carries the
  current tick-cache schema version and transform id; ``False`` otherwise.
  ```

**Observed usage:**

1. [test fixture: `test_tick_cache_requires_complete_manifest_and_quote_columns`](../../../../tests/unit/market_data/test_ticks.py#L1747)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_tick_cache_requires_complete_manifest_and_quote_columns(tmp_path: Path) -> None:
    cache_path = tmp_path / "ticks.parquet"

    assert not tick_cache_is_complete(cache_path)
    with pytest.raises(ValueError, match="missing columns"):
        write_tick_cache(cache_path, pd.DataFrame({"bid": [100.0]}), {"cache_id": "x"})
```

2. [production caller: `main`](../../../../market_data/commands/prebuild_experiment_run_cache.py#L242)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        / (str(dataset_name) if dataset_name is not None else "")
        / tick_cache_filename(symbol, grid_increment, TICK_CACHE_VERSION)
        for dataset_name in cache_sets
        for symbol in cfg.data.symbols
    ]
    missing_ticks = [str(path) for path in tick_cache_paths if not tick_cache_is_complete(path)]
    if missing_ticks:
        raise RuntimeError(f"tick cache build left missing/empty outputs: {missing_ticks}")

    summary = {
        "cache_dir": str(cache_dir.resolve()),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `tick_cache_manifest_path`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.ticks`

**Purpose:** Return the completion manifest path associated with a tick parquet.

**Exact API:** {py:obj}`market_data.cache.ticks.tick_cache_manifest_path` · **Source:** [market_data/cache/ticks.py:23](../../../../market_data/cache/ticks.py#L23)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Path of the tick parquet file.
  ```

- **Returns:**

  ```text
  The manifest path, ``<cache_path>.manifest.json``.
  ```

**Observed usage:**

1. [production caller: `tick_cache_is_complete`](../../../../market_data/cache/ticks.py#L107)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def tick_cache_is_complete(cache_path: str | Path) -> bool:
    if not parquet_cache_is_complete(cache_path):
        return False
    manifest = json.loads(tick_cache_manifest_path(cache_path).read_text(encoding="utf-8"))
    return bool(
        manifest["identity"].get("schema_version") == TICK_CACHE_MANIFEST_SCHEMA_VERSION
        and manifest["identity"].get("transform") == TICK_CACHE_TRANSFORM_ID
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `write_tick_cache`

**Kind:** function · **Status:** stable · **Owner:** `market_data.cache.ticks`

**Purpose:** Atomically publish tick arrays and their semantic completion manifest.

**Exact API:** {py:obj}`market_data.cache.ticks.write_tick_cache` · **Source:** [market_data/cache/ticks.py:134](../../../../market_data/cache/ticks.py#L134)

**Inputs and outputs:**

- **Args:**

  ```text
  cache_path: Destination parquet path.
  frame: Tick frame with ``ts_ns``, ``bid`` and ``ask`` columns. The index is not stored.
  identity: Identity mapping recorded in the manifest.
  ```

- **Returns:**

  ```text
  The parquet path that was written.
  ```

- **Raises:**

  ```text
  ValueError: If ``frame`` lacks ``ts_ns``, ``bid`` or ``ask``, or is empty.
  ```

**Observed usage:**

1. [test fixture: `test_tick_cache_writer_rejects_empty_cache`](../../../../tests/unit/market_data/test_ticks.py#L1739)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_tick_cache_writer_rejects_empty_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "empty_ticks.parquet"
    empty = pd.DataFrame(
        {
            "ts_ns": pd.Series(dtype="int64"),
            "bid": pd.Series(dtype="float64"),
            "ask": pd.Series(dtype="float64"),
        }
    )

    with pytest.raises(ValueError, match="empty tick cache"):
        write_tick_cache(cache_path, empty, {"cache_id": "empty"})

    assert not cache_path.exists()
```

2. [test fixture: `test_tick_cache_requires_complete_manifest_and_quote_columns`](../../../../tests/unit/market_data/test_ticks.py#L1749)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_tick_cache_requires_complete_manifest_and_quote_columns(tmp_path: Path) -> None:
    cache_path = tmp_path / "ticks.parquet"

    assert not tick_cache_is_complete(cache_path)
    with pytest.raises(ValueError, match="missing columns"):
        write_tick_cache(cache_path, pd.DataFrame({"bid": [100.0]}), {"cache_id": "x"})
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
