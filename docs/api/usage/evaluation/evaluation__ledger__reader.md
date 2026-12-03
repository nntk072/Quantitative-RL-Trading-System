# Evaluation · `ledger.reader`

This page contains 5 public callable records owned by `evaluation.ledger.reader`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `EpisodeLedger`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reader`

**Purpose:** An opened episode ledger whose manifest has been validated.

**Exact API:** {py:obj}`evaluation.ledger.reader.EpisodeLedger` · **Source:** [evaluation/ledger/reader.py:54](../../../../evaluation/ledger/reader.py#L54)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `open_episode_ledger`](../../../../evaluation/ledger/reader.py#L195)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    table_chunks: dict[str, tuple[LedgerChunk, ...]] = {}
    for name in LEDGER_TABLES:
        rows, chunks = _parse_table(name, tables[name])
        table_rows[name] = rows
        table_chunks[name] = chunks
    return EpisodeLedger(
        directory=root,
        spec=spec,
        breach_events_recorded=breach_recorded,
        trades_completion_marker_recorded=marker_recorded,
        identity=file_sha256(manifest_path),
        table_rows=table_rows,
        table_chunks=table_chunks,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `LedgerChunk`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reader`

**Purpose:** One verified-on-read Parquet chunk of a ledger table.

**Exact API:** {py:obj}`evaluation.ledger.reader.LedgerChunk` · **Source:** [evaluation/ledger/reader.py:39](../../../../evaluation/ledger/reader.py#L39)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `_parse_table`](../../../../evaluation/ledger/reader.py#L251)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        path, digest, count = entry.get("path"), entry.get("sha256"), entry.get("rows")
        if not isinstance(path, str) or not isinstance(digest, str):
            raise EpisodeLedgerError(f"table {name} chunk needs a path and sha256")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise EpisodeLedgerError(f"table {name} chunk rows must be a positive integer")
        chunks.append(LedgerChunk(relative_path=path, sha256=digest, rows=count))
    if sum(chunk.rows for chunk in chunks) != rows:
        raise EpisodeLedgerError(f"table {name} chunk rows do not sum to the declared total")
    return rows, tuple(chunks)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `open_episode_ledger`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.reader`

**Purpose:** Open a committed episode ledger and validate its manifest.

**Exact API:** {py:obj}`evaluation.ledger.reader.open_episode_ledger` · **Source:** [evaluation/ledger/reader.py:144](../../../../evaluation/ledger/reader.py#L144)

**Inputs and outputs:**

- **Args:**

  ```text
  directory: Ledger directory containing ``ledger.json``.
  ```

- **Returns:**

  ```text
  The opened ledger. Chunk bytes are verified lazily by ``iter_batches``.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the manifest is missing, is not the supported schema
      version, or has malformed fields.
  ```

**Observed usage:**

1. [test fixture: `_ledger`](../../../../tests/unit/market_data/test_dataset_quality_views.py#L407)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _ledger(directory: Path, equity: list[float | None], trades: list[dict[str, Any]]) -> Any:
    spec = EpisodeLedgerSpec(
        initial_balance=100.0,
        periods_per_year=252,
        n_sessions=1,
        n_breach_sessions=0,
        breach_count=0,
        completed_data_split=True,
        account_state_trace_complete=True,
    )
    write_episode_ledger(directory, spec, equity=equity, trades=trades, chunk_rows=3)
    return open_episode_ledger(directory)
```

2. [production caller: `store_ledger_blobs`](../../../../evaluation/ledger/blobs.py#L103)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def store_ledger_blobs(directory: str | Path, store: BlobStore) -> ArtifactRef:
    ledger = open_episode_ledger(directory)
    fingerprint = ledger_logical_fingerprint(ledger)
    manifest_ref = store.put_file(ledger.directory / MANIFEST_NAME, media_type=MANIFEST_MEDIA_TYPE)
    if manifest_ref.sha256 != ledger.identity:
        raise EpisodeLedgerError("ledger manifest changed while it was being stored")
    chunks = _store_chunks(ledger, store)
    index = LedgerBlobIndex(
        fingerprint=fingerprint,
        ledger_identity=ledger.identity,
        manifest_sha256=manifest_ref.sha256,
        chunks=chunks,
    )
    payload = json.dumps(index.to_payload(), sort_keys=True, separators=(",", ":"))
    return store.put_bytes(payload.encode("utf-8"), media_type=INDEX_MEDIA_TYPE)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `EpisodeLedger.iter_batches`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.ledger.reader`

**Purpose:** Stream one table as record batches after verifying each chunk.

**Exact API:** {py:obj}`evaluation.ledger.reader.EpisodeLedger.iter_batches` · **Source:** [evaluation/ledger/reader.py:76](../../../../evaluation/ledger/reader.py#L76)

**Inputs and outputs:**

- **Args:**

  ```text
  table: Logical table name, one of the ledger tables.
  batch_rows: Maximum rows decoded per batch, strictly positive.
  ```

- **Yields:**

  ```text
  Record batches in source order with the table's typed schema.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: On an unknown table, a missing or altered chunk, a schema
      or row-count mismatch, a non-contiguous index, or a table total mismatch.
  ```

**Observed usage:**

1. [production caller: `compact_episode_ledger`](../../../../evaluation/ledger/compaction.py#L77)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    root = new_ledger_directory(destination)
    layouts: dict[str, TableLayout] = {}
    for name in LEDGER_TABLES:
        writer = ChunkedTableWriter(root, name, chunk_rows=chunk_rows)
        for batch in original.iter_batches(name, batch_rows=batch_rows):
            writer.write(batch)
        layouts[name] = writer.close()
    write_committed_ledger(
        root,
        original.spec,
# … caller assertions omitted …
```

2. [production caller: `evaluate_episode_ledger`](../../../../evaluation/ledger/engine.py#L68)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    ledger = open_episode_ledger(directory)
    equity = EquityPathAccumulator(initial_balance=float(ledger.spec.initial_balance))
    for batch in ledger.iter_batches("equity", batch_rows=batch_rows):
        equity.add(float_column(batch, "equity"))

    trace = AccountTraceAccumulator()
    for batch in ledger.iter_batches("account_state"):
        trace.add(batch)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `EpisodeLedger.resolve_chunk`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.ledger.reader`

**Purpose:** Resolve a chunk path and refuse paths that leave the ledger directory.

**Exact API:** {py:obj}`evaluation.ledger.reader.EpisodeLedger.resolve_chunk` · **Source:** [evaluation/ledger/reader.py:123](../../../../evaluation/ledger/reader.py#L123)

**Inputs and outputs:**

- **Args:**

  ```text
  chunk: Declared chunk.
  ```

- **Returns:**

  ```text
  Absolute path of the chunk file.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the path is absolute, escapes the directory, or is missing.
  ```

**Observed usage:**

1. [production caller: `_store_chunks`](../../../../evaluation/ledger/blobs.py#L204)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    entries: list[BlobChunk] = []
    for name in LEDGER_TABLES:
        for chunk in ledger.table_chunks[name]:
            ref = store.put_file(ledger.resolve_chunk(chunk), media_type=CHUNK_MEDIA_TYPE)
            if ref.sha256 != chunk.sha256:
                raise EpisodeLedgerError(f"chunk checksum mismatch: {chunk.relative_path}")
            entries.append(
                BlobChunk(
                    table=name,
# … caller assertions omitted …
```

2. [production caller: `iter_batches`](../../../../evaluation/ledger/reader.py#L100)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            raise EpisodeLedgerError("batch_rows must be positive")
        expected_schema = TABLE_SCHEMAS[table]
        index_name = INDEX_COLUMNS[table]
        next_index = 0
        for chunk in self.table_chunks[table]:
            path = self.resolve_chunk(chunk)
            if file_sha256(path) != chunk.sha256:
                raise EpisodeLedgerError(f"chunk checksum mismatch: {chunk.relative_path}")
            parquet = pq.ParquetFile(path)
            if _schema_signature(parquet.schema_arrow) != _schema_signature(expected_schema):
                raise EpisodeLedgerError(f"chunk schema mismatch: {chunk.relative_path}")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
