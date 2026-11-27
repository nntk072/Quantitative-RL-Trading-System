# Evaluation · `ledger.schema`

This page contains 2 public callable records owned by `evaluation.ledger.schema`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `EpisodeLedgerError`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.schema`

**Purpose:** A ledger is structurally invalid, incomplete, or fails its integrity checks.

**Exact API:** {py:obj}`evaluation.ledger.schema.EpisodeLedgerError` · **Source:** [evaluation/ledger/schema.py:72](../../../../evaluation/ledger/schema.py#L72)

**Observed usage:**

1. [production caller: `iter_batches`](../../../../evaluation/ledger/reader.py#L89)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if table not in LEDGER_TABLES:
            raise EpisodeLedgerError(f"unknown ledger table: {table}")
        if batch_rows <= 0:
            raise EpisodeLedgerError("batch_rows must be positive")
        expected_schema = TABLE_SCHEMAS[table]
        index_name = INDEX_COLUMNS[table]
        next_index = 0
# … caller assertions omitted …
```

2. [production caller: `_resolve_chunk`](../../../../evaluation/ledger/reader.py#L133)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _resolve_chunk(self, chunk: LedgerChunk) -> Path:
    relative = Path(chunk.relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise EpisodeLedgerError(f"chunk path escapes the ledger: {chunk.relative_path}")
    path = self.directory / relative
    if not path.is_file():
        raise EpisodeLedgerError(f"chunk is missing: {chunk.relative_path}")
    return path
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `EpisodeLedgerSpec`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.schema`

**Purpose:** Run-level fields that accompany the tables of one episode ledger.

**Exact API:** {py:obj}`evaluation.ledger.schema.EpisodeLedgerSpec` · **Source:** [evaluation/ledger/schema.py:77](../../../../evaluation/ledger/schema.py#L77)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_ledger`](../../../../tests/unit/market_data/test_dataset_quality_views.py#L397)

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

2. [test fixture: `_write`](../../../../tests/unit/research_tools/test_query_episode_ledger.py#L38)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _write(directory: Path) -> Path:
    spec = EpisodeLedgerSpec(
        initial_balance=100.0,
        periods_per_year=252,
        n_sessions=1,
        n_breach_sessions=0,
        breach_count=0,
        completed_data_split=True,
        account_state_trace_complete=True,
    )
    write_episode_ledger(directory, spec, equity=EQUITY, trades=TRADES, chunk_rows=3)
    return directory
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
