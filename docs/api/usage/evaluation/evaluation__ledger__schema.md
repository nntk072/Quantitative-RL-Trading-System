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

1. [production caller: `open_episode_ledger`](../../../../evaluation/ledger/reader.py#L167)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raise EpisodeLedgerError("ledger manifest must be a JSON object")
    if manifest.get("schema_version") != LEDGER_SCHEMA_VERSION:
        raise EpisodeLedgerError(
            f"unsupported ledger schema version: {manifest.get('schema_version')!r}"
        )
    spec = EpisodeLedgerSpec(
        initial_balance=_manifest_value(manifest, "initial_balance"),
        periods_per_year=_manifest_value(manifest, "periods_per_year"),
        n_sessions=_manifest_value(manifest, "n_sessions"),
        n_breach_sessions=_manifest_value(manifest, "n_breach_sessions"),
        breach_count=_manifest_value(manifest, "breach_count"),
        completed_data_split=_manifest_value(manifest, "completed_data_split"),
        account_state_trace_complete=_manifest_value(manifest, "account_state_trace_complete"),
    )
    breach_recorded = _manifest_value(manifest, "breach_events_recorded")
    if not isinstance(breach_recorded, bool):
        raise EpisodeLedgerError("breach_events_recorded must be a bool")
    tables = manifest.get("tables")
    if not isinstance(tables, dict) or set(tables) != set(LEDGER_TABLES):
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
