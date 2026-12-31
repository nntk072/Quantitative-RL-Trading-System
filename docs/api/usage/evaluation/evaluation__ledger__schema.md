# Evaluation · `ledger.schema`

This page contains 2 public callable records owned by `evaluation.ledger.schema`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `EpisodeLedgerError`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.schema`

**Purpose:** A ledger is structurally invalid, incomplete, or fails its integrity checks.

**Exact API:** {py:obj}`evaluation.ledger.schema.EpisodeLedgerError` · **Source:** [evaluation/ledger/schema.py:76](../../../../evaluation/ledger/schema.py#L76)

**Observed usage:**

1. [production caller: `store_ledger_blobs`](../../../../evaluation/ledger/blobs.py#L107)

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

2. [production caller: `read_ledger_blob_index`](../../../../evaluation/ledger/blobs.py#L136)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def read_ledger_blob_index(index_sha256: str, store: BlobStore) -> LedgerBlobIndex:
    try:
        payload = json.loads(store.read_bytes(index_sha256).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EpisodeLedgerError(f"blob index is not valid JSON: sha256:{index_sha256}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != BLOB_INDEX_SCHEMA_VERSION:
        raise EpisodeLedgerError("blob index has an unsupported schema")
    chunks = tuple(_parse_chunk(entry) for entry in _list_field(payload, "chunks"))
    return LedgerBlobIndex(
        fingerprint=_digest_field(payload, "fingerprint"),
        ledger_identity=_digest_field(payload, "ledger_identity"),
        manifest_sha256=_digest_field(payload, "manifest_sha256"),
        chunks=chunks,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `EpisodeLedgerSpec`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.schema`

**Purpose:** Run-level fields that accompany the tables of one episode ledger.

**Exact API:** {py:obj}`evaluation.ledger.schema.EpisodeLedgerSpec` · **Source:** [evaluation/ledger/schema.py:81](../../../../evaluation/ledger/schema.py#L81)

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

2. [test fixture: `test_historical_view_requires_ledger_and_manifest_lineage`](../../../../tests/unit/qrl/test_studio_research_contracts.py#L535)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "time,bid,ask\n2025-01-02T00:01:59Z,2,3\n2025-01-02T00:02:01Z,3,4\n"
        )
        bars_identity = dataset_record(load_research_bars(data / "bars.csv", tz="UTC"))
        write_episode_ledger(
            run,
            EpisodeLedgerSpec(100, 252, 1, None, 0, True, False),
            equity=[100, 101],
            trades=[
                {
                    "position_id": "p1",
                    "type": "close",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
