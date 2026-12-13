# Evaluation · `ledger.blobs`

This page contains 6 public callable records owned by `evaluation.ledger.blobs`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `BlobChunk`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.blobs`

**Purpose:** One chunk entry of a blob index.

**Exact API:** {py:obj}`evaluation.ledger.blobs.BlobChunk` · **Source:** [evaluation/ledger/blobs.py:37](../../../../evaluation/ledger/blobs.py#L37)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `_store_chunks`](../../../../evaluation/ledger/blobs.py#L208)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        for chunk in ledger.table_chunks[name]:
            ref = store.put_file(ledger.resolve_chunk(chunk), media_type=CHUNK_MEDIA_TYPE)
            if ref.sha256 != chunk.sha256:
                raise EpisodeLedgerError(f"chunk checksum mismatch: {chunk.relative_path}")
            entries.append(
                BlobChunk(
                    table=name,
                    relative_path=chunk.relative_path,
                    sha256=ref.sha256,
                    rows=chunk.rows,
                )
            )
    return tuple(entries)
```

2. [production caller: `_parse_chunk`](../../../../evaluation/ledger/blobs.py#L240)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    rows = entry.get("rows")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise EpisodeLedgerError("blob index chunk rows must be a positive integer")
    relative = _str_field(entry, "path")
    _relative_chunk_path(relative)
    return BlobChunk(
        table=table,
        relative_path=relative,
        sha256=_digest_field(entry, "sha256"),
        rows=rows,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `LedgerBlobIndex`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.blobs`

**Purpose:** Index that maps one committed ledger onto content-addressed blobs.

**Exact API:** {py:obj}`evaluation.ledger.blobs.LedgerBlobIndex` · **Source:** [evaluation/ledger/blobs.py:54](../../../../evaluation/ledger/blobs.py#L54)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `store_ledger_blobs`](../../../../evaluation/ledger/blobs.py#L109)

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

2. [production caller: `read_ledger_blob_index`](../../../../evaluation/ledger/blobs.py#L140)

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

## `read_ledger_blob_index`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.blobs`

**Purpose:** Load and validate the index blob of a stored ledger.

**Exact API:** {py:obj}`evaluation.ledger.blobs.read_ledger_blob_index` · **Source:** [evaluation/ledger/blobs.py:119](../../../../evaluation/ledger/blobs.py#L119)

**Inputs and outputs:**

- **Args:**

  ```text
  index_sha256: Digest of the index blob.
  store: Blob store that holds the index.
  ```

- **Returns:**

  ```text
  The parsed index.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the index is malformed or names an unknown table.
  ArtifactChecksumError: If the stored index bytes do not match their digest.
  ```

**Observed usage:**

1. [production caller: `restore_ledger_from_blobs`](../../../../evaluation/ledger/blobs.py#L169)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    index = read_ledger_blob_index(index_sha256, store)
    root = new_ledger_directory(destination)
    try:
        shutil.copyfile(store.verified_path(index.manifest_sha256), root / MANIFEST_NAME)
        for chunk in index.chunks:
            target = _safe_target(root, chunk.relative_path)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `restore_ledger_from_blobs`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.blobs`

**Purpose:** Rebuild a committed ledger directory from its blobs and verify it.

**Exact API:** {py:obj}`evaluation.ledger.blobs.restore_ledger_from_blobs` · **Source:** [evaluation/ledger/blobs.py:148](../../../../evaluation/ledger/blobs.py#L148)

**Inputs and outputs:**

- **Args:**

  ```text
  index_sha256: Digest of the index blob.
  store: Blob store that holds the ledger objects.
  destination: New or empty directory to create.
  ```

- **Returns:**

  ```text
  The opened, verified restored ledger.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the destination is not new, an index entry is unsafe,
      or the restored ledger does not match its index.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = restore_ledger_from_blobs(index_sha256=..., store=..., destination=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `store_ledger_blobs`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.blobs`

**Purpose:** Store a committed ledger's manifest and chunks, and return its index reference.

**Exact API:** {py:obj}`evaluation.ledger.blobs.store_ledger_blobs` · **Source:** [evaluation/ledger/blobs.py:87](../../../../evaluation/ledger/blobs.py#L87)

**Inputs and outputs:**

- **Args:**

  ```text
  directory: Committed ledger directory.
  store: Blob store that receives the objects.
  ```

- **Returns:**

  ```text
  Reference to the index blob. Its digest identifies the whole ledger.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the ledger fails validation or a chunk changed.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = store_ledger_blobs(directory=..., store=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `LedgerBlobIndex.to_payload`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.ledger.blobs`

**Purpose:** Return the JSON-compatible form stored as the index blob.

**Exact API:** {py:obj}`evaluation.ledger.blobs.LedgerBlobIndex.to_payload` · **Source:** [evaluation/ledger/blobs.py:69](../../../../evaluation/ledger/blobs.py#L69)

**Inputs and outputs:**

- **Returns:**

  ```text
  Mapping with the schema version and every index field.
  ```

**Observed usage:**

1. [production caller: `store_ledger_blobs`](../../../../evaluation/ledger/blobs.py#L115)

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
