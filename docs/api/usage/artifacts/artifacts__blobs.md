# Artifacts · `blobs`

This page contains 7 public callable records owned by `artifacts.blobs`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `BlobStore`

**Kind:** class · **Status:** stable · **Owner:** `artifacts.blobs`

**Purpose:** Write-once local blob directory keyed by SHA-256 of the stored bytes.

**Exact API:** {py:obj}`artifacts.blobs.BlobStore` · **Source:** [artifacts/blobs.py:64](../../../../artifacts/blobs.py#L64)

**Observed usage:**

1. [test fixture: `publish_study`](../../../../tests/integration/parity/result_registry_support.py#L302)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    families, plan, effective = synthetic_effective()
    blobs = BlobStore(layout.blobs)
    publish_rows(
        layout,
        "planner",
        merge_rows(
            dataset_and_feature_rows(),
# … caller assertions omitted …
```

2. [test fixture: `_comparison_view`](../../../../tests/integration/parity/test_evidence_index_registry_figures.py#L29)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _comparison_view(tmp_path: Path) -> Table:
    layout = RegistryLayout(tmp_path / "registry")
    support.publish_study(layout, tmp_path / "work")
    rebuild_registry(layout, BlobStore(layout.blobs))
    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        return queries.compare_metrics(con, metric="avg_trade")
    finally:
        con.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `BlobStore.path_for`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.blobs`

**Purpose:** Resolve the object path for a digest without touching the filesystem.

**Exact API:** {py:obj}`artifacts.blobs.BlobStore.path_for` · **Source:** [artifacts/blobs.py:87](../../../../artifacts/blobs.py#L87)

**Inputs and outputs:**

- **Args:**

  ```text
  sha256: Lowercase hexadecimal SHA-256 digest.
  ```

- **Returns:**

  ```text
  The sharded object path for that digest.
  ```

**Observed usage:**

1. [test fixture: `_read_back`](../../../../tests/integration/parity/test_manifest_persistence.py#L51)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _read_back(run_dir: Path, store: BlobStore) -> dict[str, Any]:
    record: dict[str, Any] = json.loads((run_dir / RUN_RECORD).read_text(encoding="utf-8"))
    sha = str(record["manifest"]["sha256"])
    payload = store.path_for(sha).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ArtifactChecksumError(f"manifest blob {sha} does not match its digest")
    manifest: dict[str, Any] = json.loads(payload.decode("utf-8"))
    return manifest
```

2. [test fixture: `test_tampered_manifest_blob_is_refused_on_read`](../../../../tests/integration/parity/test_manifest_persistence.py#L93)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_tampered_manifest_blob_is_refused_on_read(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    store = BlobStore(tmp_path / "blobs")
    _persist(run_dir, store, _engine_manifest(build_cases()[0]["config"]))
    record: dict[str, Any] = json.loads((run_dir / RUN_RECORD).read_text(encoding="utf-8"))
    blob = store.path_for(record["manifest"]["sha256"])
    blob.chmod(0o644)
    blob.write_bytes(blob.read_bytes().replace(b"liquidate", b"leave_open"))
    with pytest.raises(ArtifactChecksumError):
        _read_back(run_dir, store)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `BlobStore.put_bytes`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.blobs`

**Purpose:** Store in-memory bytes and return a reference to their digest.

**Exact API:** {py:obj}`artifacts.blobs.BlobStore.put_bytes` · **Source:** [artifacts/blobs.py:99](../../../../artifacts/blobs.py#L99)

**Inputs and outputs:**

- **Args:**

  ```text
  payload: Complete object bytes.
  media_type: Non-empty media type recorded with the reference.
  ```

- **Returns:**

  ```text
  Reference to the stored object.
  ```

**Observed usage:**

1. [test fixture: `_persist`](../../../../tests/integration/parity/test_manifest_persistence.py#L37)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _persist(run_dir: Path, store: BlobStore, manifest_text: str) -> dict[str, Any]:
    ref = store.put_bytes(manifest_text.encode("utf-8"), media_type=MANIFEST_MEDIA_TYPE)
    record = {
        "schema_version": 1,
        "semantics_version": qrl_native.execution_semantics_version(),
        "manifest": {"key": ref.key, "media_type": ref.media_type, "sha256": ref.sha256},
    }
    write_json_atomic(run_dir / RUN_RECORD, record, default=None)
    write_file_index(run_dir)
    return record
```

2. [test fixture: `test_storing_the_same_manifest_twice_is_idempotent`](../../../../tests/integration/parity/test_manifest_persistence.py#L72)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_storing_the_same_manifest_twice_is_idempotent(tmp_path: Path) -> None:
    manifest_text = _engine_manifest(build_cases()[0]["config"])
    store = BlobStore(tmp_path / "blobs")
    first = store.put_bytes(manifest_text.encode(), media_type=MANIFEST_MEDIA_TYPE)
    second = store.put_bytes(manifest_text.encode(), media_type=MANIFEST_MEDIA_TYPE)
    assert first == second
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `BlobStore.put_file`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.blobs`

**Purpose:** Copy a regular file into the store and return a reference to its digest.

**Exact API:** {py:obj}`artifacts.blobs.BlobStore.put_file` · **Source:** [artifacts/blobs.py:121](../../../../artifacts/blobs.py#L121)

**Inputs and outputs:**

- **Args:**

  ```text
  source: Regular file to store.
  media_type: Non-empty media type recorded with the reference.
  ```

- **Returns:**

  ```text
  Reference to the stored object.
  ```

- **Raises:**

  ```text
  ValueError: The source is not a regular file.
  ```

**Observed usage:**

1. [test fixture: `test_put_file_stores_source_bytes_under_their_digest`](../../../../tests/unit/artifacts/test_artifact_blobs.py#L56)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_put_file_stores_source_bytes_under_their_digest(tmp_path: Path) -> None:
    source = tmp_path / "metrics.json"
    source.write_bytes(PAYLOAD)
    store = BlobStore(tmp_path / "blobs")

    ref = store.put_file(source, media_type=MEDIA)

    assert ref.sha256 == DIGEST
    assert store.read_bytes(DIGEST) == PAYLOAD
    assert source.read_bytes() == PAYLOAD
```

2. [test fixture: `test_source_changed_during_copy_is_refused_without_publishing`](../../../../tests/unit/artifacts/test_artifact_blobs.py#L187)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        dst.write(b'{"net_return": -9.0}\n')

    monkeypatch.setattr("artifacts.blobs.shutil.copyfileobj", tampered_copy)

    with pytest.raises(ArtifactChecksumError, match="changed while staging"):
        store.put_file(source, media_type=MEDIA)

    assert not store.path_for(DIGEST).exists()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `BlobStore.read_bytes`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.blobs`

**Purpose:** Read an object and verify its bytes against the digest before returning them.

**Exact API:** {py:obj}`artifacts.blobs.BlobStore.read_bytes` · **Source:** [artifacts/blobs.py:171](../../../../artifacts/blobs.py#L171)

**Inputs and outputs:**

- **Args:**

  ```text
  sha256: Digest of the object to read.
  ```

- **Returns:**

  ```text
  The object bytes.
  ```

- **Raises:**

  ```text
  ArtifactFileMissingError: No object is stored under the digest.
  ArtifactIntegrityError: The stored entry is not a regular file.
  ArtifactChecksumError: The stored bytes do not match the digest.
  ```

**Observed usage:**

1. [test fixture: `test_put_bytes_returns_digest_reference_and_stores_read_only_object`](../../../../tests/unit/artifacts/test_artifact_blobs.py#L47)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_put_bytes_returns_digest_reference_and_stores_read_only_object(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")

    ref = store.put_bytes(PAYLOAD, media_type=MEDIA)

    assert ref == ArtifactRef(key=f"sha256:{DIGEST}", media_type=MEDIA, sha256=DIGEST)
    stored = store.path_for(DIGEST)
    assert stored == tmp_path / "blobs" / "sha256" / DIGEST[:2] / DIGEST
    assert stored.read_bytes() == PAYLOAD
    assert stat_mode(stored) == 0o444
    assert store.read_bytes(DIGEST) == PAYLOAD
    assert store.verified_path(DIGEST) == stored
```

2. [test fixture: `test_put_file_stores_source_bytes_under_their_digest`](../../../../tests/unit/artifacts/test_artifact_blobs.py#L59)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_put_file_stores_source_bytes_under_their_digest(tmp_path: Path) -> None:
    source = tmp_path / "metrics.json"
    source.write_bytes(PAYLOAD)
    store = BlobStore(tmp_path / "blobs")

    ref = store.put_file(source, media_type=MEDIA)

    assert ref.sha256 == DIGEST
    assert store.read_bytes(DIGEST) == PAYLOAD
    assert source.read_bytes() == PAYLOAD
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `BlobStore.root`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.blobs`

**Purpose:** Return the directory that holds the blob shards.

**Exact API:** {py:obj}`artifacts.blobs.BlobStore.root` · **Source:** [artifacts/blobs.py:79](../../../../artifacts/blobs.py#L79)

**Inputs and outputs:**

- **Returns:**

  ```text
  The configured store root.
  ```

**Observed usage:**

1. [test fixture: `_blob_files`](../../../../tests/unit/evaluation/test_ledger_engine_blobs.py#L66)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _blob_files(store: BlobStore) -> set[Path]:
    return {p for p in store.root.rglob("*") if p.is_file()}
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`

## `BlobStore.verified_path`

**Kind:** method · **Status:** stable · **Owner:** `artifacts.blobs`

**Purpose:** Return the object path after re-hashing its bytes.

**Exact API:** {py:obj}`artifacts.blobs.BlobStore.verified_path` · **Source:** [artifacts/blobs.py:153](../../../../artifacts/blobs.py#L153)

**Inputs and outputs:**

- **Args:**

  ```text
  sha256: Digest of the object to check.
  ```

- **Returns:**

  ```text
  The object path, whose contents match ``sha256``.
  ```

- **Raises:**

  ```text
  ArtifactFileMissingError: No object is stored under the digest.
  ArtifactIntegrityError: The stored entry is not a regular file.
  ArtifactChecksumError: The stored bytes do not match the digest.
  ```

**Observed usage:**

1. [test fixture: `test_put_bytes_returns_digest_reference_and_stores_read_only_object`](../../../../tests/unit/artifacts/test_artifact_blobs.py#L48)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_put_bytes_returns_digest_reference_and_stores_read_only_object(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")

    ref = store.put_bytes(PAYLOAD, media_type=MEDIA)

    assert ref == ArtifactRef(key=f"sha256:{DIGEST}", media_type=MEDIA, sha256=DIGEST)
    stored = store.path_for(DIGEST)
    assert stored == tmp_path / "blobs" / "sha256" / DIGEST[:2] / DIGEST
    assert stored.read_bytes() == PAYLOAD
    assert stat_mode(stored) == 0o444
    assert store.read_bytes(DIGEST) == PAYLOAD
    assert store.verified_path(DIGEST) == stored
```

2. [test fixture: `test_corrupted_stored_blob_is_refused_by_read_and_duplicate_publish`](../../../../tests/unit/artifacts/test_artifact_blobs.py#L204)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    stored.write_bytes(bytes(corrupted))

    with pytest.raises(ArtifactChecksumError, match=DIGEST):
        store.read_bytes(DIGEST)
    with pytest.raises(ArtifactChecksumError, match=DIGEST):
        store.verified_path(DIGEST)
    with pytest.raises(ArtifactChecksumError, match=DIGEST):
        store.put_bytes(PAYLOAD, media_type=MEDIA)
    assert stored.read_bytes() == bytes(corrupted)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/artifacts/index`
