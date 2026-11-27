# Evaluation · `ledger.fingerprint`

This page contains 1 public callable records owned by `evaluation.ledger.fingerprint`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `ledger_logical_fingerprint`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.fingerprint`

**Purpose:** Return the SHA-256 of the logical content of a verified ledger.

**Exact API:** {py:obj}`evaluation.ledger.fingerprint.ledger_logical_fingerprint` · **Source:** [evaluation/ledger/fingerprint.py:26](../../../../evaluation/ledger/fingerprint.py#L26)

**Inputs and outputs:**

- **Args:**

  ```text
  ledger: Opened ledger.
  batch_rows: Maximum rows decoded per batch.
  ```

- **Returns:**

  ```text
  Lowercase hexadecimal SHA-256 digest.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If a chunk fails validation while being streamed.
  ```

**Observed usage:**

1. [production caller: `store_ledger_blobs`](../../../../evaluation/ledger/blobs.py#L104)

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

2. [production caller: `restore_ledger_from_blobs`](../../../../evaluation/ledger/blobs.py#L180)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(store.verified_path(chunk.sha256), target)
        restored = open_episode_ledger(root)
        if restored.identity != index.ledger_identity:
            raise EpisodeLedgerError("restored manifest does not match the indexed identity")
        if ledger_logical_fingerprint(restored) != index.fingerprint:
            raise EpisodeLedgerError("restored ledger does not match the indexed fingerprint")
    except (EpisodeLedgerError, ArtifactIntegrityError, OSError):
        shutil.rmtree(root, ignore_errors=True)
        raise
    return restored
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
