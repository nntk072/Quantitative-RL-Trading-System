# Evaluation · `ledger.compaction`

This page contains 2 public callable records owned by `evaluation.ledger.compaction`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CompactionReport`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.compaction`

**Purpose:** Outcome of one compaction.

**Exact API:** {py:obj}`evaluation.ledger.compaction.CompactionReport` · **Source:** [evaluation/ledger/compaction.py:23](../../../../evaluation/ledger/compaction.py#L23)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `compact_episode_ledger`](../../../../evaluation/ledger/compaction.py#L93)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    compacted = open_episode_ledger(root)
    compacted_fingerprint = ledger_logical_fingerprint(compacted, batch_rows=batch_rows)
    if compacted_fingerprint != source_fingerprint:
        (root / MANIFEST_NAME).unlink()
        raise EpisodeLedgerError("compacted ledger differs from its source")
    return CompactionReport(
        directory=root,
        rows=dict(original.table_rows),
        chunks_before={name: len(original.table_chunks[name]) for name in LEDGER_TABLES},
        chunks_after={name: len(layouts[name][1]) for name in LEDGER_TABLES},
        fingerprint=compacted_fingerprint,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `compact_episode_ledger`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.compaction`

**Purpose:** Rewrite a committed ledger with full chunks of ``chunk_rows`` rows.

**Exact API:** {py:obj}`evaluation.ledger.compaction.compact_episode_ledger` · **Source:** [evaluation/ledger/compaction.py:41](../../../../evaluation/ledger/compaction.py#L41)

**Inputs and outputs:**

- **Args:**

  ```text
  source: Committed ledger directory to read. It is not modified.
  destination: New or empty directory for the compacted ledger.
  chunk_rows: Maximum rows per compacted chunk, strictly positive.
  batch_rows: Maximum rows decoded per source batch.
  ```

- **Returns:**

  ```text
  The compaction report.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the chunk size is invalid, the destination is not empty,
      the source fails validation, or the compacted fingerprint differs.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = compact_episode_ledger(source=..., destination=..., chunk_rows=..., batch_rows=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
