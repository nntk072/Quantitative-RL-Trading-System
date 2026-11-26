# Evaluation · `ledger.writer`

This page contains 1 public callable records owned by `evaluation.ledger.writer`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `write_episode_ledger`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.writer`

**Purpose:** Write one episode ledger as immutable chunks plus a commit manifest.

**Exact API:** {py:obj}`evaluation.ledger.writer.write_episode_ledger` · **Source:** [evaluation/ledger/writer.py:34](../../../../evaluation/ledger/writer.py#L34)

**Inputs and outputs:**

- **Args:**

  ```text
  directory: New directory to create. It must not exist or must be empty.
  spec: Run-level fields recorded in the manifest.
  equity: End-of-bar equity values in bar order; ``None`` records a missing value.
  trades: Position lifecycle rows in source order.
  account_state: Per-step account snapshots in source order.
  breach_events: Ordered hard-breach rows, or ``None`` when breaches were not recorded.
  chunk_rows: Maximum rows per Parquet chunk, strictly positive.
  ```

- **Returns:**

  ```text
  Path of the written manifest.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the directory is not empty, the chunk size is invalid,
      or a row cannot be represented in the typed schema.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = write_episode_ledger(directory=..., spec=..., equity=..., trades=..., account_state=..., breach_events=..., chunk_rows=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
