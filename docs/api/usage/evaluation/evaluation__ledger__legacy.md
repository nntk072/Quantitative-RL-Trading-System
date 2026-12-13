# Evaluation · `ledger.legacy`

This page contains 1 public callable records owned by `evaluation.ledger.legacy`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `convert_legacy_run_artifacts`

**Kind:** function · **Status:** compatibility-only · **Owner:** `evaluation.ledger.legacy`

**Purpose:** Write the legacy CSV tables of one split as a committed v1 episode ledger.

**Exact API:** {py:obj}`evaluation.ledger.legacy.convert_legacy_run_artifacts` · **Source:** [evaluation/ledger/legacy.py:42](../../../../evaluation/ledger/legacy.py#L42)

**Inputs and outputs:**

- **Args:**

  ```text
  run_dir: Split directory that holds the legacy CSV files.
  destination: New or empty directory for the ledger.
  spec: Run-level fields. They are not stored in the CSV files, so the caller
      supplies them from the run summary.
  chunk_rows: Maximum rows per Parquet chunk, strictly positive.
  ```

- **Returns:**

  ```text
  Path of the written manifest.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If a required file is absent, a cell is malformed, or the
      spec declares a complete account trace that the run does not contain.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = convert_legacy_run_artifacts(run_dir=..., destination=..., spec=..., chunk_rows=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
