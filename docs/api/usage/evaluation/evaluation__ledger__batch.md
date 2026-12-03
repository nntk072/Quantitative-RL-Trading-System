# Evaluation · `ledger.batch`

This page contains 1 public callable records owned by `evaluation.ledger.batch`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `evaluate_episode_ledgers`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.batch`

**Purpose:** Evaluate independent committed ledgers and return their records in input order.

**Exact API:** {py:obj}`evaluation.ledger.batch.evaluate_episode_ledgers` · **Source:** [evaluation/ledger/batch.py:29](../../../../evaluation/ledger/batch.py#L29)

**Inputs and outputs:**

- **Args:**

  ```text
  directories: Committed episode ledger directories, one episode each.
  workers: Number of worker threads, between 1 and ``MAX_EVALUATION_WORKERS``.
  batch_rows: Maximum rows decoded per batch for each ledger.
  ```

- **Returns:**

  ```text
  One record per directory, in the order given.
  ```

- **Raises:**

  ```text
  ValueError: If ``workers`` is outside its range.
  EpisodeLedgerError: If any ledger fails validation; the first in input order wins.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = evaluate_episode_ledgers(directories=..., workers=..., batch_rows=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
