# Evaluation · `ledger.engine`

This page contains 1 public callable records owned by `evaluation.ledger.engine`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `evaluate_episode_ledger`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.engine`

**Purpose:** Evaluate one committed episode ledger.

**Exact API:** {py:obj}`evaluation.ledger.engine.evaluate_episode_ledger` · **Source:** [evaluation/ledger/engine.py:48](../../../../evaluation/ledger/engine.py#L48)

**Inputs and outputs:**

- **Args:**

  ```text
  directory: Committed episode ledger directory.
  batch_rows: Maximum rows decoded per batch for the equity table.
  ```

- **Returns:**

  ```text
  Typed record for the episode, with its status, flags, and metrics when valid.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the manifest or a chunk fails validation.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = evaluate_episode_ledger(directory=..., batch_rows=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
