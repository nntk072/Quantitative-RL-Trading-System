# Evaluation · `ledger.reconciliation`

This page contains 2 public callable records owned by `evaluation.ledger.reconciliation`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `LedgerReconciliation`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Result of reconciling one ledger with one account-state trace.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.LedgerReconciliation` · **Source:** [evaluation/ledger/reconciliation.py:40](../../../../evaluation/ledger/reconciliation.py#L40)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `reconcile_ledger_with_account_trace`](../../../../evaluation/ledger/reconciliation.py#L111)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        status = "mismatch"
    elif reasons:
        status = "incomplete"
    else:
        status = "reconciled"
    return LedgerReconciliation(
        schema_version=RECONCILIATION_SCHEMA_VERSION,
        ledger_identity=ledger.identity,
        status=status,
        checks=checks,
        failures=tuple(failures),
        incomplete_reasons=tuple(reasons),
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `reconcile_ledger_with_account_trace`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Compare a committed ledger with the account-state trace of its run.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.reconcile_ledger_with_account_trace` · **Source:** [evaluation/ledger/reconciliation.py:60](../../../../evaluation/ledger/reconciliation.py#L60)

**Inputs and outputs:**

- **Args:**

  ```text
  directory: Committed episode ledger directory.
  trace: Account-state trace rows in source order, or ``None`` when absent.
  breach_events: Breach events from the run, or ``None`` when not supplied.
  tolerance: Positive absolute tolerance for numeric comparisons.
  ```

- **Returns:**

  ```text
  The reconciliation result.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the ledger or a session identifier fails validation.
  ValueError: If the tolerance is not a positive finite number.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = reconcile_ledger_with_account_trace(directory=..., trace=..., breach_events=..., tolerance=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
