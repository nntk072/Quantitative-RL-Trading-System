# Evaluation · `ledger.reconciliation`

This page contains 8 public callable records owned by `evaluation.ledger.reconciliation`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `LedgerReconciliation`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Result of reconciling one ledger with one account-state trace.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.LedgerReconciliation` · **Source:** [evaluation/ledger/reconciliation.py:587](../../../../evaluation/ledger/reconciliation.py#L587)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `reconcile_ledger_with_account_trace`](../../../../evaluation/ledger/reconciliation.py#L658)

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

## `ShadowExecutionComparison`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Immutable one-to-one fill comparison; numeric values are observed minus replay.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.ShadowExecutionComparison` · **Source:** [evaluation/ledger/reconciliation.py:112](../../../../evaluation/ledger/reconciliation.py#L112)

**Observed usage:**

1. [production caller: `reconcile_shadow_executions`](../../../../evaluation/ledger/reconciliation.py#L358)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            row for rows in expected_by_sequence.values() if len(rows) > 1 for row in rows
        }
        for row in actual_rows:
            if row in conflicted_actual:
                comparisons.append(
                    ShadowExecutionComparison(
                        *key, "conflict", row.fill_sequence, observed_event=row
                    )
                )
        for row in expected_rows:
            if row in conflicted_expected:
                comparisons.append(
                    ShadowExecutionComparison(*key, "conflict", row.fill_sequence, replay_event=row)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `ShadowExecutionEvent`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** One observed or replayed execution, with stable intent/submission identity.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.ShadowExecutionEvent` · **Source:** [evaluation/ledger/reconciliation.py:45](../../../../evaluation/ledger/reconciliation.py#L45)

**Observed usage:**

1. [test fixture: `_event`](../../../../tests/integration/evaluation/test_shadow_action_tape_replay.py#L40)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _event(price: float = 100.0) -> ShadowExecutionEvent:
    return ShadowExecutionEvent(
        intent_id="intent-1",
        submission_id="submission-1",
        side="BUY",
        quantity=1.0,
        fill_quantity=1.0,
        event_time="2026-01-02T10:00:00Z",
        fill_price=price,
        tick_size=0.25,
        fee=0.5,
        pnl=1.0,
        position_after=1.0,
        fill_sequence=0,
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `ShadowExecutionProvenance`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Frozen scope and lane identity for one shadow execution stream.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.ShadowExecutionProvenance` · **Source:** [evaluation/ledger/reconciliation.py:158](../../../../evaluation/ledger/reconciliation.py#L158)

**Observed usage:**

1. [test fixture: `_provenance`](../../../../tests/integration/evaluation/test_shadow_action_tape_replay.py#L17)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _provenance(
    mode: Literal["observed_shadow", "offline_replay"], *, tape_sha256: str
) -> ShadowExecutionProvenance:
    return ShadowExecutionProvenance(
        comparison_id="comparison-1",
        account_scope_sha256="b" * 64,
        venue="synthetic",
        instrument_id="US100",
        price_currency="USD",
        account_currency="USD",
        model_sha256="c" * 64,
        config_sha256="d" * 64,
        data_manifest_sha256="e" * 64,
        market_stream_sha256="f" * 64,
        tape_sha256=tape_sha256,
        policy_sha256="1" * 64,
        contract_multiplier="1",
        mode=mode,
        source_run_id=f"{mode}-run",
        source_event_id=f"{mode}-event",
        source_fill_id=f"{mode}-fill",
        source_cursor_id=f"{mode}-cursor",
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `ShadowExecutionReconciliation`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Deterministic event-level comparison with retained unmatched rows.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.ShadowExecutionReconciliation` · **Source:** [evaluation/ledger/reconciliation.py:131](../../../../evaluation/ledger/reconciliation.py#L131)

**Observed usage:**

1. [production caller: `reconcile_shadow_executions`](../../../../evaluation/ledger/reconciliation.py#L460)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        if unmatched_observed_tuple or unmatched_replay_tuple
        else "incomplete"
        if not observed or not replay
        else "reconciled"
    )
    return ShadowExecutionReconciliation(
        schema_version=SHADOW_RECONCILIATION_SCHEMA_VERSION,
        status=reconciliation_status,
        comparisons=tuple(comparisons),
        unmatched_observed=unmatched_observed_tuple,
        unmatched_replay=unmatched_replay_tuple,
        observed_sample_count=len(observed),
        replay_sample_count=len(replay),
        matched_sample_count=sum(
            item.adverse_slippage_delta_ticks is not None for item in comparisons
        ),
        unmatched_observed_count=len(unmatched_observed_tuple),
        unmatched_replay_count=len(unmatched_replay_tuple),
        discrepancy_count=discrepancy_count,
        provenance_conflict=provenance_conflict,
        observation_hash_mismatch=observation_hash_mismatch,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `build_shadow_discrepancy_report`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Summarize matched fill gaps and retain non-fill and unmatched outcomes.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.build_shadow_discrepancy_report` · **Source:** [evaluation/ledger/reconciliation.py:479](../../../../evaluation/ledger/reconciliation.py#L479)

**Inputs and outputs:**

- **Args:**

  ```text
  reconciliation: Matched-fill and unmatched-row result to summarize.
  observed_rows: Observed shadow rows whose statuses must be allowlisted.
  replay_rows: Offline replay rows whose statuses must be allowlisted.
  allowed_row_statuses: Explicit statuses accepted for both row sources.
  minimum_matched_samples: Minimum paired fills required for a descriptive result.
  maximum_p95_absolute_slippage_ticks: Nonnegative p95 absolute gap limit in ticks.
  bootstrap_samples: Number of bootstrap draws for the mean signed gap interval.
  seed: Random seed for the bootstrap resampling sequence.
  ```

- **Returns:**

  ```text
  A JSON-compatible report of counts, slippage summaries, blockers, and status.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_shadow_discrepancy_report(reconciliation=..., observed_rows=..., replay_rows=..., allowed_row_statuses=..., minimum_matched_samples=..., maximum_p95_absolute_slippage_ticks=..., bootstrap_samples=..., seed=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `reconcile_ledger_with_account_trace`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Compare a committed ledger with the account-state trace of its run.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.reconcile_ledger_with_account_trace` · **Source:** [evaluation/ledger/reconciliation.py:607](../../../../evaluation/ledger/reconciliation.py#L607)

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

## `reconcile_shadow_executions`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.reconciliation`

**Purpose:** Compare fills by caller-assigned sequence within stable intent/submission IDs.

**Exact API:** {py:obj}`evaluation.ledger.reconciliation.reconcile_shadow_executions` · **Source:** [evaluation/ledger/reconciliation.py:252](../../../../evaluation/ledger/reconciliation.py#L252)

**Inputs and outputs:**

- **Args:**

  ```text
  observed: Fill events captured from the observed execution path.
  replay: Fill events produced by deterministic replay.
  observed_provenance: Frozen identity supplied by the observed lane.
  replay_provenance: Frozen identity supplied by the replay lane.
  ```

- **Returns:**

  ```text
  A reconciliation containing paired comparisons, retained unmatched events,
  sample counts, discrepancy count, and overall completeness status.
  ```

- **Raises:**

  ```text
  TypeError: If either sequence contains a value that is not a
      :class:`ShadowExecutionEvent`.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = reconcile_shadow_executions(observed=..., replay=..., observed_provenance=..., replay_provenance=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
