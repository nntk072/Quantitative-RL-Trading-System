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

**Observed usage:**

1. [test fixture: `test_polars_drawdown_and_statistics_match_a_committed_episode`](../../../../tests/unit/evaluation/test_ledger_polars_equivalence.py#L74)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    result = run_episode_to_ledger(
        FakeEnv(equity, trade_log=trade_log, initial_balance=100.0),
        lambda observation: 0,
        tmp_path / f"ledger_{seed}",
    )
    record = evaluate_episode_ledger(result.ledger_directory)
    metrics = record.metrics
    assert metrics is not None

    assert _close_match(max_drawdown(equity, 100.0), metrics.max_drawdown)
    profit_factor, win_rate, expectancy = trade_statistics(pnls)
# … caller assertions omitted …
```

2. [production caller: `evaluate`](../../../../evaluation/ledger/batch.py#L66)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def evaluate(path: Path) -> EvaluationRecord:
    return evaluate_episode_ledger(path, batch_rows=batch_rows)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
