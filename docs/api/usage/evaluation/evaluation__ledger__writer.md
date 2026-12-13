# Evaluation · `ledger.writer`

This page contains 1 public callable records owned by `evaluation.ledger.writer`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `write_episode_ledger`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.ledger.writer`

**Purpose:** Write one episode ledger as immutable chunks plus a commit manifest.

**Exact API:** {py:obj}`evaluation.ledger.writer.write_episode_ledger` · **Source:** [evaluation/ledger/writer.py:37](../../../../evaluation/ledger/writer.py#L37)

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
  trades_completion_marker_recorded: ``False`` when the source rows carry no
      ``position_complete`` marker at all (legacy records). The reader then
      applies the legacy completion-inference rule instead of reading nulls
      as explicit markers. Rows must then leave ``position_complete`` unset.
  ```

- **Returns:**

  ```text
  Path of the written manifest.
  ```

- **Raises:**

  ```text
  EpisodeLedgerError: If the directory is not empty, the chunk size is invalid,
      a row cannot be represented in the typed schema, or a legacy marker
      contradicts ``trades_completion_marker_recorded``.
  ```

**Observed usage:**

1. [test fixture: `_ledger`](../../../../tests/unit/market_data/test_dataset_quality_views.py#L406)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _ledger(directory: Path, equity: list[float | None], trades: list[dict[str, Any]]) -> Any:
    spec = EpisodeLedgerSpec(
        initial_balance=100.0,
        periods_per_year=252,
        n_sessions=1,
        n_breach_sessions=0,
        breach_count=0,
        completed_data_split=True,
        account_state_trace_complete=True,
    )
    write_episode_ledger(directory, spec, equity=equity, trades=trades, chunk_rows=3)
    return open_episode_ledger(directory)
```

2. [test fixture: `_write`](../../../../tests/unit/research_tools/test_query_episode_ledger.py#L47)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _write(directory: Path) -> Path:
    spec = EpisodeLedgerSpec(
        initial_balance=100.0,
        periods_per_year=252,
        n_sessions=1,
        n_breach_sessions=0,
        breach_count=0,
        completed_data_split=True,
        account_state_trace_complete=True,
    )
    write_episode_ledger(directory, spec, equity=EQUITY, trades=TRADES, chunk_rows=3)
    return directory
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
