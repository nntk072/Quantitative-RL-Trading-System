# Trading · `account.drawdown`

This page contains 1 public callable records owned by `trading.account.drawdown`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `max_drawdown_fraction`

**Kind:** function · **Status:** stable · **Owner:** `trading.account.drawdown`

**Purpose:** Return the largest peak-to-trough decline of an equity path as a positive fraction.

**Exact API:** {py:obj}`trading.account.drawdown.max_drawdown_fraction` · **Source:** [trading/account/drawdown.py:11](../../../../trading/account/drawdown.py#L11)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Equity values ordered in time.
  ```

- **Returns:**

  ```text
  Largest relative decline from a running peak, clipped to ``[0, 1]``. An empty path
  returns ``0.0``.
  ```

**Observed usage:**

1. [test fixture: `test_drawdown_is_the_largest_fall_from_a_running_peak`](../../../../tests/unit/trading/test_account_drawdown.py#L12)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_drawdown_is_the_largest_fall_from_a_running_peak() -> None:
    assert max_drawdown_fraction([100.0, 120.0, 90.0, 110.0, 80.0]) == pytest.approx(1 / 3)
```

2. [test fixture: `test_empty_and_monotonic_paths_have_no_drawdown`](../../../../tests/unit/trading/test_account_drawdown.py#L16)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_empty_and_monotonic_paths_have_no_drawdown() -> None:
    assert max_drawdown_fraction([]) == 0.0
    assert max_drawdown_fraction([100.0, 101.0, 105.0]) == 0.0
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
