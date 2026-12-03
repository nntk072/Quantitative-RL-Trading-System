# Trading · `risk.execution_reserve`

This page contains 1 public callable records owned by `trading.risk.execution_reserve`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `modeled_execution_reserve_usd`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.execution_reserve`

**Purpose:** Estimate execution costs reserved before sizing a trade.

**Exact API:** {py:obj}`trading.risk.execution_reserve.modeled_execution_reserve_usd` · **Source:** [trading/risk/execution_reserve.py:6](../../../../trading/risk/execution_reserve.py#L6)

**Inputs and outputs:**

- **Args:**

  ```text
  lots: Proposed position size in lots.
  slippage_points: Adverse slippage estimate in points per fill.
  commission_per_lot: Commission charged per lot per side.
  contract_size: Units represented by one lot.
  point_value: Account-currency value of one price unit per contract.
  ```

- **Returns:**

  ```text
  Dollar reserve for adverse stop slippage and round-trip commission.
  ```

**Observed usage:**

1. [test fixture: `reserve_per_lot_cases`](../../../../tests/unit/native_environment/intent_cases.py#L272)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    cases: list[dict[str, Any]] = []
    for slippage, commission, contract, point in itertools.product(
        (0.0, 2.0), (0.0, 3.5), (1.0, 0.5), (1.0, 0.25)
    ):
        value = modeled_execution_reserve_usd(
            lots=1.0,
            slippage_points=slippage,
            commission_per_lot=commission,
            contract_size=contract,
            point_value=point,
        )
        cases.append(
            {
                "input": {
                    "lots": 1.0,
                    "slippage_points": slippage,
# … caller assertions omitted …
```

2. [test fixture: `test_native_reserve_matches_the_python_reserve`](../../../../tests/unit/native_environment/test_entry_sizing_parity.py#L60)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_reserve_matches_the_python_reserve(lots, slippage, commission, contract) -> None:
    want = modeled_execution_reserve_usd(
        lots=lots,
        slippage_points=slippage,
        commission_per_lot=commission,
        contract_size=contract,
        point_value=1.0,
    )
    got = qrl_native.modeled_reserve_usd(lots, slippage, commission, contract, 1.0)
    assert math.isclose(got, want, rel_tol=1e-12, abs_tol=0.0)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
