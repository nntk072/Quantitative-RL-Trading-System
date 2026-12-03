# Trading · `risk.sizing`

This page contains 5 public callable records owned by `trading.risk.sizing`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `compute_lots`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.sizing`

**Purpose:** Compute lot size from risk budget and SL distance.

**Exact API:** {py:obj}`trading.risk.sizing.compute_lots` · **Source:** [trading/risk/sizing.py:93](../../../../trading/risk/sizing.py#L93)

**Inputs and outputs:**

- **Args:**

  ```text
  equity (float): Current account equity. Ignored when ``risk_usd`` is given.
  risk_frac (float): Fraction of equity at risk (e.g. 0.01 for 1%). Ignored when ``risk_usd``
      is given, so a caller asking for a fixed dollar risk cannot have it
      silently scaled to zero by a ``risk_frac`` of 0.
  entry_price (float): Entry price.
  sl_price (float): Stop loss price.
  contract_size (float): Contract multiplier (default 1.0).
  point_value (float): Account-currency value per price unit per contract-size unit.
  min_lot (float): Minimum lot size to trade.
  max_lot (float): Maximum lot size to trade.
  max_loss_cap (float | None): If set, cap the USD loss at this amount (e.g. 100 for $100). Ignored when
      ``risk_usd`` is given: that cap is a guard rail for fractional sizing, and
      letting it apply would silently override the caller's explicit request
      (a $500 ask was clamped to the $100 default, so no trade could ever risk
      $500).
  risk_usd (float | None): Explicit dollar risk for this trade. When set it takes precedence over
      ``equity * risk_frac`` and makes 1R a known constant independent of
      account equity and of the agent's chosen fraction.
  ```

- **Returns:**

  ```text
  float: Computed lot size, clipped to [min_lot, max_lot].
  ```

**Observed usage:**

1. [test fixture: `test_wider_stop_returns_fewer_lots`](../../../../tests/integration/backtest/test_entry_levels.py#L755)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_wider_stop_returns_fewer_lots() -> None:
    equity = 100_000.0
    risk = 0.01
    tight = compute_lots(
        equity, risk, 100.0, 98.0, contract_size=1.0, min_lot=0.01, max_lot=10_000.0
    )
    wide = compute_lots(
        equity, risk, 100.0, 90.0, contract_size=1.0, min_lot=0.01, max_lot=10_000.0
    )
    assert wide < tight
```

2. [test fixture: `sizing_cases`](../../../../tests/unit/native_environment/intent_cases.py#L107)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "min_lot": min_lot,
            "max_lot": max_lot,
            "max_loss_cap": cap,
            "risk_usd": risk_usd,
        }
        expected = compute_lots(
            equity=equity,
            risk_frac=risk_frac,
            entry_price=entry,
            sl_price=entry - stop,
            contract_size=contract,
            point_value=point,
            min_lot=min_lot,
            max_lot=max_lot,
            max_loss_cap=cap,
            risk_usd=risk_usd,
        )
        cases.append({"input": inputs, "expected_lots": float(expected)})
    return cases
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `compute_lots_with_execution_reserve`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.sizing`

**Purpose:** Size the stop exposure so stop risk plus per-lot costs fit the budget.

**Exact API:** {py:obj}`trading.risk.sizing.compute_lots_with_execution_reserve` · **Source:** [trading/risk/sizing.py:151](../../../../trading/risk/sizing.py#L151)

**Inputs and outputs:**

- **Args:**

  ```text
  total_risk_budget_usd: Numeric value used for the total risk budget usd.
  equity: Current account equity in account currency.
  risk_frac: Numeric value used for the risk frac.
  entry_price: Price at which the position was opened.
  sl_price: Numeric value used for the sl price.
  contract_size: Number specifying the contract size for this operation.
  execution_reserve_per_lot: Numeric value used for the execution reserve per lot.
  min_lot: Numeric value used for the min lot.
  max_lot: Numeric value used for the max lot.
  point_value: Account-currency value of one price unit per contract-size unit.
  lot_step: Broker volume increment. The result is rounded down to this step.
  ```

- **Returns:**

  ```text
  Numeric result returned by ``compute_lots_with_execution_reserve``.
  ```

**Observed usage:**

1. [test fixture: `reserve_cases`](../../../../tests/unit/native_environment/intent_cases.py#L249)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "min_lot": min_lot,
            "max_lot": max_lot,
            "point_value": point,
            "lot_step": step,
        }
        lots = compute_lots_with_execution_reserve(
            total_risk_budget_usd=total,
            equity=100_000.0,
            risk_frac=0.01,
            entry_price=entry,
            sl_price=entry - stop,
            contract_size=contract,
            execution_reserve_per_lot=reserve,
            min_lot=min_lot,
            max_lot=max_lot,
            point_value=point,
            lot_step=step,
        )
        cases.append({"input": inputs, "expected_lots": float(lots)})
    return cases
```

2. [test fixture: `test_native_sizing_matches_the_python_reference`](../../../../tests/unit/native_environment/test_entry_sizing_parity.py#L38)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_sizing_matches_the_python_reference(case) -> None:
    budget, entry, sl, contract, reserve, lo, hi, step = case
    want = compute_lots_with_execution_reserve(
        total_risk_budget_usd=budget,
        equity=10_000.0,
        risk_frac=0.01,
        entry_price=entry,
        sl_price=sl,
        contract_size=contract,
        execution_reserve_per_lot=reserve,
        min_lot=lo,
        max_lot=hi,
        point_value=1.0,
        lot_step=step,
    )
    got = qrl_native.size_entry_lots(budget, entry, sl, contract, reserve, lo, hi, 1.0, step)
    assert math.isclose(got, want, rel_tol=1e-12, abs_tol=0.0), (case, got, want)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `compute_sl_tp_long`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.sizing`

**Purpose:** Compute SL and TP for a long trade.

**Exact API:** {py:obj}`trading.risk.sizing.compute_sl_tp_long` · **Source:** [trading/risk/sizing.py:33](../../../../trading/risk/sizing.py#L33)

**Inputs and outputs:**

- **Args:**

  ```text
  entry_price (float): Entry fill price.
  last_swing_low (float): Most recent confirmed swing low price.
  buffer_pts (float): Buffer below swing low for SL placement (in price points).
  rr_ratio (float): Risk:reward ratio (e.g. 2.0 means TP distance = 2 × SL distance).
  ```

- **Returns:**

  ```text
  tuple[float, float]: (sl_price, tp_price)
  ```

- **Raises:**

  ```text
  ValueError: If ``last_swing_low`` is not strictly below ``entry_price``.
  ```

**Observed usage:**

1. [test fixture: `test_compute_sl_tp_long`](../../../../tests/unit/trading/test_risk.py#L83)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_compute_sl_tp_long() -> None:
    sl, tp = compute_sl_tp_long(
        entry_price=100.0,
        last_swing_low=95.0,
        buffer_pts=1.0,
        rr_ratio=2.0,
    )
    assert sl == 94.0  # 95.0 - 1.0
    # R = entry - SL = 100 - 94 = 6
    # TP = entry + rr * R = 100 + 2*6 = 112
    assert tp == 112.0
```

2. [test fixture: `_run_sizing_case`](../../../../tests/unit/trading/test_semantic_oracle_fixture_replay.py#L156)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if op == "compute_lots_with_execution_reserve":
        return compute_lots_with_execution_reserve(**args)
    if op == "modeled_execution_reserve_usd":
        return modeled_execution_reserve_usd(**args)
    if op == "compute_sl_tp_long":
        return list(compute_sl_tp_long(**args))
    if op == "compute_sl_tp_short":
        return list(compute_sl_tp_short(**args))
    if op == "compute_sl_tp_from_structure":
        return list(compute_sl_tp_from_structure(**args))
    if op == "target_close_size":
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `compute_sl_tp_short`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.sizing`

**Purpose:** Compute SL and TP for a short trade.

**Exact API:** {py:obj}`trading.risk.sizing.compute_sl_tp_short` · **Source:** [trading/risk/sizing.py:63](../../../../trading/risk/sizing.py#L63)

**Inputs and outputs:**

- **Args:**

  ```text
  entry_price (float): Entry fill price.
  last_swing_high (float): Most recent confirmed swing high price.
  buffer_pts (float): Buffer above swing high for SL placement (in price points).
  rr_ratio (float): Risk:reward ratio.
  ```

- **Returns:**

  ```text
  tuple[float, float]: (sl_price, tp_price)
  ```

- **Raises:**

  ```text
  ValueError: If ``last_swing_high`` is not strictly above ``entry_price``.
  ```

**Observed usage:**

1. [test fixture: `test_compute_sl_tp_short`](../../../../tests/unit/trading/test_risk.py#L97)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_compute_sl_tp_short() -> None:
    sl, tp = compute_sl_tp_short(
        entry_price=100.0,
        last_swing_high=105.0,
        buffer_pts=1.0,
        rr_ratio=2.0,
    )
    assert sl == 106.0  # 105.0 + 1.0
    assert tp == 88.0  # 100 - 2*(106-100)
```

2. [test fixture: `_run_sizing_case`](../../../../tests/unit/trading/test_semantic_oracle_fixture_replay.py#L158)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if op == "modeled_execution_reserve_usd":
        return modeled_execution_reserve_usd(**args)
    if op == "compute_sl_tp_long":
        return list(compute_sl_tp_long(**args))
    if op == "compute_sl_tp_short":
        return list(compute_sl_tp_short(**args))
    if op == "compute_sl_tp_from_structure":
        return list(compute_sl_tp_from_structure(**args))
    if op == "target_close_size":
        slots = set(args["active_tp"])
        position = Position(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `stop_loss_risk_usd`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.sizing`

**Purpose:** Return the account-currency loss at a stop for the requested position.

**Exact API:** {py:obj}`trading.risk.sizing.stop_loss_risk_usd` · **Source:** [trading/risk/sizing.py:13](../../../../trading/risk/sizing.py#L13)

**Inputs and outputs:**

- **Args:**

  ```text
  stop_distance: Entry-to-stop distance in price units.
  lots: Numeric value used for the lots.
  contract_size: Number specifying the contract size for this operation.
  point_value: Numeric value used for the point value.
  ```

- **Returns:**

  ```text
  Numeric result returned by ``stop_loss_risk_usd``.
  ```

**Observed usage:**

1. [test fixture: `test_trading_risk_primitives_share_risk_and_reserve_sizing`](../../../../tests/unit/trading/test_risk.py#L20)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trading_risk_primitives_share_risk_and_reserve_sizing() -> None:
    assert stop_loss_risk_usd(10.0, 2.0, 1.5, 2.0) == 60.0
    assert risk_budget_from_equity(100_000.0, 0.01) == 1_000.0
    assert risk_budget_from_equity(-100.0, 0.01) == 0.0
    assert compute_lots_with_execution_reserve(
        total_risk_budget_usd=100.0,
        equity=100_000.0,
# … caller assertions omitted …
```

2. [test fixture: `_run_sizing_case`](../../../../tests/unit/trading/test_semantic_oracle_fixture_replay.py#L148)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    if op == "stop_loss_risk_usd":
        return stop_loss_risk_usd(**args)
    if op == "compute_lots":
        return compute_lots(**args)
    if op == "compute_lots_with_execution_reserve":
        return compute_lots_with_execution_reserve(**args)
    if op == "modeled_execution_reserve_usd":
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
