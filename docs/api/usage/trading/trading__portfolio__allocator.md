# Trading · `portfolio.allocator`

This page contains 5 public callable records owned by `trading.portfolio.allocator`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CrossMarginReport`

**Kind:** class · **Status:** stable · **Owner:** `trading.portfolio.allocator`

**Purpose:** Portfolio-level cross-margin utilization and liquidation status.

**Exact API:** {py:obj}`trading.portfolio.allocator.CrossMarginReport` · **Source:** [trading/portfolio/allocator.py:61](../../../../trading/portfolio/allocator.py#L61)

**Observed usage:**

1. [production caller: `evaluate_cross_margin`](../../../../trading/portfolio/allocator.py#L184)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adjusted_equity = equity_usd - financing_cost
    free_margin = adjusted_equity - initial_margin
    margin_ratio = math.inf if maintenance_margin == 0.0 else adjusted_equity / maintenance_margin
    liquidation_triggered = maintenance_margin > 0.0 and adjusted_equity <= maintenance_margin

    return CrossMarginReport(
        equity_usd=adjusted_equity,
        gross_notional_usd=gross_notional,
        initial_margin_usd=initial_margin,
        maintenance_margin_usd=maintenance_margin,
        free_margin_usd=free_margin,
        financing_cost_usd=financing_cost,
        margin_ratio=margin_ratio,
        liquidation_triggered=liquidation_triggered,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `PositionMarginSpec`

**Kind:** class · **Status:** stable · **Owner:** `trading.portfolio.allocator`

**Purpose:** Margin and overnight financing parameters for one open position.

**Exact API:** {py:obj}`trading.portfolio.allocator.PositionMarginSpec` · **Source:** [trading/portfolio/allocator.py:37](../../../../trading/portfolio/allocator.py#L37)

**Observed usage:**

1. [test fixture: `test_cross_margin_financing_can_trigger_liquidation`](../../../../tests/unit/trading/test_execution_schedules_and_allocation.py#L100)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_cross_margin_financing_can_trigger_liquidation() -> None:
    position = PositionMarginSpec("A", 1000, 0.1, 0.05, 0.01)
    report = evaluate_cross_margin(65, [position], overnight_days=2)
    assert report.equity_usd == 45
    assert report.free_margin_usd == -55
    assert report.financing_cost_usd == 20
    assert report.margin_ratio == pytest.approx(0.9)
    assert report.liquidation_triggered
    assert math.isinf(evaluate_cross_margin(100, []).margin_ratio)
    with pytest.raises(ValueError, match="overnight_days"):
        evaluate_cross_margin(100, [], overnight_days=-1)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `StrategyVolatilityProfile`

**Kind:** class · **Status:** stable · **Owner:** `trading.portfolio.allocator`

**Purpose:** Risk-budget input for one strategy or instrument sleeve.

**Exact API:** {py:obj}`trading.portfolio.allocator.StrategyVolatilityProfile` · **Source:** [trading/portfolio/allocator.py:13](../../../../trading/portfolio/allocator.py#L13)

**Observed usage:**

1. [test fixture: `test_risk_allocation_penalizes_correlated_sleeve_and_respects_caps`](../../../../tests/unit/trading/test_execution_schedules_and_allocation.py#L83)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_risk_allocation_penalizes_correlated_sleeve_and_respects_caps() -> None:
    profiles = [
        StrategyVolatilityProfile("a", "A", 0.1, max_weight=0.4),
        StrategyVolatilityProfile("b", "B", 0.2),
        StrategyVolatilityProfile("c", "C", 0.2),
    ]
    weights = allocate_risk_parity(profiles, correlation_matrix={("a", "b"): 0.8})
    assert weights["a"] == pytest.approx(0.4)
# … caller assertions omitted …
```

2. [test fixture: `test_strategy_profile_rejects_invalid_risk_inputs`](../../../../tests/unit/trading/test_execution_schedules_and_allocation.py#L124)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_strategy_profile_rejects_invalid_risk_inputs(args: tuple[Any, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StrategyVolatilityProfile(*args)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `allocate_risk_parity`

**Kind:** function · **Status:** stable · **Owner:** `trading.portfolio.allocator`

**Purpose:** Compute correlation-adjusted inverse-volatility portfolio weights.

**Exact API:** {py:obj}`trading.portfolio.allocator.allocate_risk_parity` · **Source:** [trading/portfolio/allocator.py:74](../../../../trading/portfolio/allocator.py#L74)

**Inputs and outputs:**

- **Args:**

  ```text
  profiles: Non-empty sequence of unique strategy volatility profiles.
  correlation_matrix: Optional symmetric mapping of
      ``(strategy_i, strategy_j) -> corr`` values in ``[-1, 1]``.
  max_gross_leverage: Positive cap on the sum of allocated weights.
  ```

- **Returns:**

  ```text
  Mapping from ``strategy_id`` to allocated non-negative weight.
  ```

- **Raises:**

  ```text
  ValueError: If profiles are empty, contain duplicate IDs, leverage is
      non-positive, or any correlation falls outside ``[-1, 1]``.
  ```

**Observed usage:**

1. [test fixture: `test_risk_allocation_penalizes_correlated_sleeve_and_respects_caps`](../../../../tests/unit/trading/test_execution_schedules_and_allocation.py#L87)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    profiles = [
        StrategyVolatilityProfile("a", "A", 0.1, max_weight=0.4),
        StrategyVolatilityProfile("b", "B", 0.2),
        StrategyVolatilityProfile("c", "C", 0.2),
    ]
    weights = allocate_risk_parity(profiles, correlation_matrix={("a", "b"): 0.8})
    assert weights["a"] == pytest.approx(0.4)
    assert weights["b"] < weights["c"]
    assert sum(weights.values()) <= 1
    with pytest.raises(ValueError, match="invalid correlation"):
        allocate_risk_parity(profiles, correlation_matrix={("a", "b"): 1.1})
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `evaluate_cross_margin`

**Kind:** function · **Status:** stable · **Owner:** `trading.portfolio.allocator`

**Purpose:** Evaluate portfolio cross-margin headroom, financing cost, and liquidation status.

**Exact API:** {py:obj}`trading.portfolio.allocator.evaluate_cross_margin` · **Source:** [trading/portfolio/allocator.py:149](../../../../trading/portfolio/allocator.py#L149)

**Inputs and outputs:**

- **Args:**

  ```text
  equity_usd: Current account equity in USD.
  positions: Active position margin specifications.
  overnight_days: Non-negative number of overnight roll days accrued.
  ```

- **Returns:**

  ```text
  Immutable :class:`CrossMarginReport` summarizing margin health.
  ```

- **Raises:**

  ```text
  ValueError: If ``equity_usd`` is non-finite or ``overnight_days`` is negative.
  ```

**Observed usage:**

1. [test fixture: `test_cross_margin_financing_can_trigger_liquidation`](../../../../tests/unit/trading/test_execution_schedules_and_allocation.py#L101)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_cross_margin_financing_can_trigger_liquidation() -> None:
    position = PositionMarginSpec("A", 1000, 0.1, 0.05, 0.01)
    report = evaluate_cross_margin(65, [position], overnight_days=2)
    assert report.equity_usd == 45
    assert report.free_margin_usd == -55
    assert report.financing_cost_usd == 20
    assert report.margin_ratio == pytest.approx(0.9)
    assert report.liquidation_triggered
    assert math.isinf(evaluate_cross_margin(100, []).margin_ratio)
    with pytest.raises(ValueError, match="overnight_days"):
        evaluate_cross_margin(100, [], overnight_days=-1)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
