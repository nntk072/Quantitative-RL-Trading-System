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

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = PositionMarginSpec(...)
```

**Lifecycle context:** Margin and overnight financing parameters for one open position.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `StrategyVolatilityProfile`

**Kind:** class · **Status:** stable · **Owner:** `trading.portfolio.allocator`

**Purpose:** Risk-budget input for one strategy or instrument sleeve.

**Exact API:** {py:obj}`trading.portfolio.allocator.StrategyVolatilityProfile` · **Source:** [trading/portfolio/allocator.py:13](../../../../trading/portfolio/allocator.py#L13)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = StrategyVolatilityProfile(...)
```

**Lifecycle context:** Risk-budget input for one strategy or instrument sleeve.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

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

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = allocate_risk_parity(profiles=..., correlation_matrix=..., max_gross_leverage=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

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

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = evaluate_cross_margin(equity_usd=..., positions=..., overnight_days=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
