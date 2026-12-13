# Trading · `risk.guardrails`

This page contains 18 public callable records owned by `trading.risk.guardrails`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `FTMOGuardrails`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Training-compatible account guardrails for daily and total loss limits.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails` · **Source:** [trading/risk/guardrails.py:87](../../../../trading/risk/guardrails.py#L87)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_case`](../../../../tests/integration/parity/guardrails_f64_fixture.py#L60)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "session_start_balance": session_balance,
        "payout_drawdown_floor": payout,
        "daily_loss": max(0.0, session_equity - equity),
        "daily_pnl_basis_override": basis,
    }
    guard = FTMOGuardrails(**config)
    acc = AccountState(initial_balance=initial)
    for name, value in account.items():
        if name == "daily_pnl_basis_override":
            acc.daily_pnl_basis_override = value
        else:
# … caller assertions omitted …
```

2. [test fixture: `entry_sizing_cases`](../../../../tests/integration/parity/intent_cases.py#L321)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        limit,
    ), stop, costs in grid:
        slippage, commission = costs
        entry = 20_000.0
        if limit_mode == "percent_equity":
            guardrails = FTMOGuardrails(
                limit_value_mode="percent_equity", risk_per_trade_limit_pct=limit
            )
        else:
            guardrails = FTMOGuardrails(limit_value_mode="fixed_usd", risk_per_trade_limit=limit)
        account = AccountState(initial_balance=100_000.0)
        account.equity = equity
        cost_model = SimpleNamespace(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `adverse_position_loss_limit_usd`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Resolve the adverse-excursion cutoff without placing it inside planned risk.

**Exact API:** {py:obj}`trading.risk.guardrails.adverse_position_loss_limit_usd` · **Source:** [trading/risk/guardrails.py:49](../../../../trading/risk/guardrails.py#L49)

**Inputs and outputs:**

- **Args:**

  ```text
  configured_limit_usd: Configured dollar floor for adverse excursion.
  planned_risk_usd: Entry risk at the structural stop, if known.
  respect_planned_risk: Whether the cutoff must include planned risk.
  planned_risk_multiplier: Multiplier applied to planned risk.
  ```

- **Returns:**

  ```text
  The adverse-excursion cutoff in account currency.
  ```

- **Raises:**

  ```text
  ValueError: If a limit or multiplier is non-finite or negative.
  ```

**Observed usage:**

1. [test fixture: `test_shared_adverse_position_loss_limit`](../../../../tests/unit/trading/test_guardrails.py#L68)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    respect: bool,
    multiplier: float,
    expected: float,
) -> None:
    assert (
        adverse_position_loss_limit_usd(
            configured,
            planned,
            respect_planned_risk=respect,
            planned_risk_multiplier=multiplier,
        )
        == expected
    )
```

2. [test fixture: `test_adverse_position_loss_limit_rejects_non_finite_values`](../../../../tests/unit/trading/test_guardrails.py#L80)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_adverse_position_loss_limit_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        adverse_position_loss_limit_usd(
            float("inf"),
            0.0,
            respect_planned_risk=True,
            planned_risk_multiplier=1.0,
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `guardrail_breach_scope`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return the lifecycle scope for a hard account-guardrail breach.

**Exact API:** {py:obj}`trading.risk.guardrails.guardrail_breach_scope` · **Source:** [trading/risk/guardrails.py:25](../../../../trading/risk/guardrails.py#L25)

**Inputs and outputs:**

- **Args:**

  ```text
  reason: Stable reason returned by ``FTMOGuardrails.breach_reason``.
  ```

- **Returns:**

  ```text
  ``"rollout"`` for a hard loss breach, or ``None`` when no breach
  occurred.
  ```

- **Raises:**

  ```text
  ValueError: If a non-null reason is not a recognized hard breach.
  ```

**Observed usage:**

1. [test fixture: `_run_event`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L446)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            max_loss_limit_initial_pct=args["max_loss_limit_initial_pct"],
        )
        reason = guard.breach_reason(acc)
        observed: dict[str, Any] = {"breach_reason": reason}
        if reason is not None:
            observed["guardrail_scope"] = guardrail_breach_scope(reason)
        observed["remaining_daily"] = acc.remaining_daily_capacity(guard.daily_limit_for(acc))
        return observed
    if op == "set_state_guardrail":
        acc.equity = float(args["equity"])
        acc.session_start_equity = float(args["session_start_equity"])
# … caller assertions omitted …
```

2. [test fixture: `test_guardrail_breach_scope_is_shared_and_explicit`](../../../../tests/unit/trading/test_guardrails.py#L44)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_guardrail_breach_scope_is_shared_and_explicit(
    reason: str | None,
    expected_scope: str | None,
) -> None:
    assert guardrail_breach_scope(reason) == expected_scope
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.any_breach`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return whether any configured account guardrail is breached.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.any_breach` · **Source:** [trading/risk/guardrails.py:378](../../../../trading/risk/guardrails.py#L378)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Current account state to evaluate.
  ```

- **Returns:**

  ```text
  True when the trailing-drawdown, daily-loss, or maximum-loss hard
  check fires. Trade risk and the soft bricks are not included.
  ```

**Observed usage:**

1. [test fixture: `test_no_breach`](../../../../tests/unit/trading/test_guardrails.py#L27)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_no_breach():
    g = FTMOGuardrails()
    acc = _make(daily_loss=1000.0, max_dd=500.0)
    assert not g.any_breach(acc)
    assert g.breach_reason(acc) is None
```

2. [test fixture: `test_daily_loss_equality_is_allowed_and_breach_occurs_below_floor`](../../../../tests/unit/trading/test_guardrails.py#L132)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_daily_loss_equality_is_allowed_and_breach_occurs_below_floor():
    g = FTMOGuardrails()
    acc = _make(daily_loss=5000.0)
    assert not g.check_daily(acc)
    acc.daily_loss = 5_000.01
    acc.equity = acc.session_start_equity - 5_000.01
    acc.balance = acc.equity
    assert g.check_daily(acc)
    assert g.any_breach(acc)
    assert g.breach_reason(acc) == "daily_loss"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.breach_reason`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return the first breached guardrail name, or None when all pass.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.breach_reason` · **Source:** [trading/risk/guardrails.py:390](../../../../trading/risk/guardrails.py#L390)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Current account state to evaluate.
  ```

- **Returns:**

  ```text
  ``"trailing_dd"``, ``"max_drawdown"`` or ``"daily_loss"``, checked
  in that order, otherwise None.
  ```

**Observed usage:**

1. [test fixture: `_case`](../../../../tests/integration/parity/guardrails_f64_fixture.py#L67)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    for name, value in account.items():
        if name == "daily_pnl_basis_override":
            acc.daily_pnl_basis_override = value
        else:
            setattr(acc, name, value)
    reason = guard.breach_reason(acc)
    return {
        "name": f"guardrail_{index}",
        "config": config,
        "account": account,
        "expected": {"reason": reason},
# … caller assertions omitted …
```

2. [test fixture: `_run_event`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L443)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    if op == "guardrail":
        guard = FTMOGuardrails(
            daily_loss_limit_pct=args["daily_loss_limit_pct"],
            max_loss_limit_initial_pct=args["max_loss_limit_initial_pct"],
        )
        reason = guard.breach_reason(acc)
        observed: dict[str, Any] = {"breach_reason": reason}
        if reason is not None:
            observed["guardrail_scope"] = guardrail_breach_scope(reason)
        observed["remaining_daily"] = acc.remaining_daily_capacity(guard.daily_limit_for(acc))
        return observed
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.check_daily`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return True (breached) if daily loss exceeds the hard limit.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.check_daily` · **Source:** [trading/risk/guardrails.py:272](../../../../trading/risk/guardrails.py#L272)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state to test.
  ```

- **Returns:**

  ```text
  True when ``daily_pnl < -limit``.
  ```

**Observed usage:**

1. [test fixture: `test_daily_loss_equality_is_allowed_and_breach_occurs_below_floor`](../../../../tests/unit/trading/test_guardrails.py#L127)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_daily_loss_equality_is_allowed_and_breach_occurs_below_floor():
    g = FTMOGuardrails()
    acc = _make(daily_loss=5000.0)
    assert not g.check_daily(acc)
    acc.daily_loss = 5_000.01
    acc.equity = acc.session_start_equity - 5_000.01
    acc.balance = acc.equity
    assert g.check_daily(acc)
    assert g.any_breach(acc)
    assert g.breach_reason(acc) == "daily_loss"
```

2. [test fixture: `test_daily_percentage_allowance_stays_fixed_for_all_max_drawdown_modes`](../../../../tests/unit/trading/test_guardrails.py#L257)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    g = FTMOGuardrails(limit_value_mode="percent_equity", max_drawdown_mode=mode)  # type: ignore[arg-type]
    acc = AccountState(initial_balance=100_000.0)
    acc.equity = 95_000.0
    acc.balance = acc.equity
    acc.daily_loss = 5_000.0
    assert not g.check_daily(acc)
    acc.balance = acc.equity = 94_999.99
    acc.daily_loss = 5_000.01
    assert g.check_daily(acc)
    acc.balance = acc.equity = 95_001.0
    acc.daily_loss = 4_999.0
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.check_max_drawdown`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return True when equity breaches the configured maximum-loss floor.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.check_max_drawdown` · **Source:** [trading/risk/guardrails.py:307](../../../../trading/risk/guardrails.py#L307)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state to test.
  ```

- **Returns:**

  ```text
  True when ``equity < floor`` (strict), using ``max_loss_floor_for``.
  ```

**Observed usage:**

1. [test fixture: `test_max_drawdown_breach`](../../../../tests/unit/trading/test_guardrails.py#L140)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_max_drawdown_breach():
    g = FTMOGuardrails(max_loss_limit=10_000.0, trailing_dd_limit=0.0)
    acc = _make()
    acc.equity = 90_000.0  # Equality at the static floor remains allowed.
    assert not g.check_max_drawdown(acc)
    acc.equity = 89_999.99  # Static max loss fails only below its floor.
    assert g.check_max_drawdown(acc)
    assert g.breach_reason(acc) == "max_drawdown"
```

2. [test fixture: `test_max_loss_not_trailing_hwm`](../../../../tests/unit/trading/test_guardrails.py#L153)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_max_loss_not_trailing_hwm():
    g = FTMOGuardrails(max_loss_limit=10_000.0, trailing_dd_limit=0.0)
    acc = AccountState(initial_balance=100_000.0)
    acc.update_equity(8_000.0)  # peak 108k
    acc.balance = 100_000.0
    acc.update_equity(-5_000.0)  # equity 95k — only $5k from initial
    assert not g.check_max_drawdown(acc)
    acc.balance = 100_000.0
    acc.update_equity(-10_000.0)  # equity 90k
    assert not g.check_max_drawdown(acc)
    acc.balance = 100_000.0
    acc.update_equity(-10_000.01)
    assert g.check_max_drawdown(acc)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.check_soft_daily`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return True when the soft brick is active (no new entries).

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.check_soft_daily` · **Source:** [trading/risk/guardrails.py:289](../../../../trading/risk/guardrails.py#L289)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state to test.
  ```

- **Returns:**

  ```text
  True when ``daily_pnl <= -soft_limit``; False when the soft limit is not positive.
  ```

**Observed usage:**

1. [test fixture: `test_soft_daily_does_not_hard_breach`](../../../../tests/unit/trading/test_guardrails.py#L388)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_soft_daily_does_not_hard_breach():
    g = FTMOGuardrails(
        limit_value_mode="fixed_usd",
        daily_loss_limit_pct=0.05,
        soft_daily_loss_limit_pct=0.02,
    )
    acc = _make(daily_loss=2500.0)
    assert g.check_soft_daily(acc)
    assert not g.check_daily(acc)
    assert not g.any_breach(acc)
    assert g.breach_reason(acc) is None
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.check_soft_trailing_dd`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return True when the trailing-DD soft brick is active.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.check_soft_trailing_dd` · **Source:** [trading/risk/guardrails.py:341](../../../../trading/risk/guardrails.py#L341)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state to test.
  ```

- **Returns:**

  ```text
  True when ``peak_equity - equity >= soft_trailing_dd_limit * initial_balance``;
  always False when the soft limit is not positive.
  ```

**Observed usage:**

1. [test fixture: `test_soft_trailing_dd_does_not_hard_breach`](../../../../tests/unit/trading/test_guardrails.py#L417)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_soft_trailing_dd_does_not_hard_breach():
    g = FTMOGuardrails(trailing_dd_limit=0.07, soft_trailing_dd_limit=0.04)
    acc = AccountState(initial_balance=100_000.0)
    acc.update_equity(10_000.0)
    acc.balance = 105_500.0  # $4.5k off 110k peak: above $4k soft, under $7k hard
    acc.update_equity(0.0)
    assert g.check_soft_trailing_dd(acc)
    assert not g.check_trailing_dd(acc)
    assert not g.any_breach(acc)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.check_trade_risk`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return True (breached) if *risk* $ per trade exceeds the limit.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.check_trade_risk` · **Source:** [trading/risk/guardrails.py:359](../../../../trading/risk/guardrails.py#L359)

**Inputs and outputs:**

- **Args:**

  ```text
  risk: Planned loss of the trade in account currency.
  acc: Account state for the equity-based limit; ``None`` uses the
      fixed ``risk_per_trade_limit``.
  ```

- **Returns:**

  ```text
  True when ``risk > limit + 1e-9``.
  ```

**Observed usage:**

1. [test fixture: `test_trade_risk_check`](../../../../tests/unit/trading/test_guardrails.py#L200)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trade_risk_check():
    g = FTMOGuardrails(risk_per_trade_limit=1000.0)
    assert g.check_trade_risk(999.0) is False
    assert g.check_trade_risk(1_000.0 + 5e-10) is False
    assert g.check_trade_risk(1001.0) is True
```

2. [test fixture: `test_percentage_limits_use_initial_equity_for_daily_and_max_loss`](../../../../tests/unit/trading/test_guardrails.py#L222)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert g.risk_per_trade_limit_for(acc) == 1_200.0
    assert g.daily_limit_for(acc) == 5_000.0
    assert g.soft_daily_limit_for(acc) == 5_000.0
    assert g.max_loss_limit_for(acc) == 10_000.0
    assert g.soft_max_loss_limit_for(acc) == 10_000.0
    assert not g.check_trade_risk(1_200.0, acc)
    assert g.check_trade_risk(1_200.01, acc)

    acc.equity = 80_000.0
    assert g.risk_per_trade_limit_for(acc) == 800.0
    assert g.daily_limit_for(acc) == 5_000.0
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.check_trailing_dd`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return True if enabled peak-to-trough DD reaches its initial-balance cap.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.check_trailing_dd` · **Source:** [trading/risk/guardrails.py:322](../../../../trading/risk/guardrails.py#L322)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state to test.
  ```

- **Returns:**

  ```text
  True when ``peak_equity - equity >= trailing_dd_limit * initial_balance``;
  always False when ``trailing_dd_limit`` is not positive.
  ```

**Observed usage:**

1. [test fixture: `test_trailing_dd_is_dollar_from_peak_not_pct_of_peak`](../../../../tests/unit/trading/test_guardrails.py#L401)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trailing_dd_is_dollar_from_peak_not_pct_of_peak():
    g = FTMOGuardrails(trailing_dd_limit=0.07, max_loss_limit=10_000.0)
    acc = AccountState(initial_balance=100_000.0)
    acc.update_equity(30_000.0)  # peak 130k
    acc.balance = 123_500.0
    acc.update_equity(0.0)  # $6.5k off peak — under $7k train cap
    assert not g.check_trailing_dd(acc)
    acc.balance = 122_000.0
    acc.update_equity(0.0)  # $8k off peak — over $7k train cap
    assert g.check_trailing_dd(acc)
    assert g.breach_reason(acc) == "trailing_dd"
    # 7% of $130k peak would wait until ~$120.9k; still above that here.
    assert acc.equity > 0.93 * acc.peak_equity
    assert not g.check_max_drawdown(acc)
```

2. [test fixture: `test_soft_trailing_dd_does_not_hard_breach`](../../../../tests/unit/trading/test_guardrails.py#L418)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_soft_trailing_dd_does_not_hard_breach():
    g = FTMOGuardrails(trailing_dd_limit=0.07, soft_trailing_dd_limit=0.04)
    acc = AccountState(initial_balance=100_000.0)
    acc.update_equity(10_000.0)
    acc.balance = 105_500.0  # $4.5k off 110k peak: above $4k soft, under $7k hard
    acc.update_equity(0.0)
    assert g.check_soft_trailing_dd(acc)
    assert not g.check_trailing_dd(acc)
    assert not g.any_breach(acc)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.daily_limit_for`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Derive the hard daily-loss threshold from initial equity only.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.daily_limit_for` · **Source:** [trading/risk/guardrails.py:159](../../../../trading/risk/guardrails.py#L159)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state; only ``initial_balance`` is read.
  ```

- **Returns:**

  ```text
  ``initial_balance * daily_loss_limit_pct`` in account currency.
  ```

**Observed usage:**

1. [test fixture: `_run_event`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L447)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
        reason = guard.breach_reason(acc)
        observed: dict[str, Any] = {"breach_reason": reason}
        if reason is not None:
            observed["guardrail_scope"] = guardrail_breach_scope(reason)
        observed["remaining_daily"] = acc.remaining_daily_capacity(guard.daily_limit_for(acc))
        return observed
    if op == "set_state_guardrail":
        acc.equity = float(args["equity"])
        acc.session_start_equity = float(args["session_start_equity"])
        guard = FTMOGuardrails(
# … caller assertions omitted …
```

2. [test fixture: `test_percentage_limits_use_initial_equity_for_daily_and_max_loss`](../../../../tests/unit/trading/test_guardrails.py#L218)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    acc = AccountState(initial_balance=100_000.0)
    acc.equity = 120_000.0

    assert g.risk_per_trade_limit_for(acc) == 1_200.0
    assert g.daily_limit_for(acc) == 5_000.0
    assert g.soft_daily_limit_for(acc) == 5_000.0
    assert g.max_loss_limit_for(acc) == 10_000.0
    assert g.soft_max_loss_limit_for(acc) == 10_000.0
    assert not g.check_trade_risk(1_200.0, acc)
    assert g.check_trade_risk(1_200.01, acc)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.max_drawdown_from_reference`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return current loss from the reference equity for the selected mode.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.max_drawdown_from_reference` · **Source:** [trading/risk/guardrails.py:217](../../../../trading/risk/guardrails.py#L217)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state containing current and reference equity values.
  ```

- **Returns:**

  ```text
  Nonnegative drawdown amount from the mode-specific reference.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FTMOGuardrails(...)
result = instance.max_drawdown_from_reference(acc=...)
```

**Lifecycle context:** This callable participates in `FTMOGuardrails`: Training-compatible account guardrails for daily and total loss limits. Related public lifecycle methods: {py:obj}`trading.risk.guardrails.FTMOGuardrails.daily_limit_for`, {py:obj}`trading.risk.guardrails.FTMOGuardrails.soft_daily_limit_for`, {py:obj}`trading.risk.guardrails.FTMOGuardrails.max_loss_limit_for`, {py:obj}`trading.risk.guardrails.FTMOGuardrails.max_loss_floor_for`, {py:obj}`trading.risk.guardrails.FTMOGuardrails.max_drawdown_from_reference`, {py:obj}`trading.risk.guardrails.FTMOGuardrails.soft_max_loss_limit_for`, {py:obj}`trading.risk.guardrails.FTMOGuardrails.risk_per_trade_limit_for`, {py:obj}`trading.risk.guardrails.FTMOGuardrails.check_daily`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.max_loss_floor_for`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Return the active maximum-loss floor, capped at initial equity.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.max_loss_floor_for` · **Source:** [trading/risk/guardrails.py:192](../../../../trading/risk/guardrails.py#L192)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state containing initial and reference equity values.
  ```

- **Returns:**

  ```text
  Active maximum-loss equity floor, capped at initial balance.
  ```

**Observed usage:**

1. [test fixture: `test_max_loss_floor_modes_share_initial_allowance_and_cap_at_initial`](../../../../tests/unit/trading/test_guardrails.py#L194)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    account = AccountState(initial_balance=100_000.0)
    account.peak_equity = peak
    account.peak_eod_equity = peak
    account.equity = equity

    assert guardrails.max_loss_floor_for(account) == expected_floor
    assert guardrails.check_max_drawdown(account) is breached
```

2. [test fixture: `test_payout_reanchors_daily_loss_and_locks_trailing_floor_at_initial`](../../../../tests/unit/trading/test_guardrails.py#L340)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        assert guardrails.check_max_drawdown(account)
    account.update_equity(-5_000.0)
    assert not guardrails.check_daily(account)
    account.update_equity(-5_000.01)
    assert guardrails.check_daily(account)
    assert guardrails.max_loss_floor_for(account) == expected_max_floor
    account.equity = expected_max_floor
    assert not guardrails.check_max_drawdown(account)
    account.equity = expected_max_floor - 0.01
    assert guardrails.check_max_drawdown(account)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.max_loss_limit_for`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Derive the maximum-loss allowance from initial equity only.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.max_loss_limit_for` · **Source:** [trading/risk/guardrails.py:181](../../../../trading/risk/guardrails.py#L181)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state; only ``initial_balance`` is read.
  ```

- **Returns:**

  ```text
  ``initial_balance * max_loss_limit_initial_pct`` in account currency.
  ```

**Observed usage:**

1. [test fixture: `test_percentage_limits_use_initial_equity_for_daily_and_max_loss`](../../../../tests/unit/trading/test_guardrails.py#L220)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    acc.equity = 120_000.0

    assert g.risk_per_trade_limit_for(acc) == 1_200.0
    assert g.daily_limit_for(acc) == 5_000.0
    assert g.soft_daily_limit_for(acc) == 5_000.0
    assert g.max_loss_limit_for(acc) == 10_000.0
    assert g.soft_max_loss_limit_for(acc) == 10_000.0
    assert not g.check_trade_risk(1_200.0, acc)
    assert g.check_trade_risk(1_200.01, acc)

    acc.equity = 80_000.0
# … caller assertions omitted …
```

2. [production caller: `max_loss_floor_for`](../../../../trading/risk/guardrails.py#L207)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def max_loss_floor_for(self, acc: AccountState) -> float:
    initial = float(acc.initial_balance)
    allowance = self.max_loss_limit_for(acc)
    floor = initial - allowance
    if self.max_drawdown_mode == "eod":
        floor = max(floor, float(acc.peak_eod_equity) - allowance)
    elif self.max_drawdown_mode == "intraday_trailing":
        floor = max(floor, float(acc.peak_equity) - allowance)
    if self.max_drawdown_mode != "static" and acc.payout_drawdown_floor is not None:
        floor = max(floor, float(acc.payout_drawdown_floor))
    return min(initial, floor)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.risk_per_trade_limit_for`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Resolve the hard per-trade risk limit in account currency.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.risk_per_trade_limit_for` · **Source:** [trading/risk/guardrails.py:245](../../../../trading/risk/guardrails.py#L245)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state supplying equity and remaining capacity.
  ```

- **Returns:**

  ```text
  The per-trade risk limit in account currency.
  ```

**Observed usage:**

1. [test fixture: `build_document`](../../../../tests/integration/parity/risk_budget_fixture.py#L46)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        mode = rng.choice(["percent_equity", "fixed_usd"])
        guard = FTMOGuardrails(risk_per_trade_limit_pct=pct, limit_value_mode=mode)
        account = AccountState(initial_balance=100_000.0)
        account.equity = equity
        requested = risk_budget_from_equity(equity, frac)
        guard_limit = guard.risk_per_trade_limit_for(account)
        approved = min(requested, max(0.0, max_loss), guard_limit)
        cases.append(
            {
                "name": f"budget_{index}",
                "equity": equity,
# … caller assertions omitted …
```

2. [test fixture: `test_percentage_limits_use_initial_equity_for_daily_and_max_loss`](../../../../tests/unit/trading/test_guardrails.py#L217)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        soft_max_loss_limit_initial_pct=0.10,
    )
    acc = AccountState(initial_balance=100_000.0)
    acc.equity = 120_000.0

    assert g.risk_per_trade_limit_for(acc) == 1_200.0
    assert g.daily_limit_for(acc) == 5_000.0
    assert g.soft_daily_limit_for(acc) == 5_000.0
    assert g.max_loss_limit_for(acc) == 10_000.0
    assert g.soft_max_loss_limit_for(acc) == 10_000.0
    assert not g.check_trade_risk(1_200.0, acc)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.soft_daily_limit_for`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Derive the soft daily threshold from initial equity only.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.soft_daily_limit_for` · **Source:** [trading/risk/guardrails.py:170](../../../../trading/risk/guardrails.py#L170)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state; only ``initial_balance`` is read.
  ```

- **Returns:**

  ```text
  ``initial_balance * soft_daily_loss_limit_pct`` in account currency.
  ```

**Observed usage:**

1. [test fixture: `test_percentage_limits_use_initial_equity_for_daily_and_max_loss`](../../../../tests/unit/trading/test_guardrails.py#L219)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    acc = AccountState(initial_balance=100_000.0)
    acc.equity = 120_000.0

    assert g.risk_per_trade_limit_for(acc) == 1_200.0
    assert g.daily_limit_for(acc) == 5_000.0
    assert g.soft_daily_limit_for(acc) == 5_000.0
    assert g.max_loss_limit_for(acc) == 10_000.0
    assert g.soft_max_loss_limit_for(acc) == 10_000.0
    assert not g.check_trade_risk(1_200.0, acc)
    assert g.check_trade_risk(1_200.01, acc)

# … caller assertions omitted …
```

2. [test fixture: `test_daily_loss_threshold_uses_percentage_even_in_fixed_other_limits_mode`](../../../../tests/unit/trading/test_guardrails.py#L244)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    account = AccountState(initial_balance=100_000.0, policy_mode="repeated_payout")
    account.balance = account.equity = 102_000.0
    account.session_start_balance = account.session_start_equity = 102_000.0

    assert guardrails.daily_limit_for(account) == pytest.approx(5_000.0)
    assert guardrails.soft_daily_limit_for(account) == pytest.approx(2_000.0)
    assert account.daily_floor(guardrails.daily_limit_for(account)) == pytest.approx(97_000.0)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FTMOGuardrails.soft_max_loss_limit_for`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.guardrails`

**Purpose:** Derive the soft maximum-loss threshold from initial equity only.

**Exact API:** {py:obj}`trading.risk.guardrails.FTMOGuardrails.soft_max_loss_limit_for` · **Source:** [trading/risk/guardrails.py:234](../../../../trading/risk/guardrails.py#L234)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state; only ``initial_balance`` is read.
  ```

- **Returns:**

  ```text
  ``initial_balance * soft_max_loss_limit_initial_pct`` in account currency.
  ```

**Observed usage:**

1. [test fixture: `test_percentage_limits_use_initial_equity_for_daily_and_max_loss`](../../../../tests/unit/trading/test_guardrails.py#L221)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert g.risk_per_trade_limit_for(acc) == 1_200.0
    assert g.daily_limit_for(acc) == 5_000.0
    assert g.soft_daily_limit_for(acc) == 5_000.0
    assert g.max_loss_limit_for(acc) == 10_000.0
    assert g.soft_max_loss_limit_for(acc) == 10_000.0
    assert not g.check_trade_risk(1_200.0, acc)
    assert g.check_trade_risk(1_200.01, acc)

    acc.equity = 80_000.0
    assert g.risk_per_trade_limit_for(acc) == 800.0
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
