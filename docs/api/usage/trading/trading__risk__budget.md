# Trading · `risk.budget`

This page contains 3 public callable records owned by `trading.risk.budget`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RiskBudgetDecision`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.budget`

**Purpose:** Approved risk amount and the policy limit that constrained it.

**Exact API:** {py:obj}`trading.risk.budget.RiskBudgetDecision` · **Source:** [trading/risk/budget.py:9](../../../../trading/risk/budget.py#L9)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `approve_dynamic_risk`](../../../../trading/risk/budget.py#L76)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def approve_dynamic_risk(
    *,
    equity: float,
    risk_frac: float,
    max_agent_risk_frac: float,
    daily_capacity: float,
    account_capacity: float,
    execution_reserve_usd: float,
) -> RiskBudgetDecision:
    requested = risk_budget_from_equity(equity, risk_frac)
    policy_cap = min(
        risk_budget_from_equity(equity, max_agent_risk_frac),
        max(0.0, float(daily_capacity)),
        max(0.0, float(account_capacity)),
    )
    reserve = max(0.0, float(execution_reserve_usd))
    approved = max(0.0, min(requested, max(0.0, policy_cap - reserve)))
    return RiskBudgetDecision(requested, approved, policy_cap, reserve)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `approve_dynamic_risk`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.budget`

**Purpose:** Approve risk after applying policy, account, and execution-cost limits.

**Exact API:** {py:obj}`trading.risk.budget.approve_dynamic_risk` · **Source:** [trading/risk/budget.py:40](../../../../trading/risk/budget.py#L40)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Current account equity.
  risk_frac: Agent-requested fraction of equity to risk.
  max_agent_risk_frac: Policy cap on agent-requested risk fraction.
  daily_capacity: Remaining daily-loss capacity.
  account_capacity: Remaining total-loss capacity.
  execution_reserve_usd: Reserved amount for modeled costs.
  ```

- **Returns:**

  ```text
  Approved risk and the policy cap used to constrain it, plus the
  requested amount and execution reserve.
  ```

**Observed usage:**

1. [test fixture: `build_document`](../../../../tests/integration/parity/payout_approval_fixture.py#L40)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        frac = rng.uniform(-0.01, 0.03)
        max_frac = rng.uniform(0.0, 0.03)
        daily = rng.uniform(-2_000.0, 20_000.0)
        account = rng.uniform(-2_000.0, 20_000.0)
        reserve = rng.uniform(-50.0, 500.0)
        d = approve_dynamic_risk(
            equity=equity,
            risk_frac=frac,
            max_agent_risk_frac=max_frac,
            daily_capacity=daily,
            account_capacity=account,
            execution_reserve_usd=reserve,
        )
        cases.append(
            {
                "name": f"approval_{index}",
                "equity": equity,
                "risk_frac": frac,
# … caller assertions omitted …
```

2. [tutorial example: `account-state-risk-prop-constraints · code cell 2`](../../../../docs/subjects/trading-risk-and-execution/examples/account-state-risk-prop-constraints.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
from trading.account.account_state import AccountState
from trading.risk.budget import approve_dynamic_risk
from trading.risk.contracts import RiskDecision, RiskState

account = AccountState(initial_balance=100_000.0)
account.update_equity(-250.0)
assert account.equity == 99_750.0
assert account.daily_floor(5_000.0) == 95_000.0
assert account.remaining_daily_capacity(5_000.0) == 4_750.0
state = RiskState(
    equity=account.equity,
    daily_pnl=-250.0,
    open_risk=0.0,
    daily_loss_limit=5_000.0,
    daily_pnl_basis="session_net_equity",
)
assert state.equity == account.equity
approval = approve_dynamic_risk(
    equity=account.equity,
    risk_frac=0.01,
    max_agent_risk_frac=0.01,
    daily_capacity=4_750.0,
    account_capacity=9_750.0,
    execution_reserve_usd=25.0,
)
assert approval.approved_usd == 972.5
assert RiskDecision(allowed=False, risk_amount=0.0, reason="capacity").risk_amount == 0.0
print(
    {
        "equity": account.equity,
        "daily_floor": account.daily_floor(5_000.0),
        "approved_usd": approval.approved_usd,
    }
)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `risk_budget_from_equity`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.budget`

**Purpose:** Resolve a non-negative dollar risk request from equity and a fraction.

**Exact API:** {py:obj}`trading.risk.budget.risk_budget_from_equity` · **Source:** [trading/risk/budget.py:27](../../../../trading/risk/budget.py#L27)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Current account equity in account currency.
  risk_fraction: Fraction of equity to risk.
  ```

- **Returns:**

  ```text
  ``max(0, equity * risk_fraction)`` in account currency.
  ```

**Observed usage:**

1. [test fixture: `build_document`](../../../../tests/integration/parity/risk_budget_fixture.py#L45)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        pct = rng.choice([0.005, 0.01, 0.02])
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
# … caller assertions omitted …
```

2. [test fixture: `test_trading_risk_primitives_share_risk_and_reserve_sizing`](../../../../tests/unit/trading/test_risk.py#L21)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trading_risk_primitives_share_risk_and_reserve_sizing() -> None:
    assert stop_loss_risk_usd(10.0, 2.0, 1.5, 2.0) == 60.0
    assert risk_budget_from_equity(100_000.0, 0.01) == 1_000.0
    assert risk_budget_from_equity(-100.0, 0.01) == 0.0
    assert compute_lots_with_execution_reserve(
        total_risk_budget_usd=100.0,
        equity=100_000.0,
        risk_frac=0.01,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
