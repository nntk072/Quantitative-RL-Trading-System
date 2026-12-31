# Trading · `account.limits`

This page contains 9 public callable records owned by `trading.account.limits`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `FuturesAccountPolicy`

**Kind:** class · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Exact-cent entry limits and evidence for one futures account and instrument.

**Exact API:** {py:obj}`trading.account.limits.FuturesAccountPolicy` · **Source:** [trading/account/limits.py:74](../../../../trading/account/limits.py#L74)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `futures_policy`](../../../../tests/unit/trading/test_account_limits_contract.py#L46)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def futures_policy() -> FuturesAccountPolicy:
    return FuturesAccountPolicy(
        policy_id="synthetic-v1",
        provider="synthetic",
        account_id="test-account",
        stage="evaluation",
        jurisdiction="synthetic",
        symbol="SYN",
        provenance="synthetic",
        source_reference="synthetic fixture",
        source_sha256="0" * 64,
        retrieved_at_ns=50,
        effective_from_ns=100,
        effective_until_ns=200,
        review_due_ns=180,
        approved=False,
        automated_use_permitted=False,
        max_account_state_age_ns=10,
        daily_loss_limit_cents=5_001,
        max_loss_limit_cents=10_003,
        max_trade_risk_cents=901,
        max_total_risk_cents=1_600,
        max_contracts=4,
        drawdown_mode="static",
        round_trip_fee_per_contract_cents=101,
        margin_per_contract_cents=1_005,
    )
```

2. [test fixture: `test_futures_policy_rejects_non_integer_amounts_and_unapproved_profit_locks`](../../../../tests/unit/trading/test_account_limits_contract.py#L215)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_futures_policy_rejects_non_integer_amounts_and_unapproved_profit_locks(
    futures_policy: FuturesAccountPolicy, field: str, value: object
) -> None:
    settings = asdict(futures_policy)
    settings[field] = value
    with pytest.raises(ValueError, match=field):
        FuturesAccountPolicy(**settings)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FuturesAccountView`

**Kind:** class · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Reconciled account inputs shared by futures entry consumers.

**Exact API:** {py:obj}`trading.account.limits.FuturesAccountView` · **Source:** [trading/account/limits.py:275](../../../../trading/account/limits.py#L275)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `futures_account`](../../../../tests/unit/live/test_contract_coverage.py#L504)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def futures_account() -> FuturesAccountView:
    return FuturesAccountView(
        account_id="test-account",
        observed_at_ns=NOW,
        equity_cents=100_000,
        initial_equity_cents=100_000,
        session_start_equity_cents=100_000,
        open_risk_cents=300,
        pending_risk_cents=399,
        open_contracts=1,
        pending_contracts=1,
        available_margin_cents=1_005,
        entry_window_open=True,
    )
```

2. [test fixture: `account_view`](../../../../tests/unit/trading/test_account_limits_contract.py#L76)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def account_view() -> FuturesAccountView:
    return FuturesAccountView(
        account_id="test-account",
        observed_at_ns=149,
        equity_cents=100_000,
        initial_equity_cents=100_000,
        session_start_equity_cents=100_000,
        open_risk_cents=300,
        pending_risk_cents=399,
        open_contracts=1,
        pending_contracts=1,
        available_margin_cents=1_005,
        entry_window_open=True,
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `canonical_daily_loss`

**Kind:** function · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Return session-start equity minus current equity, floored at zero.

**Exact API:** {py:obj}`trading.account.limits.canonical_daily_loss` · **Source:** [trading/account/limits.py:18](../../../../trading/account/limits.py#L18)

**Inputs and outputs:**

- **Args:**

  ```text
  session_start_equity: Equity at the start of the current loss session.
  equity: Current account equity.
  ```

- **Returns:**

  ```text
  Nonnegative realized daily loss.
  ```

**Observed usage:**

1. [test fixture: `test_daily_loss_is_positive_only_when_equity_is_below_session_start`](../../../../tests/unit/trading/test_account_limits_contract.py#L31)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_daily_loss_is_positive_only_when_equity_is_below_session_start(
    start: float, equity: float, expected: float
) -> None:
    assert canonical_daily_loss(start, equity) == expected
```

2. [test fixture: `test_daily_loss_is_start_minus_equity_when_losing`](../../../../tests/unit/trading/test_semantic_oracle_limits_sizing.py#L24)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_daily_loss_is_start_minus_equity_when_losing() -> None:
    # 10000 - 9700 = 300
    assert canonical_daily_loss(10000.0, 9700.0) == pytest.approx(300.0)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `daily_floor`

**Kind:** function · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Calculate the lowest permitted equity for the daily-loss rule.

**Exact API:** {py:obj}`trading.account.limits.daily_floor` · **Source:** [trading/account/limits.py:31](../../../../trading/account/limits.py#L31)

**Inputs and outputs:**

- **Args:**

  ```text
  session_start_equity: Equity at the start of the loss session.
  daily_loss_limit: Maximum permitted daily loss in account currency.
  ```

- **Returns:**

  ```text
  Equity floor for the session.
  ```

**Observed usage:**

1. [test fixture: `test_loss_floors_and_remaining_capacity_respect_exact_and_breached_boundaries`](../../../../tests/unit/trading/test_account_limits_contract.py#L35)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_loss_floors_and_remaining_capacity_respect_exact_and_breached_boundaries() -> None:
    assert daily_floor(100_000.0, 2_500.0) == 97_500.0
    assert remaining_daily_capacity(100_000.0, 99_000.0, 2_500.0) == 1_500.0
    assert remaining_daily_capacity(100_000.0, 97_500.0, 2_500.0) == 0.0
    assert remaining_daily_capacity(100_000.0, 96_000.0, 2_500.0) == 0.0
    assert remaining_account_capacity(98_000.0, 95_000.0) == 3_000.0
    assert remaining_account_capacity(95_000.0, 95_000.0) == 0.0
    assert remaining_account_capacity(94_000.0, 95_000.0) == 0.0
```

2. [test fixture: `test_daily_floor_is_start_minus_limit`](../../../../tests/unit/trading/test_semantic_oracle_limits_sizing.py#L34)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_daily_floor_is_start_minus_limit() -> None:
    # 10000 - 500 = 9500
    assert daily_floor(10000.0, 500.0) == pytest.approx(9500.0)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `remaining_account_capacity`

**Kind:** function · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Calculate equity available above the account floor.

**Exact API:** {py:obj}`trading.account.limits.remaining_account_capacity` · **Source:** [trading/account/limits.py:60](../../../../trading/account/limits.py#L60)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Current account equity.
  account_floor: Minimum permitted account equity.
  ```

- **Returns:**

  ```text
  Nonnegative capacity above the floor.
  ```

**Observed usage:**

1. [test fixture: `test_loss_floors_and_remaining_capacity_respect_exact_and_breached_boundaries`](../../../../tests/unit/trading/test_account_limits_contract.py#L39)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_loss_floors_and_remaining_capacity_respect_exact_and_breached_boundaries() -> None:
    assert daily_floor(100_000.0, 2_500.0) == 97_500.0
    assert remaining_daily_capacity(100_000.0, 99_000.0, 2_500.0) == 1_500.0
    assert remaining_daily_capacity(100_000.0, 97_500.0, 2_500.0) == 0.0
    assert remaining_daily_capacity(100_000.0, 96_000.0, 2_500.0) == 0.0
    assert remaining_account_capacity(98_000.0, 95_000.0) == 3_000.0
    assert remaining_account_capacity(95_000.0, 95_000.0) == 0.0
    assert remaining_account_capacity(94_000.0, 95_000.0) == 0.0
```

2. [test fixture: `test_remaining_account_capacity_above_floor_and_at_floor`](../../../../tests/unit/trading/test_semantic_oracle_limits_sizing.py#L49)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_remaining_account_capacity_above_floor_and_at_floor() -> None:
    # 9700 - 9000 = 700
    assert remaining_account_capacity(9700.0, 9000.0) == pytest.approx(700.0)
    # 8900 - 9000 = -100, floored at 0
    assert remaining_account_capacity(8900.0, 9000.0) == 0.0
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `remaining_daily_capacity`

**Kind:** function · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Calculate remaining loss capacity under the daily limit.

**Exact API:** {py:obj}`trading.account.limits.remaining_daily_capacity` · **Source:** [trading/account/limits.py:44](../../../../trading/account/limits.py#L44)

**Inputs and outputs:**

- **Args:**

  ```text
  session_start_equity: Equity at the start of the loss session.
  equity: Current account equity.
  daily_loss_limit: Maximum permitted daily loss.
  ```

- **Returns:**

  ```text
  Nonnegative remaining daily capacity.
  ```

**Observed usage:**

1. [test fixture: `test_loss_floors_and_remaining_capacity_respect_exact_and_breached_boundaries`](../../../../tests/unit/trading/test_account_limits_contract.py#L36)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_loss_floors_and_remaining_capacity_respect_exact_and_breached_boundaries() -> None:
    assert daily_floor(100_000.0, 2_500.0) == 97_500.0
    assert remaining_daily_capacity(100_000.0, 99_000.0, 2_500.0) == 1_500.0
    assert remaining_daily_capacity(100_000.0, 97_500.0, 2_500.0) == 0.0
    assert remaining_daily_capacity(100_000.0, 96_000.0, 2_500.0) == 0.0
    assert remaining_account_capacity(98_000.0, 95_000.0) == 3_000.0
    assert remaining_account_capacity(95_000.0, 95_000.0) == 0.0
    assert remaining_account_capacity(94_000.0, 95_000.0) == 0.0
```

2. [test fixture: `test_remaining_daily_capacity_is_equity_above_the_floor`](../../../../tests/unit/trading/test_semantic_oracle_limits_sizing.py#L39)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_remaining_daily_capacity_is_equity_above_the_floor() -> None:
    # floor 9500; 9700 - 9500 = 200
    assert remaining_daily_capacity(10000.0, 9700.0, 500.0) == pytest.approx(200.0)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FuturesAccountPolicy.from_config`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Resolve the same exact-cent settings for offline and live callers.

**Exact API:** {py:obj}`trading.account.limits.FuturesAccountPolicy.from_config` · **Source:** [trading/account/limits.py:225](../../../../trading/account/limits.py#L225)

**Inputs and outputs:**

- **Args:**

  ```text
  config: Resolved configuration rooted at the framework defaults.
  ```

- **Returns:**

  ```text
  The configured policy, or None when no policy ID has been configured.
  ```

- **Raises:**

  ```text
  ValueError: If the configured section or any required field is invalid.
  ```

**Observed usage:**

1. [test fixture: `futures_policy`](../../../../tests/unit/live/test_contract_coverage.py#L497)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                "round_trip_fee_per_contract_cents": 101,
                "margin_per_contract_cents": 1_005,
            }
        },
    )
    policy = FuturesAccountPolicy.from_config(cfg)
    assert policy is not None
    return policy
```

2. [test fixture: `test_futures_gate_refuses_missing_stale_and_synthetic_live_evidence`](../../../../tests/unit/live/test_contract_coverage.py#L557)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    futures_policy: FuturesAccountPolicy, futures_account: FuturesAccountView
) -> None:
    intent = _intent_fields(symbol="SYN")
    quote = MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    order = _futures_order_risk(futures_policy, intent, quote)
    default_policy = FuturesAccountPolicy.from_config(load_config())
    assert default_policy is None
    missing = RiskGate(_limits(), account_mode="futures_live", futures_policy=default_policy)
    assert missing.check(intent, quote, NOW).reason == "futures_policy_missing"
    live = RiskGate(_limits(), account_mode="futures_live", futures_policy=futures_policy)
    assert (
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FuturesAccountPolicy.identity_sha256`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Return the digest of every effective policy field.

**Exact API:** {py:obj}`trading.account.limits.FuturesAccountPolicy.identity_sha256` · **Source:** [trading/account/limits.py:263](../../../../trading/account/limits.py#L263)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 digest suitable for binding an order risk decision
  to this exact account-policy revision.
  ```

**Observed usage:**

1. [test fixture: `_futures_order_risk`](../../../../tests/unit/live/test_contract_coverage.py#L419)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        quote_source_ns=quote.source_ns,
        quote_receive_ns=quote.receive_ns,
        quote_sequence=quote.sequence,
        quote_bid_ticks=quote.bid_ticks,
        quote_ask_ticks=quote.ask_ticks,
        policy_identity_sha256=policy.identity_sha256,
        instrument_mapping_sha256="2" * 64,
    )
```

2. [test fixture: `test_durable_runtime_binds_futures_intent_to_clean_account_snapshot`](../../../../tests/unit/live/test_contract_coverage.py#L766)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )

    assert result.outcome == OrderState.ACKED, result
    assert order_risk.instrument_mapping_sha256 is not None
    assert oms.admission_binding == FuturesAdmissionBinding(
        policy_identity_sha256=futures_policy.identity_sha256,
        instrument_mapping_sha256=order_risk.instrument_mapping_sha256,
        risk_state_id="snapshot-1",
        risk_state_version=3,
        reconciliation_request_id="snapshot-1",
        snapshot_as_of_ns=NOW,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FuturesAccountPolicy.is_effective_at`

**Kind:** method · **Status:** stable · **Owner:** `trading.account.limits`

**Purpose:** Check evidence availability and policy validity at a decision timestamp.

**Exact API:** {py:obj}`trading.account.limits.FuturesAccountPolicy.is_effective_at` · **Source:** [trading/account/limits.py:249](../../../../trading/account/limits.py#L249)

**Inputs and outputs:**

- **Args:**

  ```text
  now_ns: Decision time in UTC nanoseconds.
  ```

- **Returns:**

  ```text
  Whether the policy applies at the decision time.
  ```

**Observed usage:**

1. [test fixture: `test_futures_rule_is_effective_until_exclusive_review_deadline`](../../../../tests/unit/trading/test_account_limits_contract.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_futures_rule_is_effective_until_exclusive_review_deadline(
    futures_policy: FuturesAccountPolicy, now_ns: int, effective: bool
) -> None:
    assert futures_policy.is_effective_at(now_ns) == effective
```

2. [production caller: `map_futures_lot_order_risk`](../../../../trading/risk/contracts.py#L302)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        raise ValueError("futures stop risk requires USD instrument currency")
    if instrument_master_sha256 != mapping.instrument_master_sha256:
        raise ValueError("instrument master identity mismatch")
    if policy.policy_id != mapping.policy_id or policy.symbol != instrument.instrument_id:
        raise ValueError("mapping policy or instrument identity mismatch")
    if not policy.is_effective_at(decision_time_ns):
        raise ValueError("decision time is outside the policy effective interval")
    if decision_time_ns < instrument.effective_from_ns or (
        instrument.effective_to_ns is not None and decision_time_ns >= instrument.effective_to_ns
    ):
        raise ValueError("decision time is outside the instrument effective interval")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
