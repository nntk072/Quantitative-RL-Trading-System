# Trading · `risk.contracts`

This page contains 10 public callable records owned by `trading.risk.contracts`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `FuturesLotMapping`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Versioned evidence that maps simulator lots to exact futures contracts.

**Exact API:** {py:obj}`trading.risk.contracts.FuturesLotMapping` · **Source:** [trading/risk/contracts.py:191](../../../../trading/risk/contracts.py#L191)

**Inputs and outputs:**

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FuturesLotMapping(...)
```

**Lifecycle context:** Versioned evidence that maps simulator lots to exact futures contracts.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `FuturesOrderRisk`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Exact-cent risk estimate for one futures entry intent.

**Exact API:** {py:obj}`trading.risk.contracts.FuturesOrderRisk` · **Source:** [trading/risk/contracts.py:124](../../../../trading/risk/contracts.py#L124)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_futures_order_risk`](../../../../tests/unit/live/test_contract_coverage.py#L405)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
intent = intent or _intent_fields(symbol="SYN")
quote = quote or MarketQuote("SYN", 100, 105, NOW, NOW, 1)
return FuturesOrderRisk(
    intent.client_order_id,
    intent.symbol,
    intent.lots,
    stop_risk_cents,
    side=intent.side.value,
    kind=intent.kind.value,
    limit_ticks=intent.limit_ticks,
    protective=intent.protective,
    quote_source_ns=quote.source_ns,
    quote_receive_ns=quote.receive_ns,
    quote_sequence=quote.sequence,
    quote_bid_ticks=quote.bid_ticks,
    quote_ask_ticks=quote.ask_ticks,
    policy_identity_sha256=policy.identity_sha256,
    instrument_mapping_sha256="2" * 64,
)
```

2. [test fixture: `_bound_order`](../../../../tests/unit/trading/test_account_limits_contract.py#L94)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _bound_order(
    policy: FuturesAccountPolicy, *, contracts: int = 1, stop_risk_cents: int = 800
) -> FuturesOrderRisk:
    return FuturesOrderRisk(
        "order-1",
        policy.symbol,
        contracts,
        stop_risk_cents,
        policy_identity_sha256=policy.identity_sha256,
        instrument_mapping_sha256="2" * 64,
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `RiskDecision`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Risk-policy result for one requested trade.

**Exact API:** {py:obj}`trading.risk.contracts.RiskDecision` · **Source:** [trading/risk/contracts.py:77](../../../../trading/risk/contracts.py#L77)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `decide`](../../../../tests/unit/trading/test_risk_policy_contract.py#L126)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def decide(self, state: RiskState, requested_risk: float) -> RiskDecision:
    del state
    amount = min(requested_risk, self.cap)
    return RiskDecision(allowed=amount > 0.0, risk_amount=amount)
```

2. [test fixture: `test_two_risk_policies_consume_the_same_semantic_state`](../../../../tests/unit/trading/test_risk_policy_contract.py#L151)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    policies: tuple[RiskPolicy, ...] = (_FixedCapPolicy(50.0), _DailyLossPolicy())

    decisions = tuple(policy.decide(state, requested_risk=200.0) for policy in policies)

    assert decisions == (
        RiskDecision(True, 50.0),
        RiskDecision(False, 0.0, "daily_loss_limit"),
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `RiskPolicy`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Evaluate requested risk without depending on a broker or policy model.

**Exact API:** {py:obj}`trading.risk.contracts.RiskPolicy` · **Source:** [trading/risk/contracts.py:107](../../../../trading/risk/contracts.py#L107)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RiskPolicy(...)
```

**Lifecycle context:** Evaluate requested risk without depending on a broker or policy model.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `RiskState`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Account risk state provided to a risk policy.

**Exact API:** {py:obj}`trading.risk.contracts.RiskState` · **Source:** [trading/risk/contracts.py:30](../../../../trading/risk/contracts.py#L30)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_two_risk_policies_consume_the_same_semantic_state`](../../../../tests/unit/trading/test_risk_policy_contract.py#L139)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_two_risk_policies_consume_the_same_semantic_state() -> None:
    state = RiskState(
        equity=100_000.0,
        daily_pnl=-400.0,
        open_risk=100.0,
        daily_loss_limit=500.0,
        daily_pnl_basis=RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
    )
    policies: tuple[RiskPolicy, ...] = (_FixedCapPolicy(50.0), _DailyLossPolicy())

    decisions = tuple(policy.decide(state, requested_risk=200.0) for policy in policies)

    assert decisions == (
# … caller assertions omitted …
```

2. [test fixture: `test_risk_state_and_decision_declare_supported_schema_versions`](../../../../tests/unit/trading/test_risk_policy_contract.py#L157)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_risk_state_and_decision_declare_supported_schema_versions() -> None:
    state = RiskState(
        100_000.0,
        -400.0,
        100.0,
        500.0,
        RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
    )
    decision = RiskDecision(True, 50.0)

    assert state.schema_version == RISK_STATE_SCHEMA_V1
    assert decision.schema_version == RISK_DECISION_SCHEMA_V1
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `decide_futures_entry`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Evaluate the same configured dollar limits in research and live admission.

**Exact API:** {py:obj}`trading.risk.contracts.decide_futures_entry` · **Source:** [trading/risk/contracts.py:488](../../../../trading/risk/contracts.py#L488)

**Inputs and outputs:**

- **Args:**

  ```text
  policy: Resolved dated account and instrument policy.
  state: Current reconciled account state, including durable latches.
  order: Risk estimate for the proposed entry.
  now_ns: Decision time in UTC nanoseconds.
  require_live_approval: Require official, approved automation evidence.
  ```

- **Returns:**

  ```text
  Full-size entry decision and any latches the caller must preserve.
  ```

**Observed usage:**

1. [test fixture: `test_futures_gate_matches_shared_admission_at_the_cent_boundary`](../../../../tests/unit/live/test_contract_coverage.py#L537)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    reason: str,
) -> None:
    intent, quote = _intent_fields(symbol="SYN"), MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    order = _futures_order_risk(futures_policy, intent, quote, stop_risk_cents)
    account = replace(futures_account, equity_cents=equity_cents)
    offline = decide_futures_entry(futures_policy, account, order, NOW)
    gate = RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy)
    assert gate.max_total_risk_cents == futures_policy.max_total_risk_cents
    decision = gate.check(
        intent,
        quote,
# … caller assertions omitted …
```

2. [test fixture: `test_futures_admission_includes_fees_pending_risk_and_exact_margin`](../../../../tests/unit/trading/test_account_limits_contract.py#L108)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_futures_admission_includes_fees_pending_risk_and_exact_margin(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    order = _bound_order(futures_policy)
    assert decide_futures_entry(futures_policy, account_view, order, 150).allowed
    assert (
        decide_futures_entry(
            futures_policy, account_view, replace(order, stop_risk_cents=801), 150
        ).reason
        == "trade_risk_limit"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `futures_order_reservation_cents`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Return stop risk plus round-trip fees for every requested contract.

**Exact API:** {py:obj}`trading.risk.contracts.futures_order_reservation_cents` · **Source:** [trading/risk/contracts.py:626](../../../../trading/risk/contracts.py#L626)

**Inputs and outputs:**

- **Args:**

  ```text
  policy: Effective fees for the account and instrument.
  order: Exact contract count and stop-risk estimate.
  ```

- **Returns:**

  ```text
  Integer-cent reservation required before an order is recorded.
  ```

**Observed usage:**

1. [test fixture: `test_futures_order_reservation_includes_round_trip_fees`](../../../../tests/unit/trading/test_account_limits_contract.py#L133)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_futures_order_reservation_includes_round_trip_fees(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    order = _bound_order(futures_policy, contracts=2)
    assert futures_order_reservation_cents(futures_policy, order) == 1_002
    assert (
        decide_futures_entry(
            futures_policy, replace(account_view, pending_contracts=3), order, 150
        ).reason
        == "contract_limit"
    )
```

2. [production caller: `_check_futures_entry_amounts`](../../../../trading/risk/contracts.py#L613)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        return FuturesRiskDecision(False, "futures_instrument_scope_mismatch")
    if not state.entry_window_open:
        return FuturesRiskDecision(False, "futures_entry_window_closed")
    if state.open_contracts + state.pending_contracts + order.contracts > policy.max_contracts:
        return FuturesRiskDecision(False, "contract_limit")
    trade_risk = futures_order_reservation_cents(policy, order)
    if trade_risk > policy.max_trade_risk_cents:
        return FuturesRiskDecision(False, "trade_risk_limit")
    total_risk = state.open_risk_cents + state.pending_risk_cents + trade_risk
    if total_risk > policy.max_total_risk_cents:
        return FuturesRiskDecision(False, "total_risk_limit")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `map_futures_lot_order_risk`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Convert synthetic lot and price inputs into exact contract and cent risk.

**Exact API:** {py:obj}`trading.risk.contracts.map_futures_lot_order_risk` · **Source:** [trading/risk/contracts.py:254](../../../../trading/risk/contracts.py#L254)

**Inputs and outputs:**

- **Args:**

  ```text
  mapping: Effective-dated lot conversion rule and provenance identity.
  instrument: Exact instrument tick, multiplier, and effective-date contract.
  instrument_master_sha256: Digest identifying the master that supplied ``instrument``.
  policy: Effective account risk policy bound by ``mapping.policy_id``.
  client_order_id: Stable identity for the proposed order.
  lots: Positive decimal lot quantity represented without binary float rounding.
  entry_price: Exact decimal entry price on the instrument's tick grid.
  stop_price: Exact decimal stop price on the instrument's tick grid.
  decision_time_ns: UTC nanosecond timestamp used to check every effective interval.
  ```

- **Returns:**

  ```text
  Futures order risk with integer contracts and fee-exclusive integer-cent stop risk.
  ```

- **Raises:**

  ```text
  ValueError: If identities/timing differ or any conversion is fractional.
  TypeError: If float inputs are supplied for exact-valued quantities.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = map_futures_lot_order_risk(mapping=..., instrument=..., instrument_master_sha256=..., policy=..., client_order_id=..., lots=..., entry_price=..., stop_price=..., decision_time_ns=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `map_futures_tick_order_risk`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Convert exact lots and source ticks into fee-exclusive integer-cent stop risk.

**Exact API:** {py:obj}`trading.risk.contracts.map_futures_tick_order_risk` · **Source:** [trading/risk/contracts.py:348](../../../../trading/risk/contracts.py#L348)

**Inputs and outputs:**

- **Args:**

  ```text
  mapping: Effective-dated exact lot-to-contract mapping.
  instrument: Effective-dated instrument tick and multiplier specification.
  instrument_master_sha256: Digest binding the mapping to its source master.
  policy: Effective-dated account risk and margin policy.
  client_order_id: Stable caller-assigned ID for idempotent order handling.
  lots: Exact decimal lot quantity.
  entry_ticks: Integer entry price in instrument ticks.
  stop_ticks: Integer protective stop price in instrument ticks.
  side: Order side, ``"buy"`` or ``"sell"``.
  decision_time_ns: UTC nanoseconds used to validate effective intervals.
  ```

- **Returns:**

  ```text
  Exact contract count and stop risk in integer cents.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = map_futures_tick_order_risk(mapping=..., instrument=..., instrument_master_sha256=..., policy=..., client_order_id=..., lots=..., entry_ticks=..., stop_ticks=..., side=..., decision_time_ns=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `RiskPolicy.decide`

**Kind:** method · **Status:** stable · **Owner:** `trading.risk.contracts`

**Purpose:** Evaluate requested risk against the current account state.

**Exact API:** {py:obj}`trading.risk.contracts.RiskPolicy.decide` · **Source:** [trading/risk/contracts.py:110](../../../../trading/risk/contracts.py#L110)

**Inputs and outputs:**

- **Args:**

  ```text
  state: Current account and open-risk state.
  requested_risk: Agent-requested risk amount.
  ```

- **Returns:**

  ```text
  Approved risk decision and any policy reason.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RiskPolicy(...)
result = instance.decide(state=..., requested_risk=...)
```

**Lifecycle context:** This callable participates in `RiskPolicy`: Evaluate requested risk without depending on a broker or policy model. Related public lifecycle methods: {py:obj}`trading.risk.contracts.RiskPolicy.decide`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
