# Trading · `execution.broker`

This page contains 9 public callable records owned by `trading.execution.broker`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `Broker`

**Kind:** class · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Simple broker model used by the simulation execution layer.

**Exact API:** {py:obj}`trading.execution.broker.Broker` · **Source:** [trading/execution/broker.py:436](../../../../trading/execution/broker.py#L436)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `setUp`](../../../../tests/integration/backtest/test_broker_fill_accounting.py#L14)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def setUp(self):
    self.acc = AccountState(initial_balance=100_000.0)
    self.broker = Broker(cost_model=CostModel(commission_per_lot=2.0))
```

2. [test fixture: `test_mirrored_long_short_round_trip_and_mark_to_market`](../../../../tests/integration/backtest/test_broker_quote_parity.py#L16)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    def test_mirrored_long_short_round_trip_and_mark_to_market(self):
        quote = (99.5, 100.5)
        for direction in (1, -1):
            with self.subTest(direction=direction):
                account = AccountState(initial_balance=100_000.0)
                broker = Broker(cost_model=CostModel(commission_per_lot=2.0))
                position = broker.open_position(account, quote, 1.0, direction)
                self.assertIsNotNone(position)
                assert position is not None
                self.assertEqual(position.entry_price, 100.5 if direction == 1 else 99.5)
                self.assertAlmostEqual(account.balance, 99_998.0)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `Position`

**Kind:** class · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Open position state tracked by the broker adapter.

**Exact API:** {py:obj}`trading.execution.broker.Position` · **Source:** [trading/execution/broker.py:324](../../../../trading/execution/broker.py#L324)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `test_stop_wins_when_the_same_bar_crosses_ema`](../../../../tests/integration/backtest/test_entry_levels.py#L781)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        },
        index=idx,
    )
    feats = pd.DataFrame({"ema_21": np.full(n, 101.0)}, index=idx)
    env = TradingEnv(bars, feats, strategy_actions=True, obs_window=5)
    env.position = Position(
        direction=1,
        size=1.0,
        entry_price=100.0,
        margin_used=0.0,
        sl_price=99.0,
        tp_price=None,
        sl_initial_price=99.0,
        exit_mode="ema_21",
        stop_distance=1.0,
        sl_ref="last_swing_low",
        tp_ref="ema_21",
    )
    env.step_idx = 5
    env._check_sl_tp(BarView(100.0, 102.0, 98.5, 99.5), 100.0, 100.0, bar_idx=5)
    assert env.position is None
    assert env.trade_log[-1]["reason"] == "structure_sl"
    assert env.trade_log[-1]["price"] == pytest.approx(99.0)
```

2. [test fixture: `_case`](../../../../tests/integration/parity/target_close_fixture.py#L46)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        f"tp{slot}_price": (None if rng.random() < 0.3 else 20000.0 + slot) for slot in (1, 2, 3)
    }
    runner = rng.choice([0.0, 0.2, 0.5, 0.25, 0.1])
    slot = rng.choice([1, 2, 3])
    is_final = rng.random() < 0.5
    pos = Position(
        direction=1,
        size=size,
        entry_price=20000.0,
        margin_used=0.0,
        initial_size=initial,
        tp_initial_size=initial if rng.random() < 0.7 else None,
        tp_lot_fractions=tuple(fractions),
        tp_hit_mask=hit_mask,
        ema_runner_fraction=runner,
        **prices,
    )
    leg = target_close_size(pos, slot, is_final=is_final)
    return {
        "name": f"target_close_{index}",
        "size": size,
        "initial_size": initial,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `validate_execution_asset_class`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Reject asset classes that lack a complete execution profile.

**Exact API:** {py:obj}`trading.execution.broker.validate_execution_asset_class` · **Source:** [trading/execution/broker.py:265](../../../../trading/execution/broker.py#L265)

**Inputs and outputs:**

- **Args:**

  ```text
  asset_class: Configured asset class.
  futures_execution_profile: Validated futures profile required for futures execution.
  ```

- **Returns:**

  ```text
  The supported non-futures asset class.
  ```

- **Raises:**

  ```text
  ValueError: If the value is invalid or no compatible execution profile
      is available for the requested asset class.
  ```

**Observed usage:**

1. [production caller: `__post_init__`](../../../../trading/execution/broker.py#L462)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        validate_execution_asset_class(
            self.asset_class, futures_execution_profile=self.futures_execution_profile
        )
        if (
            isinstance(self.contract_size, bool)
            or not isinstance(self.contract_size, (int, float))
            or not isfinite(self.contract_size)
            or self.contract_size <= 0.0
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `Broker.close_position`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Close an open position (or part of it) and return (pnl, fill_price).

**Exact API:** {py:obj}`trading.execution.broker.Broker.close_position` · **Source:** [trading/execution/broker.py:669](../../../../trading/execution/broker.py#L669)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account that books the realised P&L.
  position: Position to close; reduced in place.
  quote: ``(bid, ask)`` prices for the fill.
  size: Lots to close; ``None`` closes everything, and a larger value
      is clamped to the remaining size. For futures, the requested lots
      must map to an integer number of contracts.
  contracts: Exact futures contract count to close. Use this when the
      mapping cannot represent one contract as a finite decimal lot size.
  exit_fill_levels: Exact price-priority futures exit fills from one
      finite-depth book, represented as ``(price_ticks, contracts)``.
      Required for futures so realized P&L uses the actual levels.
  ```

- **Returns:**

  ```text
  ``(realised_pnl, fill_price)``, with P&L net of commission. Futures
  return the volume-weighted price of the exact exit fill levels.
  ```

- **Raises:**

  ```text
  ValueError: If the position has no remaining quantity, ``size`` is
      non-finite or not positive, an exact futures contract close is
      unavailable, or ``quote`` is invalid.
  ```

**Observed usage:**

1. [test fixture: `test_mirrored_long_short_round_trip_and_mark_to_market`](../../../../tests/integration/backtest/test_broker_quote_parity.py#L25)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                self.assertEqual(position.entry_price, 100.5 if direction == 1 else 99.5)
                self.assertAlmostEqual(account.balance, 99_998.0)
                self.assertAlmostEqual(broker.mark_to_market(account, position, quote), -1.0)
                self.assertAlmostEqual(account.equity, 99_997.0)

                pnl1, fill1 = broker.close_position(account, position, quote, 0.4)
                pnl2, fill2 = broker.close_position(account, position, quote)
                expected_exit = 99.5 if direction == 1 else 100.5
                self.assertEqual((fill1, fill2), (expected_exit, expected_exit))
                self.assertAlmostEqual(pnl1, -1.2)
                self.assertAlmostEqual(pnl2, -1.8)
# … caller assertions omitted …
```

2. [test fixture: `_run_case`](../../../../tests/integration/parity/broker_f64_fixture.py#L122)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            partial = rng.random() < 0.4 and position.size > 0.5
            size = round(rng.uniform(0.1, position.size), 2) if partial else None
            op = {"op": "close", "size": size, **quote}
            ops.append(op)
            try:
                pnl, fill = broker.close_position(account, position, _as_quote(quote), size)
            except ValueError as exc:
                results.append({"status": "error", "message": str(exc)})
                continue
            results.append(
                {
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `Broker.mark_to_market`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Recompute and record unrealised P&L using the close-side price.

**Exact API:** {py:obj}`trading.execution.broker.Broker.mark_to_market` · **Source:** [trading/execution/broker.py:937](../../../../trading/execution/broker.py#L937)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account whose equity is updated from the unrealised P&L.
  position: Position to value.
  quote: ``(bid, ask)`` prices.
  ```

- **Returns:**

  ```text
  Unrealised P&L in account currency.
  ```

- **Raises:**

  ```text
  ValueError: If ``quote`` is invalid or the resulting equity is not finite.
  ```

**Observed usage:**

1. [test fixture: `test_mirrored_long_short_round_trip_and_mark_to_market`](../../../../tests/integration/backtest/test_broker_quote_parity.py#L22)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                position = broker.open_position(account, quote, 1.0, direction)
                self.assertIsNotNone(position)
                assert position is not None
                self.assertEqual(position.entry_price, 100.5 if direction == 1 else 99.5)
                self.assertAlmostEqual(account.balance, 99_998.0)
                self.assertAlmostEqual(broker.mark_to_market(account, position, quote), -1.0)
                self.assertAlmostEqual(account.equity, 99_997.0)

                pnl1, fill1 = broker.close_position(account, position, quote, 0.4)
                pnl2, fill2 = broker.close_position(account, position, quote)
                expected_exit = 99.5 if direction == 1 else 100.5
# … caller assertions omitted …
```

2. [test fixture: `_run_case`](../../../../tests/integration/parity/broker_f64_fixture.py#L104)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                )
        elif choice < 0.6:
            op = {"op": "mark", **quote}
            ops.append(op)
            try:
                unrealised = broker.mark_to_market(account, position, _as_quote(quote))
            except ValueError as exc:
                results.append({"status": "error", "message": str(exc)})
                continue
            results.append(
                {
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `Broker.open_futures_position`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Open using exact filled contracts and charge their policy fee.

**Exact API:** {py:obj}`trading.execution.broker.Broker.open_futures_position` · **Source:** [trading/execution/broker.py:546](../../../../trading/execution/broker.py#L546)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account state to update when the position opens.
  direction: Trade direction, either long (1) or short (-1).
  lots: Exact decimal lot quantity supplied as a string.
  contracts: Integer contracts filled. Under ``partial_ioc`` this may
      be smaller than the exact quantity represented by ``lots``.
  decision_time_ns: UTC nanoseconds when the order was decided.
  fill_time_ns: UTC nanoseconds when the fill occurred.
  available_contracts: Contracts available at the fill quote.
  fill_bid_ticks: Exact bid price in instrument ticks.
  fill_ask_ticks: Exact ask price in instrument ticks.
  fill_levels: Exact ``(price_ticks, contracts)`` pairs consumed in priority order.
  ```

- **Returns:**

  ```text
  The opened position, or ``None`` when quantity or available depth is insufficient.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Broker(...)
result = instance.open_futures_position(acc=..., direction=..., lots=..., contracts=..., decision_time_ns=..., fill_time_ns=..., available_contracts=..., fill_bid_ticks=..., fill_ask_ticks=..., fill_levels=...)
```

**Lifecycle context:** This callable participates in `Broker`: Simple broker model used by the simulation execution layer. Related public lifecycle methods: {py:obj}`trading.execution.broker.Broker.required_margin`, {py:obj}`trading.execution.broker.Broker.open_position`, {py:obj}`trading.execution.broker.Broker.open_futures_position`, {py:obj}`trading.execution.broker.Broker.close_position`, {py:obj}`trading.execution.broker.Broker.requested_futures_close_contracts`, {py:obj}`trading.execution.broker.Broker.mark_to_market`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `Broker.open_position`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Attempt to open a position.

**Exact API:** {py:obj}`trading.execution.broker.Broker.open_position` · **Source:** [trading/execution/broker.py:497](../../../../trading/execution/broker.py#L497)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Account charged for the opening cost; its equity is compared
      against the required margin.
  quote: ``(bid, ask)`` prices for the fill.
  lots: Requested size in lots; must be finite and positive.
  direction: Signed trade direction: 1 for long and -1 for short.
  ```

- **Returns:**

  ```text
  The new ``Position``, or ``None`` if ``direction`` is not ``+1`` or
  ``-1`` (engine action codes such as an exit action must never open
  a position), ``lots`` is non-finite or not positive, or equity is
  strictly below the required margin.
  ```

- **Raises:**

  ```text
  ValueError: If ``quote`` is invalid (see ``_validate_quote``).
  ```

**Observed usage:**

1. [test fixture: `test_mirrored_long_short_round_trip_and_mark_to_market`](../../../../tests/integration/backtest/test_broker_quote_parity.py#L17)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        quote = (99.5, 100.5)
        for direction in (1, -1):
            with self.subTest(direction=direction):
                account = AccountState(initial_balance=100_000.0)
                broker = Broker(cost_model=CostModel(commission_per_lot=2.0))
                position = broker.open_position(account, quote, 1.0, direction)
                self.assertIsNotNone(position)
                assert position is not None
                self.assertEqual(position.entry_price, 100.5 if direction == 1 else 99.5)
                self.assertAlmostEqual(account.balance, 99_998.0)
                self.assertAlmostEqual(broker.mark_to_market(account, position, quote), -1.0)
# … caller assertions omitted …
```

2. [test fixture: `_run_case`](../../../../tests/integration/parity/broker_f64_fixture.py#L85)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                else rng.uniform(0.01, 12.0)
            )
            op = {"op": "open", "direction": direction, "lots": lots, **quote}
            ops.append(op)
            try:
                opened = broker.open_position(account, _as_quote(quote), lots, direction)
            except ValueError as exc:
                results.append({"status": "error", "message": str(exc)})
                continue
            if opened is None:
                results.append({"status": "refused", "account": _account_snapshot(account)})
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `Broker.requested_futures_close_contracts`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Resolve a requested futures close to an exact bounded contract count.

**Exact API:** {py:obj}`trading.execution.broker.Broker.requested_futures_close_contracts` · **Source:** [trading/execution/broker.py:881](../../../../trading/execution/broker.py#L881)

**Inputs and outputs:**

- **Args:**

  ```text
  position: Exact open futures position to close.
  size: Optional lot quantity requested by a target or other caller.
  contracts: Optional exact contract quantity.
  ```

- **Returns:**

  ```text
  Requested close contracts clamped to the remaining position.
  ```

- **Raises:**

  ```text
  ValueError: If inputs are invalid or cannot map to whole contracts.
  ```

**Observed usage:**

1. [production caller: `close_position`](../../../../trading/execution/broker.py#L757)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                != position.futures_contracts * entry_fee_per_contract
                or position.futures_exit_fee_cents_remaining
                != position.futures_contracts * exit_fee_per_contract
            ):
                raise ValueError("futures position fee remainder differs from its contract count")
            close_contracts = self.requested_futures_close_contracts(
                position, size=size, contracts=contracts
            )
            if exit_fill_levels is None:
                raise ValueError("futures close requires exact finite-depth exit fill levels")
            futures_exit_levels = exit_fill_levels
            bid_ticks = _futures_price_ticks(bid, profile.instrument.tick_size)
            ask_ticks = _futures_price_ticks(ask, profile.instrument.tick_size)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `Broker.required_margin`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Calculate margin required to open the requested position.

**Exact API:** {py:obj}`trading.execution.broker.Broker.required_margin` · **Source:** [trading/execution/broker.py:483](../../../../trading/execution/broker.py#L483)

**Inputs and outputs:**

- **Args:**

  ```text
  price: Current instrument price.
  lots: Absolute number of lots requested.
  ```

- **Returns:**

  ```text
  Required margin in account currency.
  ```

**Observed usage:**

1. [production caller: `open_position`](../../../../trading/execution/broker.py#L532)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            raise ValueError("futures opens require exact contract and tick inputs")
        if direction not in (1, -1) or not isfinite(lots) or lots <= 0.0:
            return None
        bid, ask = _validate_quote(quote)
        fill = self.cost_model.fill_price(bid, ask, direction)
        margin = self.required_margin(fill, lots)
        if acc.equity < margin:
            return None
        cost = self.cost_model.total_cost(lots)
        acc.balance -= cost
        return Position(
# … caller assertions omitted …
```

2. [production caller: `close_position`](../../../../trading/execution/broker.py#L857)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                raise ValueError("futures close is missing its execution profile")
            acc.close_partial(pnl, remaining_open_pnl)
            position.size = remaining_size
            position.mark_price = exit_mark
            if self.asset_class != "futures":
                position.margin_used = self.required_margin(position.entry_price, position.size)
            else:
                profile = self.futures_execution_profile
                if profile is None:
                    raise ValueError("futures close is missing its execution profile")
                position.futures_entry_fill_ticks = remaining_fill_levels
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
