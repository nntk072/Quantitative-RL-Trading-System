# Trading · `execution.broker`

This page contains 6 public callable records owned by `trading.execution.broker`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `Broker`

**Kind:** class · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Simple broker model used by the simulation execution layer.

**Exact API:** {py:obj}`trading.execution.broker.Broker` · **Source:** [trading/execution/broker.py:129](../../../../trading/execution/broker.py#L129)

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

**Exact API:** {py:obj}`trading.execution.broker.Position` · **Source:** [trading/execution/broker.py:46](../../../../trading/execution/broker.py#L46)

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

## `Broker.close_position`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Close an open position (or part of it) and return (pnl, fill_price).

**Exact API:** {py:obj}`trading.execution.broker.Broker.close_position` · **Source:** [trading/execution/broker.py:209](../../../../trading/execution/broker.py#L209)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Acc used by the operation described above.
  position: Position used by the operation described above.
  quote: Quote used by the operation described above.
  size: Size used by the operation described above.
  ```

- **Returns:**

  ```text
  tuple of (realised_pnl, fill_price)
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

**Exact API:** {py:obj}`trading.execution.broker.Broker.mark_to_market` · **Source:** [trading/execution/broker.py:257](../../../../trading/execution/broker.py#L257)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Acc used by the operation described above.
  position: Position used by the operation described above.
  quote: Quote used by the operation described above.
  ```

- **Returns:**

  ```text
  Numeric result returned by ``mark_to_market``.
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

## `Broker.open_position`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Attempt to open a position.

**Exact API:** {py:obj}`trading.execution.broker.Broker.open_position` · **Source:** [trading/execution/broker.py:166](../../../../trading/execution/broker.py#L166)

**Inputs and outputs:**

- **Args:**

  ```text
  acc: Acc used by the operation described above.
  quote: Quote used by the operation described above.
  lots: Numeric value used for the lots.
  direction: Signed trade direction: 1 for long and -1 for short.
  ```

- **Returns:**

  ```text
  Result of attempt to open a position.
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

## `Broker.required_margin`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.broker`

**Purpose:** Calculate margin required to open the requested position.

**Exact API:** {py:obj}`trading.execution.broker.Broker.required_margin` · **Source:** [trading/execution/broker.py:154](../../../../trading/execution/broker.py#L154)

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

1. [production caller: `open_position`](../../../../trading/execution/broker.py#L195)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            # must never reach open_position. Reject rather than open a
            # bogus position with an undefined side.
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

2. [production caller: `close_position`](../../../../trading/execution/broker.py#L253)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        position.size -= close_size
        if position.size <= 1e-9:
            position.size = 0.0
            position.margin_used = 0.0
        else:
            position.margin_used = self.required_margin(position.entry_price, position.size)
            self.mark_to_market(acc, position, quote)
        return pnl, fill
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
