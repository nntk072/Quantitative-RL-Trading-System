# Trading · `execution.costs`

This page contains 5 public callable records owned by `trading.execution.costs`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CostModel`

**Kind:** class · **Status:** stable · **Owner:** `trading.execution.costs`

**Purpose:** Holds cost parameters and computes fill costs.

**Exact API:** {py:obj}`trading.execution.costs.CostModel` · **Source:** [trading/execution/costs.py:14](../../../../trading/execution/costs.py#L14)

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

## `min_sl_points_floor`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.costs`

**Purpose:** Return the absolute minimum structural stop distance in price points.

**Exact API:** {py:obj}`trading.execution.costs.min_sl_points_floor` · **Source:** [trading/execution/costs.py:122](../../../../trading/execution/costs.py#L122)

**Inputs and outputs:**

- **Args:**

  ```text
  risk: Mapping-like ``risk`` config block.
  cost: Cost model of the run that will build the trade.
  ```

- **Returns:**

  ```text
  Floor in price points; ``0.0`` when both keys are off.
  ```

- **Raises:**

  ```text
  ValueError: If ``min_sl_cost_mult`` is negative or non-finite.
  ```

**Observed usage:**

1. [test fixture: `test_min_sl_points_floor_is_off_by_default`](../../../../tests/unit/trading/test_cost_model.py#L172)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_min_sl_points_floor_is_off_by_default() -> None:
    cost = CostModel(spread_points=0.6, slippage_points=5.0)

    assert min_sl_points_floor({}, cost) == 0.0
    assert min_sl_points_floor({"min_sl_points": 2.0}, cost) == 2.0
```

2. [test fixture: `test_min_sl_points_floor_follows_spread_and_slippage`](../../../../tests/unit/trading/test_cost_model.py#L179)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_min_sl_points_floor_follows_spread_and_slippage() -> None:
    cost = CostModel(spread_points=0.6, slippage_points=5.0)

    floor = min_sl_points_floor({"min_sl_cost_mult": 5.0}, cost)

    assert floor == pytest.approx(5.0 * (0.6 + 2 * 5.0))
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CostModel.bar_quote`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.costs`

**Purpose:** Derive bid/ask from close price using spread.

**Exact API:** {py:obj}`trading.execution.costs.CostModel.bar_quote` · **Source:** [trading/execution/costs.py:102](../../../../trading/execution/costs.py#L102)

**Inputs and outputs:**

- **Args:**

  ```text
  close (float): Bar close price (MT5 close = bid)
  bar_spread (float | None): Spread in points from data, or use default
  ```

- **Returns:**

  ```text
  tuple[float, float]: ``(bid, ask)`` prices; the spread is added to
  the close and no slippage is applied here.
  ```

**Observed usage:**

1. [test fixture: `test_bar_quote_derives_ask_from_close`](../../../../tests/unit/trading/test_cost_model.py#L70)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_bar_quote_derives_ask_from_close():
    c = CostModel(spread_points=0.6, point_size=0.01)
    bid, ask = c.bar_quote(close=20000.0)
    assert bid == pytest.approx(20000.0)
    assert ask == pytest.approx(20000.6)
```

2. [test fixture: `test_bar_quote_uses_default_then_per_bar_spread`](../../../../tests/unit/trading/test_semantic_oracle_costs.py#L48)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_bar_quote_uses_default_then_per_bar_spread() -> None:
    # Default: ask = 20000.0 + 0.6 = 20000.6. Explicit bar_spread 1.5: ask = 20000.0 + 1.5 = 20001.5.
    model = CostModel(spread_points=0.6)
    bid, ask = model.bar_quote(close=20000.0)
    assert bid == pytest.approx(20000.0)
    assert ask == pytest.approx(20000.6)
    bid, ask = model.bar_quote(close=20000.0, bar_spread=1.5)
    assert bid == pytest.approx(20000.0)
    assert ask == pytest.approx(20001.5)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CostModel.fill_price`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.costs`

**Purpose:** Select the executable side of an already adjusted market quote.

**Exact API:** {py:obj}`trading.execution.costs.CostModel.fill_price` · **Source:** [trading/execution/costs.py:75](../../../../trading/execution/costs.py#L75)

**Inputs and outputs:**

- **Args:**

  ```text
  bid (float): Bid price
  ask (float): Ask price
  direction (int): +1 for long (buy at ask), -1 for short (sell at bid)
  ```

- **Returns:**

  ```text
  Price from the selected quote side.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not ``-1`` or ``+1``.
  ```

**Observed usage:**

1. [test fixture: `test_fill_price_buy_is_ask`](../../../../tests/unit/trading/test_cost_model.py#L53)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fill_price_buy_is_ask():
    c = CostModel(spread_points=1.0, slippage_points=0.0)
    fill = c.fill_price(bid=99.5, ask=100.5, direction=1)
    assert fill == pytest.approx(100.5)
```

2. [test fixture: `test_fill_price_sell_is_bid`](../../../../tests/unit/trading/test_cost_model.py#L59)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fill_price_sell_is_bid():
    c = CostModel(spread_points=1.0, slippage_points=0.0)
    fill = c.fill_price(bid=99.5, ask=100.5, direction=-1)
    assert fill == pytest.approx(99.5)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `CostModel.total_cost`

**Kind:** method · **Status:** stable · **Owner:** `trading.execution.costs`

**Purpose:** Return the explicit transaction cost for one side of a trade.

**Exact API:** {py:obj}`trading.execution.costs.CostModel.total_cost` · **Source:** [trading/execution/costs.py:59](../../../../trading/execution/costs.py#L59)

**Inputs and outputs:**

- **Args:**

  ```text
  lots: Positive trade size in lots.
  direction: +1 = long, -1 = short (unused here but provided for extensibility).
  ```

- **Returns:**

  ```text
  ``commission_per_lot * lots`` in account currency.
  ```

**Observed usage:**

1. [test fixture: `test_total_cost_is_commission_only`](../../../../tests/unit/trading/test_cost_model.py#L65)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_total_cost_is_commission_only():
    c = CostModel(spread_points=0.6, commission_per_lot=3.0)
    assert c.total_cost(lots=2.0) == pytest.approx(6.0)
```

2. [test fixture: `test_commission_is_rate_times_lots`](../../../../tests/unit/trading/test_semantic_oracle_costs.py#L27)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_commission_is_rate_times_lots() -> None:
    # 2.5 per lot * 4.0 lots = 10.0; the direction argument does not change the fee.
    model = CostModel(commission_per_lot=2.5)
    assert model.total_cost(lots=4.0) == pytest.approx(10.0)
    assert model.total_cost(lots=4.0, direction=-1) == pytest.approx(10.0)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
