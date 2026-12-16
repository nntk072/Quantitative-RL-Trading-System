# Integrations · `mt5.domain.trader`

This page contains 8 public callable records owned by `integrations.mt5.domain.trader`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `MT5Trader`

**Kind:** class · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Execution adapter for submitting and managing MetaTrader positions.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader` · **Source:** [integrations/mt5/domain/trader.py:13](../../../../integrations/mt5/domain/trader.py#L13)

**Observed usage:**

1. [test fixture: `test_send_to_break_even_modifies_stop_only_after_profit_threshold`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L79)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            }
        ]
    )
    monkeypatch.setattr(mt5, "order_send", lambda order: submitted.append(order), raising=False)

    MT5Trader().send_to_break_even(positions, percentage=0.5)

    assert len(submitted) == 1
    assert submitted[0] == {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": "US100",
# … caller assertions omitted …
```

2. [test fixture: `test_calculate_position_size_converts_stop_distance_to_lots`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L126)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "account_info",
        lambda: SimpleNamespace(balance=10_000.0),
        raising=False,
    )

    lots = MT5Trader().calculate_position_size("US100", stop_loss=98.0, per_to_risk=0.01)

    assert lots == pytest.approx(2.5)
    assert calls == [
        ("select", ("US100", True)),
        ("tick", "US100"),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MT5Trader`

**Kind:** class · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Execution adapter for submitting and managing MetaTrader positions.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader` · **Source:** [integrations/mt5/domain/trader.py:13](../../../../integrations/mt5/domain/trader.py#L13)

**Observed usage:**

1. [test fixture: `test_send_to_break_even_modifies_stop_only_after_profit_threshold`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L79)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            }
        ]
    )
    monkeypatch.setattr(mt5, "order_send", lambda order: submitted.append(order), raising=False)

    MT5Trader().send_to_break_even(positions, percentage=0.5)

    assert len(submitted) == 1
    assert submitted[0] == {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": "US100",
# … caller assertions omitted …
```

2. [test fixture: `test_calculate_position_size_converts_stop_distance_to_lots`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L126)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "account_info",
        lambda: SimpleNamespace(balance=10_000.0),
        raising=False,
    )

    lots = MT5Trader().calculate_position_size("US100", stop_loss=98.0, per_to_risk=0.01)

    assert lots == pytest.approx(2.5)
    assert calls == [
        ("select", ("US100", True)),
        ("tick", "US100"),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MT5Trader.calculate_position_size`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Size a position so that the stop distance risks a fraction of the account balance.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader.calculate_position_size` · **Source:** [integrations/mt5/domain/trader.py:365](../../../../integrations/mt5/domain/trader.py#L365)

**Inputs and outputs:**

- **Args:**

  ```text
  symbol: Broker symbol whose tick size and tick value determine sizing.
  stop_loss: Stop-loss price level, not a distance.
  per_to_risk: Fraction of the account balance to risk, such as ``0.01``.
  ```

- **Returns:**

  ```text
  Position size in lots, rounded to two decimals.
  ```

- **Raises:**

  ```text
  ZeroDivisionError: If the stop is at the mid price, or the tick size
      or tick value is zero.
  AttributeError: If the terminal returns ``None`` for the tick, symbol
      info, or account info, because those values are read without checks.
  ```

**Observed usage:**

1. [test fixture: `test_calculate_position_size_converts_stop_distance_to_lots`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L126)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "account_info",
        lambda: SimpleNamespace(balance=10_000.0),
        raising=False,
    )

    lots = MT5Trader().calculate_position_size("US100", stop_loss=98.0, per_to_risk=0.01)

    assert lots == pytest.approx(2.5)
    assert calls == [
        ("select", ("US100", True)),
        ("tick", "US100"),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MT5Trader.close_positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Send a market close for each open position that matches the filters.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader.close_positions` · **Source:** [integrations/mt5/domain/trader.py:90](../../../../integrations/mt5/domain/trader.py#L90)

**Inputs and outputs:**

- **Args:**

  ```text
  robot_name: Strategy name that is placed in each close comment.
  symbol: Optional broker symbol filter.
  position_type: Optional MetaTrader position type filter.
  magic_number: Only positions with this magic number are closed.
  ```

- **Raises:**

  ```text
  ValueError: If open positions are returned without a ``magic`` column,
      so ownership cannot be verified.
  ```

**Observed usage:**

1. [test fixture: `test_close_position_skips_request_when_quote_is_unavailable`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L186)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    monkeypatch.setattr(trader, "get_all_positions", lambda: positions)
    monkeypatch.setattr(mt5, "symbol_info", lambda _symbol: _symbol_info(), raising=False)
    monkeypatch.setattr(mt5, "symbol_info_tick", lambda _symbol: None, raising=False)
    monkeypatch.setattr(mt5, "order_send", lambda request: requests.append(request), raising=False)

    trader.close_positions("test", symbol="US100", magic_number=42)

    assert requests == []
```

2. [test fixture: `test_close_position_skips_request_when_symbol_metadata_is_unusable`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L218)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        lambda _symbol: SimpleNamespace(bid=99.9, ask=100.1),
        raising=False,
    )
    monkeypatch.setattr(mt5, "order_send", lambda request: requests.append(request), raising=False)

    trader.close_positions("test", symbol="US100", magic_number=42)

    assert requests == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MT5Trader.get_all_positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Return every open position as a frame, or an empty frame when none can be read.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader.get_all_positions` · **Source:** [integrations/mt5/domain/trader.py:237](../../../../integrations/mt5/domain/trader.py#L237)

**Inputs and outputs:**

- **Returns:**

  ```text
  DataFrame with one row per open position and one column per position
  field, or an empty DataFrame.
  ```

**Observed usage:**

1. [test fixture: `test_get_all_positions_returns_empty_frame_for_missing_or_empty_snapshot`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L257)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_get_all_positions_returns_empty_frame_for_missing_or_empty_snapshot(
    monkeypatch: pytest.MonkeyPatch, broker_positions: object
) -> None:
    monkeypatch.setattr(mt5, "positions_get", lambda: broker_positions, raising=False)

    positions = MT5Trader().get_all_positions()

    assert positions.empty
    assert list(positions.columns) == []
```

2. [test fixture: `test_get_all_positions_returns_empty_frame_when_snapshot_query_raises`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L271)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_get_all_positions_returns_empty_frame_when_snapshot_query_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_query_error() -> None:
        raise RuntimeError("terminal disconnected")

    monkeypatch.setattr(mt5, "positions_get", raise_query_error, raising=False)

    positions = MT5Trader().get_all_positions()

    assert positions.empty
    assert list(positions.columns) == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MT5Trader.get_opened_positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Return the number of open positions that match the filters, with their rows.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader.get_opened_positions` · **Source:** [integrations/mt5/domain/trader.py:190](../../../../integrations/mt5/domain/trader.py#L190)

**Inputs and outputs:**

- **Args:**

  ```text
  symbol: Optional broker symbol filter.
  position_type: Optional MetaTrader position type filter.
  magic_number: Optional strategy ownership filter. When given, the
      positions must carry a ``magic`` column.
  ```

- **Returns:**

  ```text
  Pair of the count of matching positions and the filtered position frame.
  The count is ``0`` when the terminal reports no positions.
  ```

- **Raises:**

  ```text
  RuntimeError: If ``positions_get`` raises or returns ``None``.
  ValueError: If ``magic_number`` is given and the positions have no ``magic`` column.
  ```

**Observed usage:**

1. [test fixture: `test_get_opened_positions_filters_by_strategy_magic_number`](../../../../tests/unit/live/test_mt5_trader_quotes.py#L407)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            Position(ticket=18, symbol="US100.cash", type=mt5.ORDER_TYPE_BUY, magic=99),
        ),
        raising=False,
    )

    count, positions = trader.get_opened_positions(
        "US100.cash", mt5.ORDER_TYPE_BUY, magic_number=42
    )

    assert count == 1
    assert positions["ticket"].tolist() == [17]
```

2. [test fixture: `test_get_opened_positions_does_not_turn_broker_failure_into_no_positions`](../../../../tests/unit/live/test_mt5_trader_quotes.py#L423)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_get_opened_positions_does_not_turn_broker_failure_into_no_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trader = MT5Trader()
    monkeypatch.setattr(mt5, "positions_get", lambda: None, raising=False)
    monkeypatch.setattr(mt5, "last_error", lambda: (1, "terminal unavailable"), raising=False)

    with pytest.raises(RuntimeError, match="terminal unavailable"):
        trader.get_opened_positions("US100.cash", mt5.ORDER_TYPE_BUY, magic_number=42)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MT5Trader.open_position`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Send a market order, attaching the stop and target when given.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader.open_position` · **Source:** [integrations/mt5/domain/trader.py:16](../../../../integrations/mt5/domain/trader.py#L16)

**Inputs and outputs:**

- **Args:**

  ```text
  symbol: Broker symbol to trade.
  volume: Requested position size in lots.
  position_type: MetaTrader ``ORDER_TYPE_BUY`` or ``ORDER_TYPE_SELL`` code.
  comment: Broker-visible order comment.
  magic_number: Strategy identifier stored with the order.
  sl: Optional stop-loss price.
  tp: Optional take-profit price.
  ```

- **Returns:**

  ```text
  The ``order_send`` result, which may carry a non-success retcode, or
  ``None`` when the order was refused or AutoTrading is disabled.
  ```

**Observed usage:**

1. [test fixture: `test_open_position_returns_none_when_terminal_disables_autotrading`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L165)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "order_send",
        send_order,
        raising=False,
    )

    result = MT5Trader().open_position("US100", 0.1, mt5.ORDER_TYPE_BUY, "test", 42, 99.0, 102.0)

    assert result is None
    assert len(requests) == 1
    assert requests[0]["sl"] == 99.0
    assert requests[0]["tp"] == 102.0
```

2. [test fixture: `test_open_position_uses_a_fill_mode_supported_by_symbol`](../../../../tests/unit/live/test_mt5_trader_quotes.py#L164)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "order_send",
        send_order,
        raising=False,
    )

    result = MT5Trader().open_position("US100.cash", 0.1, 0, "test", 42)

    assert result is not None
    assert submitted[0]["type_filling"] == expected
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MT5Trader.send_to_break_even`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.domain.trader`

**Purpose:** Move a position's stop-loss to its open price when its trigger condition holds.

**Exact API:** {py:obj}`integrations.mt5.domain.trader.MT5Trader.send_to_break_even` · **Source:** [integrations/mt5/domain/trader.py:259](../../../../integrations/mt5/domain/trader.py#L259)

**Inputs and outputs:**

- **Args:**

  ```text
  df: Open-position rows with ``symbol``, ``ticket``, ``price_open``,
      ``tp``, ``type``, and ``price_current`` columns.
  percentage: Fraction of the reference distance that must be covered
      before the stop moves.
  ```

**Observed usage:**

1. [test fixture: `test_send_to_break_even_modifies_stop_only_after_profit_threshold`](../../../../tests/unit/integrations/test_mt5_trader_management.py#L79)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            }
        ]
    )
    monkeypatch.setattr(mt5, "order_send", lambda order: submitted.append(order), raising=False)

    MT5Trader().send_to_break_even(positions, percentage=0.5)

    assert len(submitted) == 1
    assert submitted[0] == {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": "US100",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
