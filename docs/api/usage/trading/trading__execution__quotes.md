# Trading · `execution.quotes`

This page contains 10 public callable records owned by `trading.execution.quotes`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `adverse_points_vs_reference`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Uncapped adverse move, in points, of a tick fill against its reference price.

**Exact API:** {py:obj}`trading.execution.quotes.adverse_points_vs_reference` · **Source:** [trading/execution/quotes.py:52](../../../../trading/execution/quotes.py#L52)

**Inputs and outputs:**

- **Args:**

  ```text
  quote: Executable bid/ask pair at the fill tick.
  direction: Position side, +1 for long or -1 for short.
  reference: Bar open (entries), stop or breakeven level, or bar close (other market exits).
  opening: Whether the quote opens the position.
  ```

- **Returns:**

  ```text
  Non-negative adverse distance in price points; favorable moves give 0.0.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not ``-1`` or ``+1`` or ``reference``
      is not finite.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = adverse_points_vs_reference(quote=..., direction=..., reference=..., opening=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `adverse_tick_fill_quote`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Worsen only the transacted quote side by configured tick slippage.

**Exact API:** {py:obj}`trading.execution.quotes.adverse_tick_fill_quote` · **Source:** [trading/execution/quotes.py:10](../../../../trading/execution/quotes.py#L10)

**Inputs and outputs:**

- **Args:**

  ```text
  quote: Executable bid/ask pair.
  direction: Position side, +1 for long or -1 for short.
  slippage_points: Adverse price adjustment applied to the transacted side.
  opening: Whether the quote is used to open or close the position.
  ```

- **Returns:**

  ```text
  Adjusted bid/ask pair with the untouched side preserved. Opening a long
  raises the ask, opening a short lowers the bid, closing a long lowers
  the bid, and closing a short raises the ask.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not ``-1`` or ``+1``, or
      ``slippage_points`` is non-finite or negative.
  ```

**Observed usage:**

1. [test fixture: `_run_quote_case`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L114)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                _cost_model(args["cost_model"]),
            )
        )
    if op == "adverse_tick_fill_quote":
        return _tuple(
            adverse_tick_fill_quote(
                _tuple(args["quote"]),
                args["direction"],
                args["slippage_points"],
                opening=args["opening"],
            )
        )
    if op == "undo_adverse_tick_slippage_quote":
        return _tuple(
            undo_adverse_tick_slippage_quote(
                _tuple(args["quote"]),
# … caller assertions omitted …
```

2. [test fixture: `_scenario`](../../../../tests/integration/parity/tick_exit_f64_fixture.py#L132)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        size=size,
        entry_price=entry,
        margin_used=0.0,
        mark_price=entry,
    )
    adjusted = adverse_tick_fill_quote(
        (float(quote.bid), float(quote.ask)), direction, slippage, opening=False
    )
    pnl, fill = broker.close_position(account, position, adjusted, None)
    expected.update(
        {
            "entry_price": entry,
            "size": size,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `bar_stop_fill_quote`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Price a bar stop at its level or at a worse opening quote.

**Exact API:** {py:obj}`trading.execution.quotes.bar_stop_fill_quote` · **Source:** [trading/execution/quotes.py:276](../../../../trading/execution/quotes.py#L276)

**Inputs and outputs:**

- **Args:**

  ```text
  direction: Signed trade direction: 1 for long and -1 for short.
  stop_price: Stop level.
  bar_open: Bar open price (bid).
  raw_spread_points: Raw broker spread in points for the bar, or
      ``None`` to use the cost model's default spread.
  cost_model: Supplies the point size, default spread, and slippage.
  ```

- **Returns:**

  ```text
  ``(bid, ask)`` from ``protective_level_fill_quote`` at the trigger price.
  ```

**Observed usage:**

1. [test fixture: `test_trading_quote_contract_owns_protective_and_bar_stop_fills`](../../../../tests/integration/backtest/test_engine_execution_contract.py#L70)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trading_quote_contract_owns_protective_and_bar_stop_fills() -> None:
    model = CostModel(spread_points=0.6, point_size=0.01, slippage_points=5.0)

    assert protective_level_fill_quote(1, 100.0, model) == (95.0, 95.6)
    assert protective_level_fill_quote(-1, 100.0, model) == (104.4, 105.0)
    assert bar_stop_fill_quote(1, 100.0, 98.0, 80.0, model) == (93.0, 93.6)
    assert bar_stop_fill_quote(-1, 100.0, 102.0, 80.0, model) == (107.2, 107.8)
```

2. [test fixture: `_run_quote_case`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L104)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                args["direction"], args["hit_price"], _cost_model(args["cost_model"])
            )
        )
    if op == "bar_stop_fill_quote":
        return _tuple(
            bar_stop_fill_quote(
                args["direction"],
                args["stop_price"],
                args["bar_open"],
                args["raw_spread_points"],
                _cost_model(args["cost_model"]),
            )
        )
    if op == "adverse_tick_fill_quote":
        return _tuple(
            adverse_tick_fill_quote(
                _tuple(args["quote"]),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `bar_stop_trigger_price`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Return the price at which a protective stop triggers, allowing for a gap.

**Exact API:** {py:obj}`trading.execution.quotes.bar_stop_trigger_price` · **Source:** [trading/execution/quotes.py:248](../../../../trading/execution/quotes.py#L248)

**Inputs and outputs:**

- **Args:**

  ```text
  direction: Signed trade direction: 1 for long and -1 for short.
  stop_price: Stop level.
  bar_open: Bar open price (bid).
  opening_spread: Spread at the open, in price units.
  ```

- **Returns:**

  ```text
  Trigger price in price units.
  ```

**Observed usage:**

1. [production caller: `bar_stop_fill_quote`](../../../../trading/execution/quotes.py#L299)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def bar_stop_fill_quote(
    direction: int,
    stop_price: float,
    bar_open: float,
    raw_spread_points: float | None,
    cost_model: CostModel,
) -> tuple[float, float]:
    spread = raw_spread_to_price(raw_spread_points, cost_model.point_size)
    if spread is None:
        spread = float(cost_model.spread_points)
    trigger = bar_stop_trigger_price(direction, stop_price, bar_open, spread)
    return protective_level_fill_quote(direction, trigger, cost_model)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `exit_side_bar_range`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Return low/high OHLC bounds on the position's executable exit side.

**Exact API:** {py:obj}`trading.execution.quotes.exit_side_bar_range` · **Source:** [trading/execution/quotes.py:188](../../../../trading/execution/quotes.py#L188)

**Inputs and outputs:**

- **Args:**

  ```text
  direction: Position direction, ``1`` for long or ``-1`` for short.
  bid_low: Low bid price from the bar.
  bid_high: High bid price from the bar.
  spread_price_units: Recorded spread converted to price units, or
      ``None`` to use the configured default spread.
  cost_model: Cost model providing the default spread when needed.
  ```

- **Returns:**

  ```text
  The low and high prices for the position's executable exit side.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not ``-1`` or ``+1``.
  ```

**Observed usage:**

1. [test fixture: `_run_quote_case`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L132)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                opening=args["opening"],
            )
        )
    if op == "exit_side_bar_range":
        return _tuple(
            exit_side_bar_range(
                args["direction"],
                args["bid_low"],
                args["bid_high"],
                args["spread_price_units"],
                _cost_model(args.get("cost_model")),
            )
        )
    if op == "raw_spread_to_price":
        return raw_spread_to_price(args["raw_spread_points"], args["point_size"])
    raise UnknownOperationError(op)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `protective_level_fill_quote`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Build a bid/ask quote that executes a protective level with adverse slippage.

**Exact API:** {py:obj}`trading.execution.quotes.protective_level_fill_quote` · **Source:** [trading/execution/quotes.py:223](../../../../trading/execution/quotes.py#L223)

**Inputs and outputs:**

- **Args:**

  ```text
  direction: Signed trade direction: 1 for long and -1 for short.
  hit_price: Protective level price that was reached.
  cost_model: Supplies the spread and the slippage applied to the level.
  ```

- **Returns:**

  ```text
  ``(bid, ask)``. A long exit fills at ``bid = hit_price - slippage``
  with the ask above it by the spread. Any other direction value is
  treated as a short: ``ask = hit_price + slippage`` with the bid below
  it by the spread.
  ```

**Observed usage:**

1. [test fixture: `test_trading_quote_contract_owns_protective_and_bar_stop_fills`](../../../../tests/integration/backtest/test_engine_execution_contract.py#L68)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_trading_quote_contract_owns_protective_and_bar_stop_fills() -> None:
    model = CostModel(spread_points=0.6, point_size=0.01, slippage_points=5.0)

    assert protective_level_fill_quote(1, 100.0, model) == (95.0, 95.6)
    assert protective_level_fill_quote(-1, 100.0, model) == (104.4, 105.0)
    assert bar_stop_fill_quote(1, 100.0, 98.0, 80.0, model) == (93.0, 93.6)
    assert bar_stop_fill_quote(-1, 100.0, 102.0, 80.0, model) == (107.2, 107.8)
```

2. [test fixture: `_scenario`](../../../../tests/integration/parity/bar_exit_f64_fixture.py#L117)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        _minutes_per_step=1.0,
        position=SimpleNamespace(
            entry_timestamp=None if entry is None else pd.Timestamp(entry, unit="ns", tz="UTC")
        ),
    )
    env_like._sl_tp_fill_quote = lambda d, h: protective_level_fill_quote(d, h, cost)
    bar = SimpleNamespace(open=bar_open, high=bar_high, low=bar_low, spread=raw_spread)
    exit_range = env_like._exit_side_bar_range(bar, direction)
    stop_quote = env_like._stop_fill_quote(bar, direction, level)
    protective = protective_level_fill_quote(direction, level, cost)
    try:
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `quote_from_bar_price`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Build a quote from a bar price and raw broker spread points.

**Exact API:** {py:obj}`trading.execution.quotes.quote_from_bar_price` · **Source:** [trading/execution/quotes.py:170](../../../../trading/execution/quotes.py#L170)

**Inputs and outputs:**

- **Args:**

  ```text
  cost_model: Supplies the point size and the fallback spread.
  price: Bar price, treated as the bid.
  spread_points: Raw broker spread in points, or ``None`` to use the
      cost model's default spread.
  ```

- **Returns:**

  ```text
  ``(bid, ask)`` with ``bid = price`` and ``ask = price + spread``.
  ```

**Observed usage:**

1. [test fixture: `test_bar_quote_contract_converts_raw_spread_and_uses_default_when_missing`](../../../../tests/integration/backtest/test_engine_execution_contract.py#L79)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_bar_quote_contract_converts_raw_spread_and_uses_default_when_missing() -> None:
    model = CostModel(spread_points=0.6, point_size=0.01)

    assert raw_spread_to_price(80.0, model.point_size) == 0.8
    assert raw_spread_to_price(float("nan"), model.point_size) is None
    assert quote_from_bar_price(model, 100.0, 80.0) == (100.0, 100.8)
    assert quote_from_bar_price(model, 100.0, None) == (100.0, 100.6)
```

2. [test fixture: `_run_quote_case`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L82)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    if op == "quote_from_bar_price":
        return _tuple(
            quote_from_bar_price(
                _cost_model(args["cost_model"]), args["price"], args["spread_points"]
            )
        )
    if op == "quote_default_spread_is_price_units":
        return _tuple(_cost_model(args["cost_model"]).bar_quote(close=args["close"]))
    if op == "fill_price":
        return _cost_model(args["cost_model"]).fill_price(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `raw_spread_to_price`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Convert a broker-reported spread to price units, preserving missing values.

**Exact API:** {py:obj}`trading.execution.quotes.raw_spread_to_price` · **Source:** [trading/execution/quotes.py:153](../../../../trading/execution/quotes.py#L153)

**Inputs and outputs:**

- **Args:**

  ```text
  raw_spread_points: Broker-reported spread in points, or ``None`` if missing.
  point_size: Price increment of one point.
  ```

- **Returns:**

  ```text
  ``raw_spread_points * point_size`` in price units, or ``None`` when the
  input is ``None`` or non-finite.
  ```

**Observed usage:**

1. [test fixture: `test_bar_quote_contract_converts_raw_spread_and_uses_default_when_missing`](../../../../tests/integration/backtest/test_engine_execution_contract.py#L77)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_bar_quote_contract_converts_raw_spread_and_uses_default_when_missing() -> None:
    model = CostModel(spread_points=0.6, point_size=0.01)

    assert raw_spread_to_price(80.0, model.point_size) == 0.8
    assert raw_spread_to_price(float("nan"), model.point_size) is None
    assert quote_from_bar_price(model, 100.0, 80.0) == (100.0, 100.8)
    assert quote_from_bar_price(model, 100.0, None) == (100.0, 100.6)
```

2. [test fixture: `_scenario`](../../../../tests/integration/parity/bar_exit_f64_fixture.py#L153)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "slippage_points": slippage_points,
            "point_size": point_size,
        },
        "max_tick_quote_wait_ms": MAX_WAIT_MS,
        "expected": {
            "raw_spread_price": raw_spread_to_price(
                None if np.isnan(raw_spread) else raw_spread, point_size
            ),
            "exit_range": [float(exit_range[0]), float(exit_range[1])],
            "stop_fill": [float(stop_quote[0]), float(stop_quote[1])],
            "protective": [float(protective[0]), float(protective[1])],
            "untriggered": untriggered_value,
        },
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `undo_adverse_quote_level_slippage`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Undo a modeled protective-level adjustment applied to the whole quote.

**Exact API:** {py:obj}`trading.execution.quotes.undo_adverse_quote_level_slippage` · **Source:** [trading/execution/quotes.py:125](../../../../trading/execution/quotes.py#L125)

**Inputs and outputs:**

- **Args:**

  ```text
  quote: Bid and ask after a whole-quote adjustment.
  direction: Position direction, ``1`` for long or ``-1`` for short.
  slippage_points: Quote shift in instrument points.
  opening: Whether the fill opened the position.
  ```

- **Returns:**

  ```text
  Bid and ask before the modeled quote-level shift.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not ``-1`` or ``+1``, or
      ``slippage_points`` is non-finite or negative.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = undo_adverse_quote_level_slippage(quote=..., direction=..., slippage_points=..., opening=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `undo_adverse_tick_slippage_quote`

**Kind:** function · **Status:** stable · **Owner:** `trading.execution.quotes`

**Purpose:** Recover the executable quote before an already-applied adverse adjustment.

**Exact API:** {py:obj}`trading.execution.quotes.undo_adverse_tick_slippage_quote` · **Source:** [trading/execution/quotes.py:89](../../../../trading/execution/quotes.py#L89)

**Inputs and outputs:**

- **Args:**

  ```text
  quote: Bid and ask after tick-side slippage was applied.
  direction: Position direction, ``1`` for long or ``-1`` for short.
  slippage_points: Adverse adjustment in instrument points.
  opening: Whether the fill opened the position.
  ```

- **Returns:**

  ```text
  Bid and ask before the modeled slippage adjustment.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not ``-1`` or ``+1``, or
      ``slippage_points`` is non-finite or negative.
  ```

**Observed usage:**

1. [test fixture: `_run_quote_case`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L123)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                opening=args["opening"],
            )
        )
    if op == "undo_adverse_tick_slippage_quote":
        return _tuple(
            undo_adverse_tick_slippage_quote(
                _tuple(args["quote"]),
                args["direction"],
                args["slippage_points"],
                opening=args["opening"],
            )
        )
    if op == "exit_side_bar_range":
        return _tuple(
            exit_side_bar_range(
                args["direction"],
# … caller assertions omitted …
```

2. [test fixture: `test_undo_recovers_the_quote_before_adverse_slippage`](../../../../tests/unit/trading/test_semantic_oracle_properties.py#L76)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_undo_recovers_the_quote_before_adverse_slippage(
    quote: tuple[float, float], direction: int, slippage: float, opening: bool
) -> None:
    applied = adverse_tick_fill_quote(quote, direction, slippage, opening=opening)
    restored = undo_adverse_tick_slippage_quote(applied, direction, slippage, opening=opening)
    assert restored[0] == pytest.approx(quote[0], abs=1e-9)
    assert restored[1] == pytest.approx(quote[1], abs=1e-9)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
