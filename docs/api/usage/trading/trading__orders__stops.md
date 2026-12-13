# Trading · `orders.stops`

This page contains 4 public callable records owned by `trading.orders.stops`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `filter_sl_candidates`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.stops`

**Purpose:** Keep SL levels strictly on the protective side and at least ``min_dist`` away.

**Exact API:** {py:obj}`trading.orders.stops.filter_sl_candidates` · **Source:** [trading/orders/stops.py:79](../../../../trading/orders/stops.py#L79)

**Inputs and outputs:**

- **Args:**

  ```text
  direction: Signed trade direction: 1 for long and -1 for short.
  entry_price: Proposed entry price.
  candidates: ``(name, level)`` pairs in input order.
  min_dist: Minimum entry-to-stop distance in price units.
  ```

- **Returns:**

  ```text
  The surviving ``(name, level)`` pairs in input order.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = filter_sl_candidates(direction=..., entry_price=..., candidates=..., min_dist=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `manipulation_state`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.stops`

**Purpose:** Return the PO3 manipulation state that filters structural stops.

**Exact API:** {py:obj}`trading.orders.stops.manipulation_state` · **Source:** [trading/orders/stops.py:50](../../../../trading/orders/stops.py#L50)

**Inputs and outputs:**

- **Args:**

  ```text
  row: Feature row with the ``po3_manipulation_*`` flags.
  ```

- **Returns:**

  ```text
  ``"done"`` when the manipulation has ended, else ``"against"`` while it
  is active, else ``"none"``. The ended flag takes precedence.
  ```

**Observed usage:**

1. [production caller: `place_strategy_order`](../../../../trading/orders/entries.py#L366)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            known = bool(np.isfinite(value))
            if smallest_mult > 0.0:
                min_dist = max(float(min_dist), smallest_mult * float(value) if known else np.inf)
            if largest_mult > 0.0:
                max_dist = largest_mult * float(value) if known else 0.0
    state = manipulation_state(feat_row)
    buf = stop_buffer(buffer_pts)
    stops, stop_audit = stop_menu(
        strategy,
        direction=direction,
        entry_price=float(entry_price),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `stop_buffer`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.stops`

**Purpose:** Return the configured structural stop buffer, clamped at zero.

**Exact API:** {py:obj}`trading.orders.stops.stop_buffer` · **Source:** [trading/orders/stops.py:67](../../../../trading/orders/stops.py#L67)

**Inputs and outputs:**

- **Args:**

  ```text
  buffer_pts: Configured buffer in price points.
  ```

- **Returns:**

  ```text
  ``max(float(buffer_pts), 0.0)``.
  ```

**Observed usage:**

1. [production caller: `place_strategy_order`](../../../../trading/orders/entries.py#L367)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            if smallest_mult > 0.0:
                min_dist = max(float(min_dist), smallest_mult * float(value) if known else np.inf)
            if largest_mult > 0.0:
                max_dist = largest_mult * float(value) if known else 0.0
    state = manipulation_state(feat_row)
    buf = stop_buffer(buffer_pts)
    stops, stop_audit = stop_menu(
        strategy,
        direction=direction,
        entry_price=float(entry_price),
        row=feat_row,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `stop_menu`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.stops`

**Purpose:** Build structural stops and audit every rejected level.

**Exact API:** {py:obj}`trading.orders.stops.stop_menu` · **Source:** [trading/orders/stops.py:113](../../../../trading/orders/stops.py#L113)

**Inputs and outputs:**

- **Args:**

  ```text
  strategy: Provides ``sl_candidates(direction=, row=)`` and optionally
      ``sl_reference`` and ``manipulation_filter`` (``"against"`` or ``"follow"``).
  direction: Signed trade direction: 1 for long and -1 for short.
  entry_price: Proposed entry price.
  row: Feature row at the decision time; only fields known then are read.
  min_dist: Minimum entry-to-stop distance in price units.
  buffer: Distance added beyond each reference level, in price units.
  manipulation: PO3 manipulation state from ``manipulation_state``.
  htf: Higher timeframes whose swing references may supply stops.
  min_timeframe: Lowest reference timeframe allowed to supply a stop.
  standard_deviation_timeframes: Active standard-deviation entry
      timeframes, or ``None`` when no such entry is active.
  price_increment: Tick size for stop rounding, or ``None`` for no rounding.
  ```

- **Returns:**

  ```text
  ``(menu, audit)``. ``menu`` holds ``(name, stop_price, distance)``
  for eligible stops, nearest first. ``audit`` lists every considered
  level with its status (``eligible`` or ``rejected``) and reason.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not ``-1`` or ``1``, ``price_increment``
      is not finite and positive, or a timeframe label is unknown.
  ```

**Observed usage:**

1. [test fixture: `test_structural_stop_buffer_rounds_away_from_entry_to_price_grid`](../../../../tests/integration/backtest/test_entry_levels.py#L120)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_structural_stop_buffer_rounds_away_from_entry_to_price_grid(
    direction: int, reference: float, expected_stop: float
) -> None:
    menu, audit = stop_menu(
        _Menu([("custom_stop", reference)]),
        direction=direction,
        entry_price=100.0,
        row=_row(),
        min_dist=1.0,
        buffer=0.1,
        manipulation="none",
        htf=(),
        price_increment=0.25,
    )

    assert len(menu) == 1
    assert menu[0][:2] == ("custom_stop", expected_stop)
    assert menu[0][2] == pytest.approx(abs(100.0 - expected_stop))
    assert audit[0]["stop_price"] == pytest.approx(expected_stop)
```

2. [test fixture: `test_structural_stop_menu_rejects_invalid_price_increment`](../../../../tests/integration/backtest/test_entry_levels.py#L141)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_structural_stop_menu_rejects_invalid_price_increment(price_increment: float) -> None:
    with pytest.raises(ValueError, match="price_increment must be finite and positive"):
        stop_menu(
            _Menu([("custom_stop", 95.0)]),
            direction=1,
            entry_price=100.0,
            row=_row(),
            min_dist=1.0,
            buffer=0.0,
            manipulation="none",
            htf=(),
            price_increment=price_increment,
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
