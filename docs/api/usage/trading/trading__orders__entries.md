# Trading · `orders.entries`

This page contains 5 public callable records owned by `trading.orders.entries`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `OrderGeometry`

**Kind:** class · **Status:** stable · **Owner:** `trading.orders.entries`

**Purpose:** One working stop and one exit, or a refusal.

**Exact API:** {py:obj}`trading.orders.entries.OrderGeometry` · **Source:** [trading/orders/entries.py:58](../../../../trading/orders/entries.py#L58)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `place_strategy_order`](../../../../trading/orders/entries.py#L381)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        htf=htf,
        min_timeframe=entry_timeframe_floor,
        standard_deviation_timeframes=standard_deviation_timeframes,
        price_increment=price_increment,
    )
    empty = OrderGeometry(
        None,
        None,
        "",
        "",
        buf,
        None,
        mode,
        state,
        len(stops),
        0,
        True,
        "sl",
    )
    if not stops:
        return _with_menus(empty, stops, [], stop_audit=stop_audit)
    anchor = None
    anchor_dist = None
    for name, price, dist in stops:
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `TargetReference`

**Kind:** class · **Status:** stable · **Owner:** `trading.orders.entries`

**Purpose:** Provenance for one executable target candidate; None means unverified metadata.

**Exact API:** {py:obj}`trading.orders.entries.TargetReference` · **Source:** [trading/orders/entries.py:33](../../../../trading/orders/entries.py#L33)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `_with_menus`](../../../../trading/orders/entries.py#L171)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        names = tuple(name.split("|"))
        first = names[0]
        stamp = row.get(f"{first}_confirmed_at") if row is not None else None
        confirmed = None if stamp is None or pd.isna(stamp) else pd.Timestamp(stamp).isoformat()
        references.append(
            TargetReference(
                name=name,
                timeframe=reference_timeframe(name),
                original_price=original_prices.get(first),
                adjusted_price=float(px),
                confirmed_at=confirmed,
                reason="selected" if idx in selected else "eligible",
                sources=names,
                fallback_reason=fallback_reason,
            )
        )
    return replace(
        geometry,
        sl_menu=_menu_pairs(stops),
        tp_menu=_menu_pairs(targets),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `dynamic_tp`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.entries`

**Purpose:** Legacy reachable-reward target used by the chart helper.

**Exact API:** {py:obj}`trading.orders.entries.dynamic_tp` · **Source:** [trading/orders/entries.py:213](../../../../trading/orders/entries.py#L213)

**Inputs and outputs:**

- **Args:**

  ```text
  direction: Signed trade direction: 1 for long and -1 for short.
  entry_price: Proposed entry price.
  sl_price: Stop price.
  reward_fraction: Share of the extra room to use, clipped to ``[0, 1]``.
  max_tp_distance: Maximum reachable distance, or ``None`` for no cap.
  ```

- **Returns:**

  ```text
  ``(tp_price, rr_rejected)``. ``(None, False)`` for an invalid direction
  or a stop distance of ``1e-12`` or less; ``(None, True)`` when the stop
  distance exceeds the room; otherwise the price and ``False``.
  ```

**Observed usage:**

1. [test fixture: `_expected_tp`](../../../../tests/integration/parity/test_native_entry_levels_fixture.py#L107)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _expected_tp(case: dict[str, Any]) -> dict[str, Any]:
    target, rejected = dynamic_tp(
        direction=case["direction"],
        entry_price=case["entry_price"],
        sl_price=case["sl_price"],
        reward_fraction=case["reward_fraction"],
        max_tp_distance=case["max_tp_distance"],
    )
    return {"target": target, "rejected": rejected}
```

2. [test fixture: `test_python_reference_answers_where_the_native_step_refuses`](../../../../tests/integration/parity/test_native_entry_levels_fixture.py#L166)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_python_reference_answers_where_the_native_step_refuses() -> None:
    # Recorded divergence: the native steps refuse these inputs (fail closed). The reference does
    # not refuse dynamic_tp, it returns a NaN target; select_index raises on NaN.
    target, rejected = dynamic_tp(
        direction=1,
        entry_price=float("nan"),
        sl_price=99.0,
        reward_fraction=0.5,
        max_tp_distance=None,
    )
    assert target is not None and math.isnan(target)
    assert rejected is False
    with pytest.raises(ValueError):
        select_index(float("nan"), 3)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `place_strategy_order`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.entries`

**Purpose:** Pick the stop, then a structural target or an EMA-21 exit.

**Exact API:** {py:obj}`trading.orders.entries.place_strategy_order` · **Source:** [trading/orders/entries.py:257](../../../../trading/orders/entries.py#L257)

**Inputs and outputs:**

- **Args:**

  ```text
  strategy: Supplies stop candidates and optional ``min_reward_risk``,
      ``min_stop_setup_atr_mult``, ``max_stop_setup_atr_mult`` and
      ``manipulation_filter``.
  direction: Signed trade direction: 1 for long and -1 for short.
  entry_price: Proposed entry price.
  feat_row: Feature row at the decision time.
  min_dist: Minimum entry-to-stop distance in price units; raised to the
      setup ATR floor when one applies.
  sl_fraction: Position along the stop menu, as a multiple of the anchor
      stop distance; the stop nearest that distance is chosen.
  tp_fraction: Fraction in ``[0, 1]`` mapped onto the target menu; also the
      raw selection for every slot when multi-TP is on without ``tp_selections``.
  exit_mode: ``ema_21`` or ``structural``.
  buffer_pts: Stop buffer in price points; clamped at zero.
  max_tp_distance: Maximum target distance from entry.
  rr_bounds: Optional inclusive ``(low, high)`` reward-to-risk window.
  htf: Higher timeframes consulted for structure levels.
  entry_timeframe_floor: Lowest reference timeframe allowed; replaced by
      the setup timeframe when ``trade_setup`` is given.
  standard_deviation_timeframes: Active standard-deviation entry
      timeframes; replaced when ``trade_setup`` is given.
  tp_selections: Raw selections for the three take-profit slots.
  tp_z: Two simplex logits that split lots across active slots.
  allow_multi_tp: Whether to decode several take-profit slots.
  allow_simplex: Whether ``tp_z`` may set unequal lot fractions.
  target_front_run_pts: Distance by which targets stop short of a level.
  price_increment: Tick size for rounding, or ``None``.
  ema_runner_fraction: Share of the position left to the EMA-21 runner, in ``[0, 1)``.
  trade_setup: Setup descriptor with ``idea`` and ``setup_timeframe``.
  stop_allowed: Optional test of a stop price. Only passing stops can be chosen;
      if the menu has stops and none passes, ``reject_kind`` is ``pattern``.
  ```

- **Returns:**

  ```text
  An ``OrderGeometry``; ``rejected`` is true with a ``reject_kind`` when
  no stop or target survives.
  ```

- **Raises:**

  ```text
  ValueError: If ``ema_runner_fraction`` is outside ``[0, 1)``, the
      setup ATR stop bounds are on but the ``atr_points`` column is
      missing, or the stop or target menus reject their inputs.
  ```

**Observed usage:**

1. [test fixture: `_place`](../../../../tests/integration/backtest/test_entry_levels.py#L68)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    max_tp: float = float("nan"),
    stops: list[tuple[str, float]] | None = None,
    price_increment: float | None = None,
    ema_runner_fraction: float = 0.0,
) -> OrderGeometry:
    return place_strategy_order(
        _Menu(stops),
        direction=direction,
        entry_price=entry,
        feat_row=row,
        min_dist=min_dist,
        sl_fraction=sl_fraction,
        tp_fraction=tp_fraction,
        exit_mode=exit_mode,
        buffer_pts=buffer_pts,
        max_tp_distance=max_tp,
        price_increment=price_increment,
        ema_runner_fraction=ema_runner_fraction,
    )
```

2. [test fixture: `test_strategy_order_uses_setup_floor_for_stops_and_all_timeframes_for_targets`](../../../../tests/integration/backtest/test_entry_levels.py#L334)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        M3_last_swing_high=108.0,
        M5_last_swing_high=109.0,
        H1_last_swing_high=110.0,
    )
    trade_setup = trade_setup_candidate(trade_setup_candidate_id("fvg_retest", "M5", 1))
    geometry = place_strategy_order(
        _Menu(),
        direction=1,
        entry_price=100.0,
        feat_row=row,
        min_dist=1.0,
        sl_fraction=1.0,
        tp_fraction=0.0,
        exit_mode="structural",
        buffer_pts=0.0,
        max_tp_distance=float("nan"),
        htf=("M3", "M5", "H1"),
        trade_setup=trade_setup,
    )
    assert not geometry.rejected
    sl_names = {part for name, _price in geometry.sl_menu for part in name.split("|")}
    tp_names = {part for name, _price in geometry.tp_menu for part in name.split("|")}
    assert "last_swing_low" not in sl_names
    assert "M3_last_swing_low" not in sl_names
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `resolve_strategy_entry`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.entries`

**Purpose:** Return ``(sl, tp, rr_rejected)`` for a structural target.

**Exact API:** {py:obj}`trading.orders.entries.resolve_strategy_entry` · **Source:** [trading/orders/entries.py:816](../../../../trading/orders/entries.py#L816)

**Inputs and outputs:**

- **Args:**

  ```text
  strategy: Supplies stop candidates.
  direction: Signed trade direction: 1 for long and -1 for short.
  entry_price: Proposed entry price.
  reward_fraction: Fraction in ``[0, 1]`` selecting the target.
  feat_row: Feature row at the decision time.
  min_dist: Minimum entry-to-stop distance in price units.
  sl_anchor: Stop selection fraction passed as ``sl_fraction``.
  buffer_pts: Stop buffer in price points.
  max_tp_distance: Maximum target distance from entry.
  htf: Higher timeframes consulted for structure levels.
  ```

- **Returns:**

  ```text
  ``(sl, tp, rr_rejected)``: both prices are ``None`` when placement is
  rejected, and ``rr_rejected`` is true only when the rejection was for
  lack of a target.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = resolve_strategy_entry(strategy=..., direction=..., entry_price=..., reward_fraction=..., feat_row=..., min_dist=..., sl_anchor=..., buffer_pts=..., max_tp_distance=..., htf=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
