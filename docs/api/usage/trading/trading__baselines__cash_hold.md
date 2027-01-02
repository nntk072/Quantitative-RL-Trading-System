# Trading · `baselines.cash_hold`

This page contains 5 public callable records owned by `trading.baselines.cash_hold`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `fit_hold_lots`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Lot size whose train path reaches, and does not pass, the loss caps.

**Exact API:** {py:obj}`trading.baselines.cash_hold.fit_hold_lots` · **Source:** [trading/baselines/cash_hold.py:73](../../../../trading/baselines/cash_hold.py#L73)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Training bars. The entry is the first bar after ``obs_window``.
  max_loss_usd: Account loss from the initial balance.
  daily_loss_usd: Loss allowed from the session's starting equity.
  swap_per_lot: Overnight charge per lot in account currency.
  spread: Bid/ask width in price units. Close is the bid.
  obs_window: Bars skipped before the first fill.
  ```

- **Returns:**

  ```text
  Lots and the train moves that set them. The used lot is the tighter
  of the max-loss lot and the daily-loss lot.
  ```

- **Raises:**

  ```text
  ValueError: If ``bars`` has no more than ``obs_window`` rows, or the
      training path never trades below the entry price.
  ```

**Observed usage:**

1. [test fixture: `test_fit_uses_the_tighter_of_max_loss_and_daily_loss`](../../../../tests/unit/trading/test_cash_hold.py#L79)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-07 16:30", 90.0, 40.0),
        ]
    )
    fitted = fit_hold_lots(
        bars,
        max_loss_usd=MAX_LOSS_USD,
        daily_loss_usd=DAILY_LOSS_USD,
        swap_per_lot=0.0,
        spread=0.0,
        obs_window=0,
    )
    # Adverse from entry is 60 points. The session drop is 50, so $5,000 binds.
    assert fitted["lots_from_max_loss"] == pytest.approx(10_000 / 60)
    assert fitted["lots_from_daily_loss"] == pytest.approx(5_000 / 50)
    assert fitted["lots"] == pytest.approx(5_000 / 50)
```

2. [test fixture: `test_fit_rejects_empty_post_warmup_data_and_paths_without_adverse_move`](../../../../tests/unit/trading/test_cash_hold.py#L97)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fit_rejects_empty_post_warmup_data_and_paths_without_adverse_move() -> None:
    one_bar = _bars([("2025-01-06 16:30", 100.0, 99.0)])
    with pytest.raises(ValueError, match="after the observation window"):
        fit_hold_lots(
            one_bar,
            max_loss_usd=MAX_LOSS_USD,
            daily_loss_usd=DAILY_LOSS_USD,
            swap_per_lot=0.0,
            spread=0.0,
            obs_window=1,
        )

    rising = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 110.0, 101.0),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `fit_session_hold_lots`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Lot size whose training path, held session by session, reaches the loss caps.

**Exact API:** {py:obj}`trading.baselines.cash_hold.fit_session_hold_lots` · **Source:** [trading/baselines/cash_hold.py:320](../../../../trading/baselines/cash_hold.py#L320)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Training bars. The first session is taken after ``obs_window``.
  initial_balance: Starting balance in account currency.
  max_loss_usd: Maximum fall below the initial balance.
  daily_loss_usd: Maximum fall below a session's starting equity.
  spread: Bid/ask width in price units.
  obs_window: Bars skipped before the first fill.
  ```

- **Returns:**

  ```text
  The lot used (tighter of the two caps) and the lots each cap alone allows.
  ```

- **Raises:**

  ```text
  ValueError: If the training path has no adverse move.
  ```

**Observed usage:**

1. [test fixture: `test_session_fit_uses_the_worst_cumulative_fall_and_the_daily_cap`](../../../../tests/unit/trading/test_cash_hold.py#L192)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ("2025-01-06 16:31", 95.0, 90.0),
            ("2025-01-07 16:30", 95.0, 95.0),
            ("2025-01-07 16:31", 94.0, 80.0),
        ]
    )
    fitted = fit_session_hold_lots(bars, **_session())
    # Session 1 nets -5 per lot and its low is -10. Session 2 opens at -5 and reaches -20 at its
    # low, so the worst fall from the start is 20 per lot. Its worst fall from its own start is 15.
    assert fitted["lots_from_max_loss"] == pytest.approx(10_000 / 20)
    assert fitted["lots_from_daily_loss"] == pytest.approx(5_000 / 15)
    assert fitted["lots"] == pytest.approx(5_000 / 15)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `simulate_hold`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Mark a fixed-lot long from the first traded ask to the last bid.

**Exact API:** {py:obj}`trading.baselines.cash_hold.simulate_hold` · **Source:** [trading/baselines/cash_hold.py:125](../../../../trading/baselines/cash_hold.py#L125)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars in time order with ``close`` and ``low`` columns.
  lots: Fixed position size in lots.
  initial_balance: Starting balance in account currency.
  max_loss_usd: Maximum loss from ``initial_balance``.
  daily_loss_usd: Maximum loss from the session's starting equity.
  swap_per_lot: Overnight charge per lot in account currency.
  spread: Bid/ask width in price units; entry fills at close plus spread.
  obs_window: Bars skipped before the first fill.
  leverage_intraday: Leverage applied to the margin check within a session.
  leverage_swing: Leverage applied once the position is carried overnight.
  contract_size: Contract size per lot, used by the margin check.
  ```

- **Returns:**

  ```text
  Entry and exit prices, exit ``reason`` (``held_to_end``, ``max_loss``
  or ``daily_loss``), price, swap, and total P&L, return percent,
  maximum margin, ``margin_ok`` (strictly below ``initial_balance``),
  ``n_trades``, ``breach_count``, the index return percent, and
  ``max_drawdown_pct`` on bar-low equity marks.
  ```

- **Raises:**

  ```text
  ValueError: If ``bars`` has no more than ``obs_window`` rows.
  ```

**Observed usage:**

1. [test fixture: `test_hold_closes_when_the_max_loss_is_reached`](../../../../tests/unit/trading/test_cash_hold.py#L131)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_hold_closes_when_the_max_loss_is_reached() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 80.0, 70.0),
        ]
    )
    out = simulate_hold(bars, lots=1.0, **_hold(max_loss_usd=10.0, daily_loss_usd=5_000.0))
    assert out["reason"] == "max_loss"
    assert out["total_pnl"] == pytest.approx(-10.0)
    assert out["margin_ok"] is True
```

2. [test fixture: `test_hold_closes_on_daily_loss_and_counts_wednesday_swap_three_times`](../../../../tests/unit/trading/test_cash_hold.py#L145)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 99.0, 98.0),
        ]
    )
    daily_loss = simulate_hold(
        daily_loss_bars,
        lots=1.0,
        **_hold(max_loss_usd=1_000.0, daily_loss_usd=1.0),
    )
    assert daily_loss["reason"] == "daily_loss"
    assert daily_loss["total_pnl"] == pytest.approx(-1.0)

    overnight_bars = _bars(
        [
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `simulate_session_hold`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Hold a fixed-lot long from each session's first ask to its last bid.

**Exact API:** {py:obj}`trading.baselines.cash_hold.simulate_session_hold` · **Source:** [trading/baselines/cash_hold.py:236](../../../../trading/baselines/cash_hold.py#L236)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars in time order with ``close`` and ``low`` columns.
  lots: Fixed position size in lots.
  initial_balance: Starting balance in account currency.
  max_loss_usd: Maximum loss from ``initial_balance``.
  daily_loss_usd: Maximum loss from each session's starting equity.
  spread: Bid/ask width in price units.
  obs_window: Bars skipped before the first fill.
  ```

- **Returns:**

  ```text
  Lots, sessions traded, total P&L, return percent, ``breach_count`` (daily
  and maximum-loss exits), ``max_drawdown_pct`` on bar-low marks, and the
  largest fall below the initial balance and below a session's start equity.
  ```

- **Raises:**

  ```text
  ValueError: If ``bars`` has no more than ``obs_window`` rows.
  ```

**Observed usage:**

1. [test fixture: `test_session_hold_closes_on_daily_loss_then_stops_at_max_loss`](../../../../tests/unit/trading/test_cash_hold.py#L211)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ("2025-01-07 16:30", 95.0, 95.0),
            ("2025-01-07 16:31", 94.0, 80.0),
            ("2025-01-08 16:30", 94.0, 94.0),
        ]
    )
    out = simulate_session_hold(bars, 600.0, **_session())
    # Session 1 hits the $5,000 daily cap and ends at -5,000. Session 2 then reaches the
    # $10,000 maximum loss and the run stops, so session 3 is never traded.
    assert out["sessions"] == 2
    assert out["breach_count"] == 2
    assert out["total_pnl"] == pytest.approx(-10_000.0)
# … caller assertions omitted …
```

2. [test fixture: `test_session_hold_carries_realized_pnl_across_sessions`](../../../../tests/unit/trading/test_cash_hold.py#L230)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ("2025-01-06 16:31", 102.0, 100.0),
            ("2025-01-07 16:30", 102.0, 102.0),
            ("2025-01-07 16:31", 101.0, 101.0),
        ]
    )
    out = simulate_session_hold(bars, 10.0, **_session())
    # Session 1: 100 to 102, +20. Session 2: 102 to 101, -10. Net +10 at 10 lots.
    # The session-2 low marks 100,010, which is 10 below the 100,020 peak.
    assert out["sessions"] == 2
    assert out["breach_count"] == 0
    assert out["total_pnl"] == pytest.approx(10.0)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `swap_usd_per_lot`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Convert an MT5 swap in points to dollars per lot per night.

**Exact API:** {py:obj}`trading.baselines.cash_hold.swap_usd_per_lot` · **Source:** [trading/baselines/cash_hold.py:27](../../../../trading/baselines/cash_hold.py#L27)

**Inputs and outputs:**

- **Args:**

  ```text
  swap_points: Swap in MT5 points for one night.
  point_size: Price increment of one point.
  contract_size: Contract size per lot.
  ```

- **Returns:**

  ```text
  ``swap_points * point_size * contract_size``; negative is a charge.
  ```

**Observed usage:**

1. [test fixture: `test_swap_points_convert_at_one_cent`](../../../../tests/unit/trading/test_cash_hold.py#L68)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_swap_points_convert_at_one_cent() -> None:
    assert swap_usd_per_lot(-675.12, POINT_SIZE, CONTRACT_SIZE) == pytest.approx(-6.7512)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
