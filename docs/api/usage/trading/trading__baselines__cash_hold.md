# Trading · `baselines.cash_hold`

This page contains 3 public callable records owned by `trading.baselines.cash_hold`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `fit_hold_lots`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Lot size whose train path reaches, and does not pass, the loss caps.

**Exact API:** {py:obj}`trading.baselines.cash_hold.fit_hold_lots` · **Source:** [trading/baselines/cash_hold.py:82](../../../../trading/baselines/cash_hold.py#L82)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Training bars. The entry is the first bar after ``obs_window``.
  max_loss_usd: Account loss from the initial balance.
  daily_loss_usd: Loss allowed from the session's starting equity.
  swap_per_lot: Overnight charge per lot. Defaults to the US100 long swap.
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

1. [test fixture: `test_fit_uses_the_tighter_of_max_loss_and_daily_loss`](../../../../tests/unit/trading/test_cash_hold.py#L32)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fit_uses_the_tighter_of_max_loss_and_daily_loss() -> None:
    bars = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-07 16:30", 90.0, 40.0),
        ]
    )
    fitted = fit_hold_lots(bars, swap_per_lot=0.0, spread=0.0, obs_window=0)
    # Adverse from entry is 60 points. The session drop is 50, so $5,000 binds.
    assert fitted["lots_from_max_loss"] == pytest.approx(10_000 / 60)
    assert fitted["lots_from_daily_loss"] == pytest.approx(5_000 / 50)
    assert fitted["lots"] == pytest.approx(5_000 / 50)
```

2. [test fixture: `test_fit_rejects_empty_post_warmup_data_and_paths_without_adverse_move`](../../../../tests/unit/trading/test_cash_hold.py#L43)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_fit_rejects_empty_post_warmup_data_and_paths_without_adverse_move() -> None:
    one_bar = _bars([("2025-01-06 16:30", 100.0, 99.0)])
    with pytest.raises(ValueError, match="after the observation window"):
        fit_hold_lots(one_bar, obs_window=1)

    rising = _bars(
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 110.0, 101.0),
        ]
    )
    with pytest.raises(ValueError, match="no adverse move"):
        fit_hold_lots(rising, swap_per_lot=0.0, spread=0.0, obs_window=0)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `simulate_hold`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Mark a fixed-lot long from the first traded ask to the last bid.

**Exact API:** {py:obj}`trading.baselines.cash_hold.simulate_hold` · **Source:** [trading/baselines/cash_hold.py:134](../../../../trading/baselines/cash_hold.py#L134)

**Inputs and outputs:**

- **Args:**

  ```text
  bars: Market bars in time order with ``close`` and ``low`` columns.
  lots: Fixed position size in lots.
  initial_balance: Starting balance in account currency.
  max_loss_usd: Maximum loss from ``initial_balance``.
  daily_loss_usd: Maximum loss from the session's starting equity.
  swap_per_lot: Overnight charge per lot; defaults to the US100 long swap.
  spread: Bid/ask width in price units; entry fills at close plus spread.
  obs_window: Bars skipped before the first fill.
  leverage_intraday: Leverage applied to the margin check within a session.
  leverage_swing: Leverage applied once the position is carried overnight.
  ```

- **Returns:**

  ```text
  Entry and exit prices, exit ``reason`` (``held_to_end``, ``max_loss``
  or ``daily_loss``), price, swap, and total P&L, return percent,
  maximum margin, ``margin_ok`` (strictly below ``initial_balance``),
  ``n_trades``, ``breach_count``, and the index return percent.
  ```

- **Raises:**

  ```text
  ValueError: If ``bars`` has no more than ``obs_window`` rows.
  ```

**Observed usage:**

1. [test fixture: `test_hold_closes_when_the_max_loss_is_reached`](../../../../tests/unit/trading/test_cash_hold.py#L63)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        [
            ("2025-01-06 16:30", 100.0, 100.0),
            ("2025-01-06 16:31", 80.0, 70.0),
        ]
    )
    out = simulate_hold(
        bars,
        lots=1.0,
        max_loss_usd=10.0,
        daily_loss_usd=5_000.0,
        swap_per_lot=0.0,
        spread=0.0,
        obs_window=0,
    )
    assert out["reason"] == "max_loss"
    assert out["total_pnl"] == pytest.approx(-10.0)
    assert out["margin_ok"] is True
```

2. [test fixture: `test_hold_closes_on_daily_loss_and_counts_wednesday_swap_three_times`](../../../../tests/unit/trading/test_cash_hold.py#L85)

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
        max_loss_usd=1_000.0,
        daily_loss_usd=1.0,
        swap_per_lot=0.0,
        spread=0.0,
        obs_window=0,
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

## `swap_usd_per_lot`

**Kind:** function · **Status:** stable · **Owner:** `trading.baselines.cash_hold`

**Purpose:** Convert an MT5 swap in points to dollars per lot per night.

**Exact API:** {py:obj}`trading.baselines.cash_hold.swap_usd_per_lot` · **Source:** [trading/baselines/cash_hold.py:32](../../../../trading/baselines/cash_hold.py#L32)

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

1. [test fixture: `test_swap_points_convert_at_one_cent`](../../../../tests/unit/trading/test_cash_hold.py#L21)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_swap_points_convert_at_one_cent() -> None:
    assert swap_usd_per_lot() == pytest.approx(-6.7512)
```

2. [production caller: `fit_hold_lots`](../../../../trading/baselines/cash_hold.py#L110)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    path = _slice_from_warmup(bars, obs_window)
    per_lot = swap_usd_per_lot() if swap_per_lot is None else float(swap_per_lot)
    charge = abs(per_lot)
    ts = pd.DatetimeIndex(path.index).tz_convert("Etc/GMT-3")
    entry = float(path["close"].iloc[0]) + spread
    low = path["low"].astype(float).to_numpy()
    worst_i = int(np.argmin(low))
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
