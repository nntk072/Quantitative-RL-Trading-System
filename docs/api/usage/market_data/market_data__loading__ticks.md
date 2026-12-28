# Market data · `loading.ticks`

This page contains 18 public callable records owned by `market_data.loading.ticks`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TickBook`

**Kind:** class · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Sorted bid/ask lookup table backed by NumPy arrays.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook` · **Source:** [market_data/loading/ticks.py:717](../../../../market_data/loading/ticks.py#L717)

**Observed usage:**

1. [test fixture: `test_environment_and_backtest_match_on_one_shared_tick_execution_trace`](../../../../tests/integration/backtest/test_account_transition_parity.py#L459)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            (index[2] + pd.Timedelta(milliseconds=100)).value,
            (index[3] + pd.Timedelta(milliseconds=100)).value,
        ],
        dtype=np.int64,
    )
    tickbook = TickBook(
        tick_times,
        np.asarray([100.0, 99.5]),
        np.asarray([100.2, 99.7]),
    )
    cost_model = CostModel(spread_points=0.0, point_size=0.01, commission_per_lot=2.0)
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
# … caller assertions omitted …
```

2. [test fixture: `test_environment_and_backtest_consume_actions_while_delayed_entry_is_pending`](../../../../tests/integration/backtest/test_account_transition_parity.py#L603)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "last_swing_low": np.full(len(index), 90.0),
            "last_swing_high": np.full(len(index), 110.0),
        },
        index=index,
    )
    tickbook = TickBook(
        np.asarray(
            [index[i].value for i in (5, 8, 9)] + [(index[-1] + pd.Timedelta(minutes=1)).value],
            dtype=np.int64,
        ),
        np.asarray([100.0, 99.5, 99.2, 99.0]),
        np.asarray([100.2, 99.7, 99.4, 99.2]),
    )
    cost_model = CostModel(spread_points=0.0, point_size=0.01, commission_per_lot=0.0)
    # Environment action IDs 1 and 10 encode long and short; the backtest
    # adapter below receives their signed directions directly.
    actions = [1, 0, 0, 0, 10, 10, 19, 0, 0, 0, 0]
    env = TradingEnv(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook`

**Kind:** class · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Sorted bid/ask lookup table backed by NumPy arrays.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook` · **Source:** [market_data/loading/ticks.py:717](../../../../market_data/loading/ticks.py#L717)

**Observed usage:**

1. [test fixture: `test_environment_and_backtest_match_on_one_shared_tick_execution_trace`](../../../../tests/integration/backtest/test_account_transition_parity.py#L459)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            (index[2] + pd.Timedelta(milliseconds=100)).value,
            (index[3] + pd.Timedelta(milliseconds=100)).value,
        ],
        dtype=np.int64,
    )
    tickbook = TickBook(
        tick_times,
        np.asarray([100.0, 99.5]),
        np.asarray([100.2, 99.7]),
    )
    cost_model = CostModel(spread_points=0.0, point_size=0.01, commission_per_lot=2.0)
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
# … caller assertions omitted …
```

2. [test fixture: `test_environment_and_backtest_consume_actions_while_delayed_entry_is_pending`](../../../../tests/integration/backtest/test_account_transition_parity.py#L603)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "last_swing_low": np.full(len(index), 90.0),
            "last_swing_high": np.full(len(index), 110.0),
        },
        index=index,
    )
    tickbook = TickBook(
        np.asarray(
            [index[i].value for i in (5, 8, 9)] + [(index[-1] + pd.Timedelta(minutes=1)).value],
            dtype=np.int64,
        ),
        np.asarray([100.0, 99.5, 99.2, 99.0]),
        np.asarray([100.2, 99.7, 99.4, 99.2]),
    )
    cost_model = CostModel(spread_points=0.0, point_size=0.01, commission_per_lot=0.0)
    # Environment action IDs 1 and 10 encode long and short; the backtest
    # adapter below receives their signed directions directly.
    actions = [1, 0, 0, 0, 10, 10, 19, 0, 0, 0, 0]
    env = TradingEnv(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `build_tick_book`

**Kind:** function · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Load an MT5 tick CSV, optionally session-filter, forward-fill, build a TickBook.

**Exact API:** {py:obj}`market_data.loading.ticks.build_tick_book` · **Source:** [market_data/loading/ticks.py:1289](../../../../market_data/loading/ticks.py#L1289)

**Inputs and outputs:**

- **Args:**

  ```text
  path: Tab-separated MT5 tick export.
  tz: Timezone label applied to the naive source wall-clock timestamps.
  source_clock_model: Optional interpretation of source wall-clock labels; ``None`` is native.
  session_start: Optional ``HH:MM`` start of the session-hours filter; the filter applies only
      when both ``session_start`` and ``session_end`` are set.
  session_end: Optional ``HH:MM`` inclusive end of the session-hours filter.
  cache_path: Parquet cache location, or ``None`` to disable caching.
  force: Ignore an existing cache and rebuild from the CSV.
  chunksize: Rows read per chunk.
  price_grid_increment: Grid spacing in price units applied to bid and ask, or ``None``.
  diagnostics: Optional mutable counter record populated during a raw-source build; it is
      updated in place.
  start_inclusive: Optional first local calendar date to include.
  end_exclusive: Optional exclusive local timestamp bound.
  end_date_inclusive: Optional last local calendar date represented by the cache.
  end_inclusive: Optional last local calendar date to include; bypasses full-source caches.
  ```

- **Returns:**

  ```text
  Book of valid two-sided quotes, ordered by timestamp with source-row order kept for ties.
  Empty when no row survives the filters.
  ```

- **Raises:**

  ```text
  ValueError: If ``diagnostics`` is supplied together with ``cache_path``.
  ```

**Observed usage:**

1. [test fixture: `test_equal_timestamp_quote_uses_first_source_row_across_chunks`](../../../../tests/unit/market_data/test_ticks.py#L152)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ("2025.01.06", "16:30:00.000", 100.0, 100.6),
            ("2025.01.06", "16:30:00.000", 100.2, 100.8),
            ("2025.01.06", "16:30:01.000", 101.0, 101.6),
        ],
    )
    book = build_tick_book(csv_path, session_start=None, session_end=None, chunksize=1)
    tick_time = pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3")

    event = book.quote_event_at(tick_time)
    fill = resolve_tick_execution(
        book,
# … caller assertions omitted …
```

2. [test fixture: `test_build_tick_book_quantizes_executable_bid_ask`](../../../../tests/unit/market_data/test_ticks.py#L807)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    _write_tick_csv(
        csv_path,
        [("2025.01.06", "16:30:00.000", 25633.68, 25633.99)],
    )

    book = build_tick_book(
        csv_path,
        session_start=None,
        session_end=None,
        chunksize=1,
        price_grid_increment=0.25,
    )

    quote = book.quote_at(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3"))
    assert quote == pytest.approx((25633.75, 25634.0))
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.arrays`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return the timestamps (ns), bids and asks in source order, for the native kernel.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.arrays` · **Source:** [market_data/loading/ticks.py:890](../../../../market_data/loading/ticks.py#L890)

**Inputs and outputs:**

- **Returns:**

  ```text
  Tuple of the timestamp, bid and ask arrays. They are the book's own arrays, not copies.
  ```

**Observed usage:**

1. [test fixture: `test_tickbook_arrays_exposes_owned_source_order_buffers`](../../../../tests/unit/market_data/test_ticks.py#L1958)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_tickbook_arrays_exposes_owned_source_order_buffers() -> None:
    timestamps = np.array([10, 20], dtype=np.int64)
    bid = np.array([100.0, 101.0])
    ask = np.array([100.5, 101.5])
    book = TickBook(timestamps, bid, ask)

    actual_timestamps, actual_bid, actual_ask = book.arrays()

    np.testing.assert_array_equal(actual_timestamps, timestamps)
    np.testing.assert_array_equal(actual_bid, bid)
    np.testing.assert_array_equal(actual_ask, ask)
    assert np.shares_memory(actual_timestamps, timestamps)
    assert np.shares_memory(actual_bid, bid)
    assert np.shares_memory(actual_ask, ask)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.bar_arrays`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return the quote arrays for the same half-open bar interval as ``bar_quote_ns``.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.bar_arrays` · **Source:** [market_data/loading/ticks.py:985](../../../../market_data/loading/ticks.py#L985)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_start: Start of the bar interval.
  bar_minutes: Length of the interval in minutes.
  ```

- **Returns:**

  ```text
  Quote nanoseconds (UTC), bid and ask arrays, in timestamp order. They are views of the
  book's
  arrays, not copies.
  ```

**Observed usage:**

1. [test fixture: `test_tickbook_interval_helpers_use_half_open_bar_windows`](../../../../tests/unit/market_data/test_ticks.py#L1943)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        np.asarray([end.value], dtype=np.int64), np.asarray([101.0]), np.asarray([101.5])
    )
    assert not boundary_only.has_ticks_between(start, end)
    assert boundary_only.has_ticks_between(end, end + pd.Timedelta(minutes=1))
    assert list(book.bar_quote_ns(start)) == [(inside.value, 100.0, 100.5)]
    timestamps, bid, ask = book.bar_arrays(start)
    np.testing.assert_array_equal(timestamps, [inside.value])
    np.testing.assert_array_equal(bid, [100.0])
    np.testing.assert_array_equal(ask, [100.5])
    empty = TickBook(np.array([], dtype=np.int64), np.array([]), np.array([]))
    assert not empty.has_ticks_between(start, end)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.bar_quote_ns`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Yield (UTC ns, bid, ask) for the same quotes as ``bar_quotes``, without Timestamps.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.bar_quote_ns` · **Source:** [market_data/loading/ticks.py:966](../../../../market_data/loading/ticks.py#L966)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_start: Start of the bar interval.
  bar_minutes: Length of the interval in minutes.
  ```

- **Yields:**

  ```text
  Quote nanoseconds (UTC), bid and ask, in the same order as ``bar_quotes``.
  ```

**Observed usage:**

1. [test fixture: `test_tickbook_interval_helpers_use_half_open_bar_windows`](../../../../tests/unit/market_data/test_ticks.py#L1942)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    boundary_only = TickBook(
        np.asarray([end.value], dtype=np.int64), np.asarray([101.0]), np.asarray([101.5])
    )
    assert not boundary_only.has_ticks_between(start, end)
    assert boundary_only.has_ticks_between(end, end + pd.Timedelta(minutes=1))
    assert list(book.bar_quote_ns(start)) == [(inside.value, 100.0, 100.5)]
    timestamps, bid, ask = book.bar_arrays(start)
    np.testing.assert_array_equal(timestamps, [inside.value])
    np.testing.assert_array_equal(bid, [100.0])
    np.testing.assert_array_equal(ask, [100.5])
    empty = TickBook(np.array([], dtype=np.int64), np.array([]), np.array([]))
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.bar_quotes`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Yield recorded quotes in timestamp order within a half-open bar interval.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.bar_quotes` · **Source:** [market_data/loading/ticks.py:1005](../../../../market_data/loading/ticks.py#L1005)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_start: Start of the bar interval.
  bar_minutes: Length of the interval in minutes.
  ```

- **Yields:**

  ```text
  ``(tick_time, bid, ask)`` for each tick in ``[bar_start, bar_start + bar_minutes)``.
  ```

**Observed usage:**

1. [test fixture: `test_build_tick_book_filters_nonfinite_nonpositive_and_crossed_quotes`](../../../../tests/unit/market_data/test_ticks.py#L1655)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ("2025.01.06", "16:30:06.000", np.nan, 104.5),
        ],
    )

    book = build_tick_book(csv_path, tz="Etc/GMT-3", chunksize=3)
    quotes = list(book.bar_quotes(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3")))

    assert len(quotes) == 5
    assert all(np.isfinite(bid) and np.isfinite(ask) and 0 < bid <= ask for _, bid, ask in quotes)
    assert quotes[1][1:] == pytest.approx((100.0, 101.2))
    assert quotes[-1][1:] == pytest.approx((104.0, 104.5))
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.content_sha256`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Fingerprint the ordered timestamp and quote arrays used for execution.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.content_sha256` · **Source:** [market_data/loading/ticks.py:906](../../../../market_data/loading/ticks.py#L906)

**Inputs and outputs:**

- **Returns:**

  ```text
  SHA-256 fingerprint of ordered timestamps, bids, and asks.
  ```

**Observed usage:**

1. [test fixture: `test_ticks_covering_interprets_helsinki_source_clock_for_dst`](../../../../tests/unit/market_data/test_ticks.py#L89)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    bars = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex([bar_time]))

    sliced = ticks_covering(book, bars, source_clock_model="europe_helsinki")

    assert sliced is not None
    assert sliced.content_sha256() == book.content_sha256()
```

2. [test fixture: `test_tickbook_content_hash_includes_stable_quote_order`](../../../../tests/unit/market_data/test_ticks.py#L110)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_tickbook_content_hash_includes_stable_quote_order() -> None:
    book = _make_book()
    identical = TickBook(book._ts.copy(), book._bid.copy(), book._ask.copy())
    reordered = TickBook(book._ts[::-1].copy(), book._bid[::-1].copy(), book._ask[::-1].copy())
    repriced = TickBook(book._ts.copy(), book._bid + 0.01, book._ask.copy())

    assert book.content_sha256() == identical.content_sha256()
    assert book.content_sha256() != reordered.content_sha256()
    assert book.content_sha256() != repriced.content_sha256()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.delayed_exit_event`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return trigger kind, actual fill time, and delayed executable quote.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.delayed_exit_event` · **Source:** [market_data/loading/ticks.py:1066](../../../../market_data/loading/ticks.py#L1066)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_start: Start of the bar interval.
  direction: Signed trade direction: 1 for long and -1 for short.
  sl: Stop-loss price, or ``None`` for no stop.
  tp: Take-profit price, or ``None`` for no target.
  delay: Time between the trigger tick and the fill quote.
  bar_minutes: Length of the interval in minutes.
  earliest_time: Optional lower bound on the scan start, such as the entry time.
  ```

- **Returns:**

  ```text
  ``(kind, fill_time, bid, ask)`` where ``fill_time`` is the later of the delayed time and
  the
  quote time, or ``None`` when the direction is invalid, no tick triggers, or no quote
  exists at the
  delayed time.
  ```

**Observed usage:**

1. [test fixture: `test_delayed_exit_uses_trigger_then_delayed_observed_quote`](../../../../tests/unit/market_data/test_ticks.py#L1978)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        np.array([trigger.value, fill_quote.value], dtype=np.int64),
        np.array([94.0, 93.5]),
        np.array([94.5, 94.0]),
    )

    event = book.delayed_exit_event(
        start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(seconds=2)
    )

    assert event == ("sl", fill_quote, 93.5, 94.0)
    assert book.delayed_exit_quote(
        start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(seconds=2)
    ) == ("sl", 93.5, 94.0)
# … caller assertions omitted …
```

2. [test fixture: `test_delayed_exit_selects_take_profit_trigger_when_no_stop_precedes_it`](../../../../tests/unit/market_data/test_ticks.py#L2014)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        np.array([(start + pd.Timedelta(seconds=1)).value, trigger.value], dtype=np.int64),
        np.array([100.0, 106.0]),
        np.array([100.5, 106.5]),
    )

    event = book.delayed_exit_event(
        start,
        direction=1,
        sl=95.0,
        tp=105.0,
        delay=pd.Timedelta(0),
    )

    assert event == ("tp", trigger, 106.0, 106.5)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.delayed_exit_quote`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Quote ``delay`` after the first tick that trades through SL or TP.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.delayed_exit_quote` · **Source:** [market_data/loading/ticks.py:1028](../../../../market_data/loading/ticks.py#L1028)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_start: Start of the bar interval.
  direction: Signed trade direction: 1 for long and -1 for short.
  sl: Stop-loss price, or ``None`` for no stop.
  tp: Take-profit price, or ``None`` for no target.
  delay: Time between the trigger tick and the fill quote.
  bar_minutes: Length of the interval in minutes.
  ```

- **Returns:**

  ```text
  ``(kind, bid, ask)`` with ``kind`` equal to ``"sl"`` or ``"tp"``, or ``None`` when no
  tick
  triggers or no quote exists at the delayed time.
  ```

**Observed usage:**

1. [test fixture: `test_delayed_exit_uses_trigger_then_delayed_observed_quote`](../../../../tests/unit/market_data/test_ticks.py#L1983)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    event = book.delayed_exit_event(
        start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(seconds=2)
    )

    assert event == ("sl", fill_quote, 93.5, 94.0)
    assert book.delayed_exit_quote(
        start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(seconds=2)
    ) == ("sl", 93.5, 94.0)
    assert (
        book.delayed_exit_event(start, direction=1, sl=None, tp=None, delay=pd.Timedelta(seconds=2))
        is None
    )
    assert book.execution_quote_event_at(fill_quote + pd.Timedelta(seconds=1)) is None
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.execution_quote_event_at`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return the first quote at or after an execution arrival time.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.execution_quote_event_at` · **Source:** [market_data/loading/ticks.py:798](../../../../market_data/loading/ticks.py#L798)

**Inputs and outputs:**

- **Args:**

  ```text
  ts: Order arrival time, compared by its UTC nanosecond value.
  ```

- **Returns:**

  ```text
  ``(tick_time, bid, ask)``, or ``None`` when the book is empty or no tick is at or after
  ``ts``.
  ```

**Observed usage:**

1. [test fixture: `test_environment_and_backtest_match_on_one_shared_tick_execution_trace`](../../../../tests/integration/backtest/test_account_transition_parity.py#L567)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        assert env_event["price"] == pytest.approx(backtest_event["price"])
        assert pd.Timestamp(env_event["actual_tick_time"]) == pd.Timestamp(
            backtest_event["actual_tick_time"]
        )

    exit_quote = tickbook.execution_quote_event_at(index[3])
    assert exit_quote is not None
    assert env_close["fill_time"] == exit_quote[0]
    assert env_close["pnl"] == pytest.approx(backtest_close["pnl"])
    assert env.account.balance == pytest.approx(result["account"].balance)
    lots = float(env_open["lots"])
# … caller assertions omitted …
```

2. [test fixture: `test_delayed_exit_uses_trigger_then_delayed_observed_quote`](../../../../tests/unit/market_data/test_ticks.py#L1990)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    ) == ("sl", 93.5, 94.0)
    assert (
        book.delayed_exit_event(start, direction=1, sl=None, tp=None, delay=pd.Timedelta(seconds=2))
        is None
    )
    assert book.execution_quote_event_at(fill_quote + pd.Timedelta(seconds=1)) is None
    assert (
        book.delayed_exit_event(start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(hours=1))
        is None
    )
    assert (
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.first_limit_execution_event`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return the earliest source-ordered quote that crosses a limit.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.first_limit_execution_event` · **Source:** [market_data/loading/ticks.py:829](../../../../market_data/loading/ticks.py#L829)

**Inputs and outputs:**

- **Args:**

  ```text
  direction: Limit-order side, ``1`` for buy or ``-1`` for sell.
  limit_price: Submitted limit price.
  start_time: Earliest timestamp eligible for a fill.
  expiry_time: Last timestamp eligible for a fill, inclusive.
  require_trade_through: Whether a quote must cross beyond the limit.
  ```

- **Returns:**

  ```text
  Earliest matching timestamp and its bid/ask, or ``None`` if unfilled.
  ```

- **Raises:**

  ```text
  ValueError: If ``direction`` is not -1 or +1, ``limit_price`` is not finite and
      positive,
      either timestamp is timezone-naive, or ``expiry_time`` precedes ``start_time``.
  ```

**Observed usage:**

1. [test fixture: `test_first_limit_execution_event_rejects_invalid_side_price_and_time_order`](../../../../tests/unit/market_data/test_ticks.py#L2099)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_first_limit_execution_event_rejects_invalid_side_price_and_time_order() -> None:
    book = _make_book()
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")

    with pytest.raises(ValueError, match=r"direction must be -1 or \+1"):
        book.first_limit_execution_event(0, 100.0, start, start)
    with pytest.raises(ValueError, match="finite and positive"):
        book.first_limit_execution_event(1, float("inf"), start, start)
    with pytest.raises(ValueError, match="timezone-aware"):
        book.first_limit_execution_event(1, 100.0, pd.Timestamp("2025-01-06 16:30:00"), start)
    with pytest.raises(ValueError, match="cannot precede"):
        book.first_limit_execution_event(1, 100.0, start, start - pd.Timedelta(seconds=1))
```

2. [test fixture: `test_first_limit_execution_event_uses_inclusive_expiry_and_trade_through`](../../../../tests/unit/market_data/test_ticks.py#L2113)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_first_limit_execution_event_uses_inclusive_expiry_and_trade_through() -> None:
    book = _make_book()
    start = pd.Timestamp("2025-01-06 16:30:10", tz="UTC")
    expiry = start

    assert book.first_limit_execution_event(1, 101.6, start, expiry) == (
        expiry,
        101.0,
        101.6,
    )
    assert (
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.has_ticks_between`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return whether any quote falls in the half-open interval [start, end).

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.has_ticks_between` · **Source:** [market_data/loading/ticks.py:926](../../../../market_data/loading/ticks.py#L926)

**Inputs and outputs:**

- **Args:**

  ```text
  start: Inclusive interval start.
  end: Exclusive interval end.
  ```

- **Returns:**

  ```text
  ``True`` when at least one tick lies in the interval; ``False`` for an empty book or an
  empty
  interval.
  ```

**Observed usage:**

1. [test fixture: `test_tickbook_interval_helpers_use_half_open_bar_windows`](../../../../tests/unit/market_data/test_ticks.py#L1936)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        np.array([inside.value, end.value], dtype=np.int64),
        np.array([100.0, 101.0]),
        np.array([100.5, 101.5]),
    )

    assert book.has_ticks_between(start, end)
    boundary_only = TickBook(
        np.asarray([end.value], dtype=np.int64), np.asarray([101.0]), np.asarray([101.5])
    )
    assert not boundary_only.has_ticks_between(start, end)
    assert boundary_only.has_ticks_between(end, end + pd.Timedelta(minutes=1))
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.last_bar_quote_ns`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return the final source-ordered quote in a half-open bar interval.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.last_bar_quote_ns` · **Source:** [market_data/loading/ticks.py:945](../../../../market_data/loading/ticks.py#L945)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_start: Start of the bar interval.
  bar_minutes: Length of the interval in minutes.
  ```

- **Returns:**

  ```text
  The final quote as ``(UTC nanoseconds, bid, ask)``, or ``None`` when
  the interval contains no ticks.
  ```

**Observed usage:**

1. [test fixture: `test_last_bar_quote_lookup_preserves_half_open_bar_and_source_order`](../../../../tests/unit/simulation/test_environment/test_candidate_geometry_observation.py#L174)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        np.asarray([start_ns - 1, start_ns, start_ns + 30, start_ns + 30, end_ns]),
        np.asarray([98.0, 99.0, 99.8, 99.9, 101.0]),
        np.asarray([98.1, 99.1, 99.9, 100.0, 101.1]),
    )

    assert tickbook.last_bar_quote_ns(bar_start, bar_minutes=1) == (
        start_ns + 30,
        99.9,
        100.0,
    )
    empty_tickbook = TickBook(np.asarray([], dtype=np.int64), np.asarray([]), np.asarray([]))
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.quote_at`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return ``(bid, ask)`` for the first tick at or after *ts*.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.quote_at` · **Source:** [market_data/loading/ticks.py:745](../../../../market_data/loading/ticks.py#L745)

**Inputs and outputs:**

- **Args:**

  ```text
  ts: Query time, compared by its UTC nanosecond value.
  ```

- **Returns:**

  ```text
  ``(bid, ask)`` of the first tick at or after ``ts``, or ``None`` when ``ts`` is before
  the
  first tick or after the last one.
  ```

**Observed usage:**

1. [test fixture: `test_quote_at_exact_tick`](../../../../tests/unit/market_data/test_ticks.py#L60)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_quote_at_exact_tick():
    book = _make_book()
    ts = pd.Timestamp("2025-01-06 16:30:05", tz="UTC")
    quote = book.quote_at(ts)
    assert quote is not None
    bid, ask = quote
    assert bid == pytest.approx(100.5)
    assert ask == pytest.approx(101.1)
```

2. [test fixture: `test_quote_at_before_first_tick_returns_none`](../../../../tests/unit/market_data/test_ticks.py#L173)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_quote_at_before_first_tick_returns_none():
    book = _make_book()
    ts = pd.Timestamp("2025-01-06 16:29:00", tz="UTC")
    assert book.quote_at(ts) is None
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.quote_event_at`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return the first source-ordered quote at/after *ts* and its timestamp.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.quote_event_at` · **Source:** [market_data/loading/ticks.py:766](../../../../market_data/loading/ticks.py#L766)

**Inputs and outputs:**

- **Args:**

  ```text
  ts: Query time, compared by its UTC nanosecond value.
  ```

- **Returns:**

  ```text
  ``(tick_time, bid, ask)``, or ``None`` when the book is empty, ``ts`` is before the
  first
  tick, or no tick is at or after ``ts``.
  ```

**Observed usage:**

1. [test fixture: `test_action_selected_partial_tp_uses_first_source_tick_and_reconciles_ledger`](../../../../tests/integration/backtest/test_action_driven_partial_tp_tick_ledger.py#L184)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert env_partial["size"] == pytest.approx(0.33)
    assert bt_partial["size"] == pytest.approx(0.33)
    remaining_after_first_target = env_open["lots"] - env_partial["size"]
    assert remaining_after_first_target == pytest.approx(0.67)
    assert bt_open["lots"] - bt_partial["size"] == pytest.approx(remaining_after_first_target)
    source_tick = tickbook.quote_event_at(first_tp_crossing)
    assert source_tick is not None
    assert source_tick[1] == env_partial["price"] == bt_partial["price"]

    for engine_name, events, final_balance, _open_event in (
        ("environment", environment_events, env.account.balance, env_open),
# … caller assertions omitted …
```

2. [test fixture: `test_equal_timestamp_quote_uses_first_source_row_across_chunks`](../../../../tests/unit/market_data/test_ticks.py#L155)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ],
    )
    book = build_tick_book(csv_path, session_start=None, session_end=None, chunksize=1)
    tick_time = pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3")

    event = book.quote_event_at(tick_time)
    fill = resolve_tick_execution(
        book,
        tick_time,
        np.random.default_rng(1729),
        max_latency_ns_exclusive=0,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.slice`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return a copy of the sub-book covering the half-open interval [start, end).

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.slice` · **Source:** [market_data/loading/ticks.py:1138](../../../../market_data/loading/ticks.py#L1138)

**Inputs and outputs:**

- **Args:**

  ```text
  start: Inclusive interval start.
  end: Exclusive interval end.
  ```

- **Returns:**

  ```text
  New ``TickBook`` holding copies of the selected arrays.
  ```

**Observed usage:**

1. [production caller: `build_tick_books`](../../../../market_data/loading/tick_book_pipeline.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                end = inclusive_date_exclusive_end(
                    end_inclusive, source_timezone, source_clock_model
                )
                if len(combined_book):
                    start = pd.Timestamp(int(combined_book._ts[0]), unit="ns", tz="UTC")
                    combined_book = combined_book.slice(start, end)
            result[sym] = combined_book
            log.info(
                "TickBook ready: %s (%d ticks, %d partitions)", sym, len(combined_book), len(books)
            )
        elif sym not in result:
# … caller assertions omitted …
```

2. [production caller: `ticks_covering`](../../../../market_data/loading/ticks.py#L1201)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def ticks_covering(
    book: TickBook | None,
    bars: pd.DataFrame,
    *,
    source_clock_model: str = "native",
) -> TickBook | None:
    if book is None or len(book) == 0 or bars.empty:
        return None
    start = pd.Timestamp(bars.index[0])
    end = pd.Timestamp(bars.index[-1]) + pd.Timedelta(minutes=2)
    if source_clock_model != "native":
        converted = session_reference_index(pd.DatetimeIndex([start, end]), source_clock_model)
        start, end = converted[0], converted[1]
    sliced = book.slice(start, end)
    if len(sliced) == 0:
        return None
    return sliced
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `TickBook.with_spread_multiplier`

**Kind:** method · **Status:** stable · **Owner:** `market_data.loading.ticks`

**Purpose:** Return a book with the same times and bids and the quoted spread scaled.

**Exact API:** {py:obj}`market_data.loading.ticks.TickBook.with_spread_multiplier` · **Source:** [market_data/loading/ticks.py:1156](../../../../market_data/loading/ticks.py#L1156)

**Inputs and outputs:**

- **Args:**

  ```text
  multiplier: Factor on ``ask - bid``; 1 keeps the recorded asks.
  ```

- **Returns:**

  ```text
  New ``TickBook`` that shares the timestamp and bid arrays.
  ```

- **Raises:**

  ```text
  ValueError: If ``multiplier`` is negative or not finite.
  ```

**Observed usage:**

1. [test fixture: `test_spread_multiplier_moves_only_the_ask`](../../../../tests/unit/market_data/test_ticks.py#L94)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_spread_multiplier_moves_only_the_ask() -> None:
    book = _make_book()
    scaled = book.with_spread_multiplier(2.0)

    assert scaled._bid is book._bid
    assert scaled._ask - scaled._bid == pytest.approx(2.0 * (book._ask - book._bid))
    assert book.with_spread_multiplier(0.0)._ask == pytest.approx(book._bid)
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="spread multiplier"):
            book.with_spread_multiplier(bad)
```

2. [test fixture: `test_bundle_key_separates_changed_tick_quotes`](../../../../tests/unit/simulation/test_environment/test_env_bundle_builder.py#L77)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            raw_columns=BaselineStrategy().raw_columns,
            feature_config_hash="tick-key-v1",
            tickbook=quotes,
            pre_ny_by_date=None,
        )
        for quotes in (book, book.with_spread_multiplier(2.0))
    ]

    assert paths[0] != paths[1]
    assert load_bundle(paths[1]).arrays["tick_ask"][0] == 102.0
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
