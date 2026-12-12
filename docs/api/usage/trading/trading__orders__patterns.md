# Trading · `orders.patterns`

This page contains 5 public callable records owned by `trading.orders.patterns`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `pattern_allowed`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.patterns`

**Purpose:** Return whether a trade matches at least one configured pattern.

**Exact API:** {py:obj}`trading.orders.patterns.pattern_allowed` · **Source:** [trading/orders/patterns.py:258](../../../../trading/orders/patterns.py#L258)

**Inputs and outputs:**

- **Args:**

  ```text
  patterns: Configured pattern mappings; an empty sequence allows nothing.
  setup: Setup idea id of the trade.
  timeframe: Setup timeframe of the trade.
  direction: +1 for long, -1 for short.
  time: Timezone-aware decision time.
  h1_trend: Sign of the last completed H1 trend.
  stop_distance: Entry-to-stop distance in price units.
  atr_m15: Last completed M15 ATR in price units.
  ```

- **Returns:**

  ```text
  True when at least one pattern matches every key it lists.
  ```

**Observed usage:**

1. [test fixture: `_allowed`](../../../../tests/unit/trading/test_trade_patterns.py#L24)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _allowed(patterns: list[dict[str, Any]], **overrides: Any) -> bool:
    kwargs: dict[str, Any] = {
        "setup": "po3",
        "timeframe": "M3",
        "direction": 1,
        "time": pd.Timestamp("2026-01-05 11:00", tz="America/Chicago"),
        "h1_trend": 1.0,
        "stop_distance": 0.5,
        "atr_m15": 1.0,
    }
    kwargs.update(overrides)
    return pattern_allowed(patterns, **kwargs)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `pattern_context`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.patterns`

**Purpose:** Return ``(h1_trend, atr_m15)`` aligned to each M1 bar, using only closed higher bars.

**Exact API:** {py:obj}`trading.orders.patterns.pattern_context` · **Source:** [trading/orders/patterns.py:82](../../../../trading/orders/patterns.py#L82)

**Inputs and outputs:**

- **Args:**

  ```text
  bar_index_utc: M1 bar open times.
  high: M1 highs.
  low: M1 lows.
  close: M1 closes.
  ```

- **Returns:**

  ```text
  H1 trend sign and M15 ATR, one value per M1 bar.
  ```

**Observed usage:**

1. [test fixture: `test_pattern_context_is_causal_under_future_truncation`](../../../../tests/unit/trading/test_trade_patterns.py#L96)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_pattern_context_is_causal_under_future_truncation() -> None:
    index, high, low, close = _m1_series()
    cut = 3 * 24 * 60 - 37  # cut mid-hour and mid-M15 bar, on the last day
    full_trend, full_atr = pattern_context(index, high, low, close)
    short_trend, short_atr = pattern_context(index[:cut], high[:cut], low[:cut], close[:cut])

    np.testing.assert_array_equal(full_trend[:cut], short_trend)
    np.testing.assert_array_equal(full_atr[:cut], short_atr)
```

2. [test fixture: `test_pattern_context_ignores_a_higher_bar_until_its_close`](../../../../tests/unit/trading/test_trade_patterns.py#L105)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_pattern_context_ignores_a_higher_bar_until_its_close() -> None:
    index, high, low, close = _m1_series()
    trend, atr = pattern_context(index, high, low, close)
    # Perturb only the last hour of the series: every earlier bar must be unchanged.
    late = len(index) - 60
    bumped = close.copy()
    bumped[late:] += 500.0
    trend2, atr2 = pattern_context(index, high, low, bumped)
    np.testing.assert_array_equal(trend[:late], trend2[:late])
    np.testing.assert_array_equal(atr[:late], atr2[:late])
    assert not np.isnan(atr[-1])
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `pattern_possible_before_stop`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.patterns`

**Purpose:** Return whether a trade could match a pattern once its stop distance is known.

**Exact API:** {py:obj}`trading.orders.patterns.pattern_possible_before_stop` · **Source:** [trading/orders/patterns.py:310](../../../../trading/orders/patterns.py#L310)

**Inputs and outputs:**

- **Args:**

  ```text
  patterns: Configured pattern mappings; an empty sequence allows nothing.
  setup: Setup idea id of the candidate.
  timeframe: Setup timeframe of the candidate.
  direction: +1 for long, -1 for short.
  time: Timezone-aware decision time.
  h1_trend: Sign of the last completed H1 trend.
  ```

- **Returns:**

  ```text
  True when at least one pattern matches every stop-independent key it lists.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = pattern_possible_before_stop(patterns=..., setup=..., timeframe=..., direction=..., time=..., h1_trend=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `session_of`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.patterns`

**Purpose:** Return ``first``, ``middle`` or ``last`` for a tz-aware time on the Chicago clock.

**Exact API:** {py:obj}`trading.orders.patterns.session_of` · **Source:** [trading/orders/patterns.py:115](../../../../trading/orders/patterns.py#L115)

**Inputs and outputs:**

- **Args:**

  ```text
  time: Timezone-aware decision time.
  ```

- **Returns:**

  ```text
  The session label.
  ```

**Observed usage:**

1. [test fixture: `test_session_boundaries_follow_the_chicago_clock`](../../../../tests/unit/trading/test_trade_patterns.py#L42)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_session_boundaries_follow_the_chicago_clock() -> None:
    def at(text: str) -> pd.Timestamp:
        return pd.Timestamp(text, tz="America/Chicago")

    assert session_of(at("2026-01-05 10:29")) == "first"
    assert session_of(at("2026-01-05 10:30")) == "middle"
    assert session_of(at("2026-01-05 12:59")) == "middle"
    assert session_of(at("2026-01-05 13:00")) == "last"
    # The same instant expressed in UTC resolves to the same Chicago session.
    assert session_of(pd.Timestamp("2026-01-05 16:30", tz="UTC")) == "middle"
    with pytest.raises(ValueError, match="timezone-aware"):
        session_of(pd.Timestamp("2026-01-05 11:00"))
```

2. [production caller: `pattern_allowed`](../../../../trading/orders/patterns.py#L290)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    session = session_of(time)
    side = _trade_side(direction, h1_trend)
    ratio = None
    if _finite(stop_distance) and _finite(atr_m15) and float(atr_m15) > 0.0:
        ratio = float(stop_distance) / float(atr_m15)
    return any(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `validate_trade_patterns`

**Kind:** function · **Status:** stable · **Owner:** `trading.orders.patterns`

**Purpose:** Validate configured patterns and normalise their values; unknown keys raise.

**Exact API:** {py:obj}`trading.orders.patterns.validate_trade_patterns` · **Source:** [trading/orders/patterns.py:151](../../../../trading/orders/patterns.py#L151)

**Inputs and outputs:**

- **Args:**

  ```text
  patterns: Configured pattern mappings.
  ```

- **Returns:**

  ```text
  The normalised patterns.
  ```

**Observed usage:**

1. [production caller: `pattern_allowed`](../../../../trading/orders/patterns.py#L306)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            session=session,
            side=side,
            stop_ratio=ratio,
            check_stop=True,
        )
        for pattern in validate_trade_patterns(patterns)
    )
```

2. [production caller: `pattern_possible_before_stop`](../../../../trading/orders/patterns.py#L352)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            session=session,
            side=side,
            stop_ratio=None,
            check_stop=False,
        )
        for pattern in validate_trade_patterns(patterns)
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
