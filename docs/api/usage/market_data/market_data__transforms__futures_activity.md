# Market data · `transforms.futures_activity`

This page contains 4 public callable records owned by `market_data.transforms.futures_activity`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `build_adaptive_futures_dollar_bars`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.futures_activity`

**Purpose:** Build whole-trade USD-notional bars with exact prior-bar adaptation.

**Exact API:** {py:obj}`market_data.transforms.futures_activity.build_adaptive_futures_dollar_bars` · **Source:** [market_data/transforms/futures_activity.py:169](../../../../market_data/transforms/futures_activity.py#L169)

**Inputs and outputs:**

- **Args:**

  ```text
  trades: A validated futures-trade Arrow table for one source scope.
  instrument_spec: One effective-dated USD contract definition for the input.
  initial_dollar_threshold_cents: Positive whole-cent threshold for the first bar.
  lookback_bars: Positive number of completed bars in the rolling mean.
  overflow_policy: Must be ``"whole_trade"``; trades are never split.
  ```

- **Returns:**

  ```text
  Bars with exact integer-tick OHLC, causal source and availability fields,
  rational-cent notional, instrument-spec identity, and a completion flag.
  ```

- **Raises:**

  ```text
  TypeError: If ``instrument_spec`` is not an :class:`InstrumentSpec`.
  ValueError: If arguments, events, source scope, currency, instrument, or
      effective interval are invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_adaptive_futures_dollar_bars(trades=..., instrument_spec=..., initial_dollar_threshold_cents=..., lookback_bars=..., overflow_policy=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `build_adaptive_futures_volume_bars`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.futures_activity`

**Purpose:** Build causal whole-trade volume bars with a rolling adaptive threshold.

**Exact API:** {py:obj}`market_data.transforms.futures_activity.build_adaptive_futures_volume_bars` · **Source:** [market_data/transforms/futures_activity.py:76](../../../../market_data/transforms/futures_activity.py#L76)

**Inputs and outputs:**

- **Args:**

  ```text
  trades: A validated futures-trade Arrow table for one source scope.
  initial_volume_threshold: Positive integer quantity for the first bar.
  lookback_bars: Positive number of completed bars in the rolling mean.
  overflow_policy: Must be ``"whole_trade"``.
  ```

- **Returns:**

  ```text
  Bars with integer-tick OHLC, exact source and availability fields, and
  an explicit completion flag.
  ```

- **Raises:**

  ```text
  ValueError: If arguments, events, or source scope are invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_adaptive_futures_volume_bars(trades=..., initial_volume_threshold=..., lookback_bars=..., overflow_policy=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `build_futures_dollar_bars`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.futures_activity`

**Purpose:** Build causal USD-notional bars with exact contract economics and tick prices.

**Exact API:** {py:obj}`market_data.transforms.futures_activity.build_futures_dollar_bars` · **Source:** [market_data/transforms/futures_activity.py:121](../../../../market_data/transforms/futures_activity.py#L121)

**Inputs and outputs:**

- **Args:**

  ```text
  trades: A validated futures-trade Arrow table for one source scope.
  instrument_spec: One effective-dated USD contract definition for the input.
  dollar_threshold_cents: Positive whole-cent threshold for cumulative notional.
  overflow_policy: Must be ``"whole_trade"``; trades are never split.
  ```

- **Returns:**

  ```text
  Bars indexed by their final exchange event time, with exact tick OHLC,
  quantity, source identity, availability, completion, notional and the
  content identity of the instrument spec used.
  ```

- **Raises:**

  ```text
  TypeError: If ``instrument_spec`` is not an :class:`InstrumentSpec`.
  ValueError: If the threshold/policy, source scope, currency, instrument,
      effective interval, or trade events are invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_futures_dollar_bars(trades=..., instrument_spec=..., dollar_threshold_cents=..., overflow_policy=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `build_futures_volume_bars`

**Kind:** function · **Status:** stable · **Owner:** `market_data.transforms.futures_activity`

**Purpose:** Build completed volume bars from one source-scoped futures trade stream.

**Exact API:** {py:obj}`market_data.transforms.futures_activity.build_futures_volume_bars` · **Source:** [market_data/transforms/futures_activity.py:38](../../../../market_data/transforms/futures_activity.py#L38)

**Inputs and outputs:**

- **Args:**

  ```text
  trades: A validated futures-trade Arrow table.
  volume_threshold: Positive contract quantity that closes a bar.
  overflow_policy: Must be ``"whole_trade"``; trades are never split.
  ```

- **Returns:**

  ```text
  Bars indexed by their final exchange event time, with exact tick OHLC,
  quantity, source identity, causal availability, and a completion flag.
  ```

- **Raises:**

  ```text
  ValueError: If the threshold/policy is invalid, trade events fail schema
      validation, or the input mixes source scopes.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = build_futures_volume_bars(trades=..., volume_threshold=..., overflow_policy=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
