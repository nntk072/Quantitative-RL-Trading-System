# Integrations · `mt5.adapters.trader`

This page contains 7 public callable records owned by `integrations.mt5.adapters.trader`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `Trader`

**Kind:** class · **Status:** stable · **Owner:** `integrations.mt5.adapters.trader`

**Purpose:** Broker-neutral interface for managing and sizing open positions.

**Exact API:** {py:obj}`integrations.mt5.adapters.trader.Trader` · **Source:** [integrations/mt5/adapters/trader.py:5](../../../../integrations/mt5/adapters/trader.py#L5)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Trader(...)
```

**Lifecycle context:** Broker-neutral interface for managing and sizing open positions.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Trader.calculate_position_size`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.adapters.trader`

**Purpose:** Calculate a broker-compatible position size for a stop distance.

**Exact API:** {py:obj}`integrations.mt5.adapters.trader.Trader.calculate_position_size` · **Source:** [integrations/mt5/adapters/trader.py:89](../../../../integrations/mt5/adapters/trader.py#L89)

**Inputs and outputs:**

- **Args:**

  ```text
  *args: Adapter-specific positional arguments, such as the symbol and stop.
  **kwargs: Adapter-specific keyword arguments, such as the risk fraction.
  ```

- **Returns:**

  ```text
  Position size in broker lots.
  ```

- **Raises:**

  ```text
  NotImplementedError: Always raised by this abstract method; adapters must override it.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Trader(...)
result = instance.calculate_position_size(*args, **kwargs)
```

**Lifecycle context:** This callable participates in `Trader`: Broker-neutral interface for managing and sizing open positions. Related public lifecycle methods: {py:obj}`integrations.mt5.adapters.trader.Trader.open_position`, {py:obj}`integrations.mt5.adapters.trader.Trader.close_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_opened_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_all_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.send_to_break_even`, {py:obj}`integrations.mt5.adapters.trader.Trader.calculate_position_size`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Trader.close_positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.adapters.trader`

**Purpose:** Close the open positions that match the adapter-specific filters.

**Exact API:** {py:obj}`integrations.mt5.adapters.trader.Trader.close_positions` · **Source:** [integrations/mt5/adapters/trader.py:25](../../../../integrations/mt5/adapters/trader.py#L25)

**Inputs and outputs:**

- **Args:**

  ```text
  *args: Adapter-specific positional filter arguments.
  **kwargs: Adapter-specific keyword filter arguments.
  ```

- **Returns:**

  ```text
  Adapter-defined result of the close requests.
  ```

- **Raises:**

  ```text
  NotImplementedError: Always raised by this abstract method; adapters must override it.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Trader(...)
result = instance.close_positions(*args, **kwargs)
```

**Lifecycle context:** This callable participates in `Trader`: Broker-neutral interface for managing and sizing open positions. Related public lifecycle methods: {py:obj}`integrations.mt5.adapters.trader.Trader.open_position`, {py:obj}`integrations.mt5.adapters.trader.Trader.close_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_opened_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_all_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.send_to_break_even`, {py:obj}`integrations.mt5.adapters.trader.Trader.calculate_position_size`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Trader.get_all_positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.adapters.trader`

**Purpose:** Return every open position that the adapter can see.

**Exact API:** {py:obj}`integrations.mt5.adapters.trader.Trader.get_all_positions` · **Source:** [integrations/mt5/adapters/trader.py:57](../../../../integrations/mt5/adapters/trader.py#L57)

**Inputs and outputs:**

- **Args:**

  ```text
  *args: Adapter-specific positional arguments.
  **kwargs: Adapter-specific keyword arguments.
  ```

- **Returns:**

  ```text
  Adapter-defined collection of open positions.
  ```

- **Raises:**

  ```text
  NotImplementedError: Always raised by this abstract method; adapters must override it.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Trader(...)
result = instance.get_all_positions(*args, **kwargs)
```

**Lifecycle context:** This callable participates in `Trader`: Broker-neutral interface for managing and sizing open positions. Related public lifecycle methods: {py:obj}`integrations.mt5.adapters.trader.Trader.open_position`, {py:obj}`integrations.mt5.adapters.trader.Trader.close_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_opened_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_all_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.send_to_break_even`, {py:obj}`integrations.mt5.adapters.trader.Trader.calculate_position_size`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Trader.get_opened_positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.adapters.trader`

**Purpose:** Return the open positions that match the adapter-specific filters.

**Exact API:** {py:obj}`integrations.mt5.adapters.trader.Trader.get_opened_positions` · **Source:** [integrations/mt5/adapters/trader.py:41](../../../../integrations/mt5/adapters/trader.py#L41)

**Inputs and outputs:**

- **Args:**

  ```text
  *args: Adapter-specific positional filter arguments.
  **kwargs: Adapter-specific keyword filter arguments.
  ```

- **Returns:**

  ```text
  Adapter-defined pair of match count or volume and the matching positions.
  ```

- **Raises:**

  ```text
  NotImplementedError: Always raised by this abstract method; adapters must override it.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Trader(...)
result = instance.get_opened_positions(*args, **kwargs)
```

**Lifecycle context:** This callable participates in `Trader`: Broker-neutral interface for managing and sizing open positions. Related public lifecycle methods: {py:obj}`integrations.mt5.adapters.trader.Trader.open_position`, {py:obj}`integrations.mt5.adapters.trader.Trader.close_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_opened_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_all_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.send_to_break_even`, {py:obj}`integrations.mt5.adapters.trader.Trader.calculate_position_size`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Trader.open_position`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.adapters.trader`

**Purpose:** Open a position and return the broker result.

**Exact API:** {py:obj}`integrations.mt5.adapters.trader.Trader.open_position` · **Source:** [integrations/mt5/adapters/trader.py:9](../../../../integrations/mt5/adapters/trader.py#L9)

**Inputs and outputs:**

- **Args:**

  ```text
  *args: Adapter-specific positional arguments, such as symbol, volume, and order type.
  **kwargs: Adapter-specific keyword arguments, such as stop-loss and take-profit prices.
  ```

- **Returns:**

  ```text
  Broker result object, or ``None`` when the order was not sent or failed.
  ```

- **Raises:**

  ```text
  NotImplementedError: Always raised by this abstract method; adapters must override it.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Trader(...)
result = instance.open_position(*args, **kwargs)
```

**Lifecycle context:** This callable participates in `Trader`: Broker-neutral interface for managing and sizing open positions. Related public lifecycle methods: {py:obj}`integrations.mt5.adapters.trader.Trader.open_position`, {py:obj}`integrations.mt5.adapters.trader.Trader.close_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_opened_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_all_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.send_to_break_even`, {py:obj}`integrations.mt5.adapters.trader.Trader.calculate_position_size`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Trader.send_to_break_even`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.adapters.trader`

**Purpose:** Move the stop-loss of the selected positions to their break-even price.

**Exact API:** {py:obj}`integrations.mt5.adapters.trader.Trader.send_to_break_even` · **Source:** [integrations/mt5/adapters/trader.py:73](../../../../integrations/mt5/adapters/trader.py#L73)

**Inputs and outputs:**

- **Args:**

  ```text
  *args: Adapter-specific positional arguments, such as the position frame.
  **kwargs: Adapter-specific keyword arguments, such as the profit threshold.
  ```

- **Returns:**

  ```text
  Adapter-defined result of the stop-loss modifications.
  ```

- **Raises:**

  ```text
  NotImplementedError: Always raised by this abstract method; adapters must override it.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Trader(...)
result = instance.send_to_break_even(*args, **kwargs)
```

**Lifecycle context:** This callable participates in `Trader`: Broker-neutral interface for managing and sizing open positions. Related public lifecycle methods: {py:obj}`integrations.mt5.adapters.trader.Trader.open_position`, {py:obj}`integrations.mt5.adapters.trader.Trader.close_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_opened_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.get_all_positions`, {py:obj}`integrations.mt5.adapters.trader.Trader.send_to_break_even`, {py:obj}`integrations.mt5.adapters.trader.Trader.calculate_position_size`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
