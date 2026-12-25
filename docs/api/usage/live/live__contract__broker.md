# Live runtime · `contract.broker`

This page contains 10 public callable records owned by `live.contract.broker`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `BrokerAdapter`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** The operations the live runtime needs from a broker.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter` · **Source:** [live/contract/broker.py:26](../../../../live/contract/broker.py#L26)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
```

**Lifecycle context:** The operations the live runtime needs from a broker.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerError`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** A broker call failed. The runtime treats every broker error as fail-closed.

**Exact API:** {py:obj}`live.contract.broker.BrokerError` · **Source:** [live/contract/broker.py:22](../../../../live/contract/broker.py#L22)

**Observed usage:**

1. [test fixture: `submit`](../../../../tests/unit/live/test_provider_profiles.py#L60)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def submit(self, intent: OrderIntent) -> str:
    if self.fail_submit:
        raise BrokerError("synthetic transport failure")
    self.sent.append(intent)
    return "broker-1"
```

2. [production caller: `_call`](../../../../integrations/cqg_webapi/adapter.py#L321)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._loop:
            raise BrokerError("synchronous CQG adapter call from its event-loop thread")
        if (
            self._closed
            or (self._closing and not allow_closing)
            or (not self._connected and not allow_closing)
        ):
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.account`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Return the broker's current account view.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.account` · **Source:** [live/contract/broker.py:80](../../../../live/contract/broker.py#L80)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current account snapshot reported by the broker.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
result = instance.account()
```

**Lifecycle context:** This callable participates in `BrokerAdapter`: The operations the live runtime needs from a broker. Related public lifecycle methods: {py:obj}`live.contract.broker.BrokerAdapter.submit`, {py:obj}`live.contract.broker.BrokerAdapter.cancel`, {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes`, {py:obj}`live.contract.broker.BrokerAdapter.poll_reports`, {py:obj}`live.contract.broker.BrokerAdapter.poll_executions`, {py:obj}`live.contract.broker.BrokerAdapter.positions`, {py:obj}`live.contract.broker.BrokerAdapter.account`, {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.cancel`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Cancel an open order.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.cancel` · **Source:** [live/contract/broker.py:42](../../../../live/contract/broker.py#L42)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: The broker identifier of the order.
  ```

- **Raises:**

  ```text
  BrokerError: If the cancel cannot be sent.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
result = instance.cancel(broker_order_id=...)
```

**Lifecycle context:** This callable participates in `BrokerAdapter`: The operations the live runtime needs from a broker. Related public lifecycle methods: {py:obj}`live.contract.broker.BrokerAdapter.submit`, {py:obj}`live.contract.broker.BrokerAdapter.cancel`, {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes`, {py:obj}`live.contract.broker.BrokerAdapter.poll_reports`, {py:obj}`live.contract.broker.BrokerAdapter.poll_executions`, {py:obj}`live.contract.broker.BrokerAdapter.positions`, {py:obj}`live.contract.broker.BrokerAdapter.account`, {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.heartbeat_ns`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Return the local time of the last message from the broker, in UTC nanoseconds.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns` · **Source:** [live/contract/broker.py:87](../../../../live/contract/broker.py#L87)

**Inputs and outputs:**

- **Returns:**

  ```text
  Local UTC time, in nanoseconds, of the last message from the broker.
  ```

**Observed usage:**

1. [test fixture: `test_broker_error_is_a_runtime_error`](../../../../tests/unit/live/test_contract_coverage.py#L115)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_broker_error_is_a_runtime_error() -> None:
    assert issubclass(BrokerError, RuntimeError)
    adapter: BrokerAdapter = MockBroker()
    assert adapter.heartbeat_ns() == 0
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Return the fill reports received since the last call, in order.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.poll_executions` · **Source:** [live/contract/broker.py:66](../../../../live/contract/broker.py#L66)

**Inputs and outputs:**

- **Returns:**

  ```text
  Fill reports received since the previous call, in arrival order.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
result = instance.poll_executions()
```

**Lifecycle context:** This callable participates in `BrokerAdapter`: The operations the live runtime needs from a broker. Related public lifecycle methods: {py:obj}`live.contract.broker.BrokerAdapter.submit`, {py:obj}`live.contract.broker.BrokerAdapter.cancel`, {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes`, {py:obj}`live.contract.broker.BrokerAdapter.poll_reports`, {py:obj}`live.contract.broker.BrokerAdapter.poll_executions`, {py:obj}`live.contract.broker.BrokerAdapter.positions`, {py:obj}`live.contract.broker.BrokerAdapter.account`, {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Return the market quotes received since the last call, in order.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes` · **Source:** [live/contract/broker.py:52](../../../../live/contract/broker.py#L52)

**Inputs and outputs:**

- **Returns:**

  ```text
  Quotes received since the previous call, in arrival order.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
result = instance.poll_quotes()
```

**Lifecycle context:** This callable participates in `BrokerAdapter`: The operations the live runtime needs from a broker. Related public lifecycle methods: {py:obj}`live.contract.broker.BrokerAdapter.submit`, {py:obj}`live.contract.broker.BrokerAdapter.cancel`, {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes`, {py:obj}`live.contract.broker.BrokerAdapter.poll_reports`, {py:obj}`live.contract.broker.BrokerAdapter.poll_executions`, {py:obj}`live.contract.broker.BrokerAdapter.positions`, {py:obj}`live.contract.broker.BrokerAdapter.account`, {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Return the order status reports received since the last call, in order.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.poll_reports` · **Source:** [live/contract/broker.py:59](../../../../live/contract/broker.py#L59)

**Inputs and outputs:**

- **Returns:**

  ```text
  Order status reports received since the previous call, in arrival order.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
result = instance.poll_reports()
```

**Lifecycle context:** This callable participates in `BrokerAdapter`: The operations the live runtime needs from a broker. Related public lifecycle methods: {py:obj}`live.contract.broker.BrokerAdapter.submit`, {py:obj}`live.contract.broker.BrokerAdapter.cancel`, {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes`, {py:obj}`live.contract.broker.BrokerAdapter.poll_reports`, {py:obj}`live.contract.broker.BrokerAdapter.poll_executions`, {py:obj}`live.contract.broker.BrokerAdapter.positions`, {py:obj}`live.contract.broker.BrokerAdapter.account`, {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.positions`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Return the broker's current positions.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.positions` · **Source:** [live/contract/broker.py:73](../../../../live/contract/broker.py#L73)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current positions reported by the broker.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
result = instance.positions()
```

**Lifecycle context:** This callable participates in `BrokerAdapter`: The operations the live runtime needs from a broker. Related public lifecycle methods: {py:obj}`live.contract.broker.BrokerAdapter.submit`, {py:obj}`live.contract.broker.BrokerAdapter.cancel`, {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes`, {py:obj}`live.contract.broker.BrokerAdapter.poll_reports`, {py:obj}`live.contract.broker.BrokerAdapter.poll_executions`, {py:obj}`live.contract.broker.BrokerAdapter.positions`, {py:obj}`live.contract.broker.BrokerAdapter.account`, {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerAdapter.submit`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.broker`

**Purpose:** Submit an order and return the broker order id.

**Exact API:** {py:obj}`live.contract.broker.BrokerAdapter.submit` · **Source:** [live/contract/broker.py:29](../../../../live/contract/broker.py#L29)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: The admitted intent.
  ```

- **Returns:**

  ```text
  The broker's order identifier.
  ```

- **Raises:**

  ```text
  BrokerError: If the broker refuses or cannot be reached.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = BrokerAdapter(...)
result = instance.submit(intent=...)
```

**Lifecycle context:** This callable participates in `BrokerAdapter`: The operations the live runtime needs from a broker. Related public lifecycle methods: {py:obj}`live.contract.broker.BrokerAdapter.submit`, {py:obj}`live.contract.broker.BrokerAdapter.cancel`, {py:obj}`live.contract.broker.BrokerAdapter.poll_quotes`, {py:obj}`live.contract.broker.BrokerAdapter.poll_reports`, {py:obj}`live.contract.broker.BrokerAdapter.poll_executions`, {py:obj}`live.contract.broker.BrokerAdapter.positions`, {py:obj}`live.contract.broker.BrokerAdapter.account`, {py:obj}`live.contract.broker.BrokerAdapter.heartbeat_ns`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`
