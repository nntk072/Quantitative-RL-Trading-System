# Integrations · `mt5.live_adapter`

This page contains 24 public callable records owned by `integrations.mt5.live_adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `InstrumentMapping`

**Kind:** class · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Explicit broker symbol and price/volume units for one neutral symbol.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.InstrumentMapping` · **Source:** [integrations/mt5/live_adapter.py:141](../../../../integrations/mt5/live_adapter.py#L141)

**Observed usage:**

1. [test fixture: `_adapter`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L67)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    return Mt5BrokerAdapter(
        cast(TerminalApi, api if api is not None else FakeApi()),
        account_id="123",
        server="Demo",
        mappings={
            "US100": InstrumentMapping(
                "USTEC",
                Decimal("0.5"),
                Decimal("0.1"),
                Decimal("0.1"),
                Decimal("0.1"),
            )
        },
    )
```

2. [production caller: `from_profile`](../../../../integrations/mt5/live_adapter.py#L237)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            raise ValueError("broker profile provider does not match MT5 terminal")
        mappings = {}
        for route in profile.instruments:
            if route.provider_quantity_step is None or route.provider_min_quantity is None:
                raise ValueError("MT5 profile requires explicit quantity step and minimum")
            mappings[route.symbol] = InstrumentMapping(
                route.provider_symbol,
                route.price_tick,
                route.provider_quantity_per_lot,
                route.provider_quantity_step,
                route.provider_min_quantity,
            )
        return cls(
            api,
            account_id=profile.scope.account_id,
            server=profile.routing_realm,
            mappings=mappings,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter`

**Kind:** class · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Implement BrokerAdapter using only the injected terminal API.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter` · **Source:** [integrations/mt5/live_adapter.py:164](../../../../integrations/mt5/live_adapter.py#L164)

**Observed usage:**

1. [test fixture: `_adapter`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L62)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _adapter(api: FakeApi | None = None) -> Mt5BrokerAdapter:
    return Mt5BrokerAdapter(
        cast(TerminalApi, api if api is not None else FakeApi()),
        account_id="123",
        server="Demo",
        mappings={
            "US100": InstrumentMapping(
                "USTEC",
                Decimal("0.5"),
                Decimal("0.1"),
                Decimal("0.1"),
                Decimal("0.1"),
            )
        },
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi`

**Kind:** class · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Minimal injected subset of the MetaTrader5 Python API.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi` · **Source:** [integrations/mt5/live_adapter.py:30](../../../../integrations/mt5/live_adapter.py#L30)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
```

**Lifecycle context:** Minimal injected subset of the MetaTrader5 Python API.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.account`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Return balances for the exact configured terminal account.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.account` · **Source:** [integrations/mt5/live_adapter.py:476](../../../../integrations/mt5/live_adapter.py#L476)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current account snapshot in integer cents.
  ```

- **Raises:**

  ```text
  BrokerError: If the connected terminal identity or balance data is invalid.
  ```

**Observed usage:**

1. [test fixture: `test_history_api_failure_and_disconnect_are_fail_closed`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L147)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_history_api_failure_and_disconnect_are_fail_closed():
    api = FakeApi()
    api.deals = None
    adapter = _adapter(api)
    with pytest.raises(BrokerError):
        adapter.snapshot(request_id="r1", history_from_ns=0, as_of_ns=20_000_000_000)
    adapter.close()
    assert api.closed
    with pytest.raises(BrokerError, match="disconnected"):
        adapter.account()
```

2. [test fixture: `test_limit_order_quote_and_account_units_are_explicit`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L168)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter.submit(intent)
    assert api.sent[0]["type"] == 3
    assert api.sent[0]["price"] == pytest.approx(101.0)
    quote = adapter.poll_quotes()[0]
    assert (quote.bid_ticks, quote.ask_ticks) == (200, 201)
    account = adapter.account()
    assert (account.balance_cents, account.equity_cents) == (100_000, 99_900)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.cancel`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Request cancellation of one terminal order ticket.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.cancel` · **Source:** [integrations/mt5/live_adapter.py:432](../../../../integrations/mt5/live_adapter.py#L432)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Provider order ticket returned by ``submit``.
  ```

- **Raises:**

  ```text
  BrokerError: If the ticket is malformed or the terminal call fails.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Mt5BrokerAdapter(...)
result = instance.cancel(broker_order_id=...)
```

**Lifecycle context:** This callable participates in `Mt5BrokerAdapter`: Implement BrokerAdapter using only the injected terminal API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.from_profile`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.submit`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.cancel`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_quotes`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.account`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.positions`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_reports`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_executions`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Disconnect the injected terminal client once.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.close` · **Source:** [integrations/mt5/live_adapter.py:746](../../../../integrations/mt5/live_adapter.py#L746)

**Observed usage:**

1. [test fixture: `test_history_api_failure_and_disconnect_are_fail_closed`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L144)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_history_api_failure_and_disconnect_are_fail_closed():
    api = FakeApi()
    api.deals = None
    adapter = _adapter(api)
    with pytest.raises(BrokerError):
        adapter.snapshot(request_id="r1", history_from_ns=0, as_of_ns=20_000_000_000)
    adapter.close()
    assert api.closed
    with pytest.raises(BrokerError, match="disconnected"):
        adapter.account()
```

2. [test fixture: `test_profile_factory_binds_the_configured_mt5_account_and_routes`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L196)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profile_factory_binds_the_configured_mt5_account_and_routes() -> None:
    module = FakeMetaTrader5()
    adapter = create_mt5_adapter_from_profile(
        _profile(), {"password": _TEST_CRED}, api_module=module
    )

    assert isinstance(adapter, Mt5BrokerAdapter)
    assert module.initialize_call is not None
    assert module.initialize_call[1]["login"] == 123
    assert module.initialize_call[1]["server"] == "Demo"
    adapter.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Build mappings directly from an existing broker profile's routes.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.from_profile` · **Source:** [integrations/mt5/live_adapter.py:215](../../../../integrations/mt5/live_adapter.py#L215)

**Inputs and outputs:**

- **Args:**

  ```text
  api: Injected terminal API implementation.
  profile: Validated provider profile selected by the caller.
  timeout_seconds: Positive configured timeout bound for the client integration.
  ```

- **Returns:**

  ```text
  Adapter bound to the profile's account, server, and instrument routes.
  ```

- **Raises:**

  ```text
  ValueError: If the provider identity or profile route is incompatible.
  ```

**Observed usage:**

1. [test fixture: `test_profile_loader_accepts_provider_volume_constraints`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L231)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    route = profile.instruments[0]
    assert route.provider_quantity_step == Decimal("0.1")
    assert route.provider_min_quantity == Decimal("0.1")

    api = FakeApi()
    adapter = Mt5BrokerAdapter.from_profile(api, profile)
    intent = OrderIntent(
        "client-quantity",
        "US100",
        Side.BUY,
        OrderKind.MARKET,
# … caller assertions omitted …
```

2. [production caller: `create_mt5_adapter_from_profile`](../../../../integrations/mt5/native_api.py#L464)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        terminal_path=terminal_path,
        timeout_ms=connection_timeout_ms,
        api_module=api_module,
    )
    try:
        return Mt5BrokerAdapter.from_profile(
            terminal,
            profile,
            timeout_seconds=adapter_timeout_seconds,
        )
    except Exception:
        terminal.close()
        raise
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.heartbeat_ns`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Return the local receive timestamp of the most recent successful terminal call.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.heartbeat_ns` · **Source:** [integrations/mt5/live_adapter.py:736](../../../../integrations/mt5/live_adapter.py#L736)

**Inputs and outputs:**

- **Returns:**

  ```text
  Local monotonic-independent receive timestamp in UTC nanoseconds.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Mt5BrokerAdapter(...)
result = instance.heartbeat_ns()
```

**Lifecycle context:** This callable participates in `Mt5BrokerAdapter`: Implement BrokerAdapter using only the injected terminal API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.from_profile`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.submit`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.cancel`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_quotes`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.account`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.positions`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_reports`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_executions`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Drain executions accumulated by the most recent history snapshot.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_executions` · **Source:** [integrations/mt5/live_adapter.py:597](../../../../integrations/mt5/live_adapter.py#L597)

**Inputs and outputs:**

- **Returns:**

  ```text
  Execution rows buffered since the previous call.
  ```

**Observed usage:**

1. [test fixture: `test_repeated_history_snapshot_does_not_duplicate_fills`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L276)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    adapter = _adapter(api)
    as_of_ns = time.time_ns() + 1_000_000_000

    first = adapter.snapshot(request_id="snapshot-1", history_from_ns=0, as_of_ns=as_of_ns)
    first_executions = adapter.poll_executions()
    second = adapter.snapshot(request_id="snapshot-2", history_from_ns=0, as_of_ns=as_of_ns)

    assert first.open_orders[0].filled_lots == 1
    assert len(first_executions) == 1
    assert second.open_orders[0].filled_lots == 1
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Return latest mapped quotes with local receive timestamps and sequences.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_quotes` · **Source:** [integrations/mt5/live_adapter.py:449](../../../../integrations/mt5/live_adapter.py#L449)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current quotes for each configured symbol.
  ```

- **Raises:**

  ```text
  BrokerError: If terminal data or configured symbol metadata is malformed.
  ```

**Observed usage:**

1. [test fixture: `test_limit_order_quote_and_account_units_are_explicit`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L166)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        scope=BrokerScope("mt5_terminal", "123"),
    )
    adapter.submit(intent)
    assert api.sent[0]["type"] == 3
    assert api.sent[0]["price"] == pytest.approx(101.0)
    quote = adapter.poll_quotes()[0]
    assert (quote.bid_ticks, quote.ask_ticks) == (200, 201)
    account = adapter.account()
    assert (account.balance_cents, account.equity_cents) == (100_000, 99_900)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Return active orders currently visible in the terminal.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_reports` · **Source:** [integrations/mt5/live_adapter.py:546](../../../../integrations/mt5/live_adapter.py#L546)

**Inputs and outputs:**

- **Returns:**

  ```text
  Active order reports for the configured account.
  ```

- **Raises:**

  ```text
  BrokerError: If terminal account or order state is invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = Mt5BrokerAdapter(...)
result = instance.poll_reports()
```

**Lifecycle context:** This callable participates in `Mt5BrokerAdapter`: Implement BrokerAdapter using only the injected terminal API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.from_profile`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.submit`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.cancel`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_quotes`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.account`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.positions`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_reports`, {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.poll_executions`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Return mapped signed positions for the configured account.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.positions` · **Source:** [integrations/mt5/live_adapter.py:512](../../../../integrations/mt5/live_adapter.py#L512)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current signed positions in integer lot units.
  ```

- **Raises:**

  ```text
  BrokerError: If an account, symbol, or provider quantity cannot be verified.
  ```

**Observed usage:**

1. [production caller: `snapshot`](../../../../integrations/mt5/live_adapter.py#L693)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                self._filled_by_order.get(execution.broker_order_id, 0) + execution.lots
            )
            new_executions.append(execution)
        self._execution_buffer.extend(new_executions)
        account = self.account()
        positions = tuple(self.positions())
        open_reports = tuple(
            BrokerOrderReport(
                str(row.ticket),
                self._tickets.get(str(row.ticket), str(row.comment)),
                self._order_status(getattr(row, "state", None)),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Collect one local terminal snapshot for the supplied history interval.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.snapshot` · **Source:** [integrations/mt5/live_adapter.py:606](../../../../integrations/mt5/live_adapter.py#L606)

**Inputs and outputs:**

- **Args:**

  ```text
  request_id: Stable identity for this snapshot request.
  history_from_ns: Inclusive beginning of the history interval in UTC nanoseconds.
  as_of_ns: Requested snapshot cutoff in UTC nanoseconds.
  ```

- **Returns:**

  ```text
  Account, position, order, and execution evidence from the terminal.
  ```

- **Raises:**

  ```text
  BrokerError: If the terminal response or mapped history is incomplete or malformed.
  ```

**Observed usage:**

1. [test fixture: `test_history_api_failure_and_disconnect_are_fail_closed`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L143)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_history_api_failure_and_disconnect_are_fail_closed():
    api = FakeApi()
    api.deals = None
    adapter = _adapter(api)
    with pytest.raises(BrokerError):
        adapter.snapshot(request_id="r1", history_from_ns=0, as_of_ns=20_000_000_000)
    adapter.close()
    assert api.closed
    with pytest.raises(BrokerError, match="disconnected"):
        adapter.account()
```

2. [test fixture: `test_snapshot_separates_active_orders_from_terminal_order_history`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L253)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    api.active_orders = (SimpleNamespace(ticket=44, comment="open-client", state=1, time_setup=10),)
    api.orders = (SimpleNamespace(ticket=43, comment="closed-client", state=4, time_setup=9),)
    adapter = _adapter(api)
    as_of_ns = time.time_ns() + 1_000_000_000

    snapshot = adapter.snapshot(
        request_id="snapshot-1",
        history_from_ns=0,
        as_of_ns=as_of_ns,
    )

    assert snapshot.complete == frozenset(SnapshotPart)
    assert [row.client_order_id for row in snapshot.open_orders] == ["open-client"]
    assert [row.client_order_id for row in snapshot.completed_orders] == ["closed-client"]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `Mt5BrokerAdapter.submit`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Submit one scoped order after account, symbol, and volume checks.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.Mt5BrokerAdapter.submit` · **Source:** [integrations/mt5/live_adapter.py:316](../../../../integrations/mt5/live_adapter.py#L316)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Runtime order intent admitted by shared risk controls.
  ```

- **Returns:**

  ```text
  Terminal order ticket as a string.
  ```

- **Raises:**

  ```text
  BrokerError: If account identity, mapping, request validation, or acknowledgement fails.
  ```

**Observed usage:**

1. [test fixture: `test_market_order_mapping_is_idempotent_and_preserves_client_comment`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L91)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        2,
        None,
        1,
        scope=BrokerScope("mt5_terminal", "123"),
    )
    assert adapter.submit(intent) == "44"
    assert adapter.submit(intent) == "44"
    assert len(api.sent) == 1
    assert api.sent[0]["comment"] == "client-1"
    assert api.sent[0]["volume"] == pytest.approx(0.2)
```

2. [test fixture: `test_mismatched_account_and_unsupported_reduce_only_fail_closed`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L113)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        None,
        1,
        scope=BrokerScope("mt5_terminal", "123"),
    )
    with pytest.raises(BrokerError, match="account or server"):
        adapter.submit(intent)
    with pytest.raises(BrokerError, match="unsupported"):
        _adapter().submit(
            OrderIntent(
                "client-2",
                "US100",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.account_info`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Read terminal account identity and balances.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info` · **Source:** [integrations/mt5/live_adapter.py:33](../../../../integrations/mt5/live_adapter.py#L33)

**Inputs and outputs:**

- **Returns:**

  ```text
  Provider account object, or its API error value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.account_info()
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.history_deals_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Read execution history in a provider time range.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get` · **Source:** [integrations/mt5/live_adapter.py:97](../../../../integrations/mt5/live_adapter.py#L97)

**Inputs and outputs:**

- **Args:**

  ```text
  start: Inclusive or provider-defined start timestamp.
  end: Provider-defined end timestamp.
  ```

- **Returns:**

  ```text
  Historical deal rows, or its API error value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.history_deals_get(start=..., end=...)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.history_orders_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Read order history in a provider time range.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get` · **Source:** [integrations/mt5/live_adapter.py:85](../../../../integrations/mt5/live_adapter.py#L85)

**Inputs and outputs:**

- **Args:**

  ```text
  start: Inclusive or provider-defined start timestamp.
  end: Provider-defined end timestamp.
  ```

- **Returns:**

  ```text
  Historical order rows, or its API error value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.history_orders_get(start=..., end=...)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.order_check`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Check one request against current terminal constraints.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_check` · **Source:** [integrations/mt5/live_adapter.py:120](../../../../integrations/mt5/live_adapter.py#L120)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Provider-native order request to validate.
  ```

- **Returns:**

  ```text
  Provider validation result.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.order_check(request=...)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.order_send`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Send one trade request.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send` · **Source:** [integrations/mt5/live_adapter.py:109](../../../../integrations/mt5/live_adapter.py#L109)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Provider-native request fields assembled by the adapter.
  ```

- **Returns:**

  ```text
  Provider result including a retcode and, when accepted, ticket identity.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.order_send(request=...)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.orders_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Read current active orders.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get` · **Source:** [integrations/mt5/live_adapter.py:74](../../../../integrations/mt5/live_adapter.py#L74)

**Inputs and outputs:**

- **Args:**

  ```text
  **kwargs: Provider filters supported by the injected terminal client.
  ```

- **Returns:**

  ```text
  Active provider order rows, or its API error value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.orders_get(**kwargs)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.positions_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Read current positions.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get` · **Source:** [integrations/mt5/live_adapter.py:63](../../../../integrations/mt5/live_adapter.py#L63)

**Inputs and outputs:**

- **Args:**

  ```text
  **kwargs: Provider filters supported by the injected terminal client.
  ```

- **Returns:**

  ```text
  Current provider position rows, or its API error value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.positions_get(**kwargs)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.shutdown`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Disconnect the terminal API session.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.shutdown` · **Source:** [integrations/mt5/live_adapter.py:131](../../../../integrations/mt5/live_adapter.py#L131)

**Inputs and outputs:**

- **Returns:**

  ```text
  Provider result from the shutdown operation.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.shutdown()
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.symbol_info`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Read exact terminal metadata for one provider symbol.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info` · **Source:** [integrations/mt5/live_adapter.py:41](../../../../integrations/mt5/live_adapter.py#L41)

**Inputs and outputs:**

- **Args:**

  ```text
  symbol: Provider-side instrument identifier.
  ```

- **Returns:**

  ```text
  Provider symbol metadata, or its API error value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.symbol_info(symbol=...)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TerminalApi.symbol_info_tick`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.live_adapter`

**Purpose:** Read the latest terminal quote for one provider symbol.

**Exact API:** {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick` · **Source:** [integrations/mt5/live_adapter.py:52](../../../../integrations/mt5/live_adapter.py#L52)

**Inputs and outputs:**

- **Args:**

  ```text
  symbol: Provider-side instrument identifier.
  ```

- **Returns:**

  ```text
  Provider quote object, or its API error value.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TerminalApi(...)
result = instance.symbol_info_tick(symbol=...)
```

**Lifecycle context:** This callable participates in `TerminalApi`: Minimal injected subset of the MetaTrader5 Python API. Related public lifecycle methods: {py:obj}`integrations.mt5.live_adapter.TerminalApi.account_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.symbol_info_tick`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.positions_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_orders_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.history_deals_get`, {py:obj}`integrations.mt5.live_adapter.TerminalApi.order_send`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
