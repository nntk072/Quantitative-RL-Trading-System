# Integrations · `rithmic.live_adapter`

This page contains 26 public callable records owned by `integrations.rithmic.live_adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RithmicAdapter`

**Kind:** class · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Implement the synchronous live broker contract over an injected Rithmic client.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter` · **Source:** [integrations/rithmic/live_adapter.py:148](../../../../integrations/rithmic/live_adapter.py#L148)

**Observed usage:**

1. [test fixture: `_adapter`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L98)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _adapter(
    loop: asyncio.AbstractEventLoop,
) -> tuple[RithmicAdapter, FakeRithmicClient, BrokerScope]:
    scope = BrokerScope("rithmic", "R-17")
    client = FakeRithmicClient()
    adapter = RithmicAdapter(
        client,
        loop,
        scope,
        (RithmicInstrument("NQM6", "CME", Decimal("0.25"), 2),),
        clock_ns=lambda: 99,
    )
    return adapter, client, scope
```

2. [test fixture: `test_adapter_does_not_overclaim_native_reconciliation_capabilities`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L129)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
) -> None:
    client = FakeRithmicClient()
    client.supports_reconciliation = False
    client.supports_execution_finality = False
    client.supports_quotes = False
    adapter = RithmicAdapter(
        client,
        running_loop,
        BrokerScope("rithmic", "R-17"),
        (RithmicInstrument("NQM6", "CME", Decimal("0.25"), 2),),
    )
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supports_quotes is False
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Normalized async binding for the Rithmic Order, PnL, and market-data plants.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicClient` · **Source:** [integrations/rithmic/live_adapter.py:37](../../../../integrations/rithmic/live_adapter.py#L37)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicClient(...)
```

**Lifecycle context:** Normalized async binding for the Rithmic Order, PnL, and market-data plants.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicInstrument`

**Kind:** class · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Bind one exact Rithmic contract to project tick and lot units.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicInstrument` · **Source:** [integrations/rithmic/live_adapter.py:120](../../../../integrations/rithmic/live_adapter.py#L120)

**Observed usage:**

1. [test fixture: `_adapter`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L102)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _adapter(
    loop: asyncio.AbstractEventLoop,
) -> tuple[RithmicAdapter, FakeRithmicClient, BrokerScope]:
    scope = BrokerScope("rithmic", "R-17")
    client = FakeRithmicClient()
    adapter = RithmicAdapter(
        client,
        loop,
        scope,
        (RithmicInstrument("NQM6", "CME", Decimal("0.25"), 2),),
        clock_ns=lambda: 99,
    )
    return adapter, client, scope
```

2. [test fixture: `test_adapter_does_not_overclaim_native_reconciliation_capabilities`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L133)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    client.supports_quotes = False
    adapter = RithmicAdapter(
        client,
        running_loop,
        BrokerScope("rithmic", "R-17"),
        (RithmicInstrument("NQM6", "CME", Decimal("0.25"), 2),),
    )
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supports_quotes is False
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.account`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return validated account values for the configured Rithmic account.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.account` · **Source:** [integrations/rithmic/live_adapter.py:594](../../../../integrations/rithmic/live_adapter.py#L594)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (AccountSnapshot).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicAdapter(...)
result = instance.account()
```

**Lifecycle context:** This callable participates in `RithmicAdapter`: Implement the synchronous live broker contract over an injected Rithmic client. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.from_profile`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.instruments_from_profile`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.submit`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.cancel`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_disconnect`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_reconnect`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_report`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_execution`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.cancel`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Request cancellation by exact Rithmic basket identifier.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.cancel` · **Source:** [integrations/rithmic/live_adapter.py:397](../../../../integrations/rithmic/live_adapter.py#L397)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Nonempty broker identifier previously returned by submit.
  ```

- **Raises:**

  ```text
  BrokerError: If the identifier is empty or the provider outcome is ambiguous.
  ```

**Observed usage:**

1. [test fixture: `test_disconnect_and_close_fail_closed`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L254)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_disconnect_and_close_fail_closed(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    adapter.on_disconnect()
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError):
        adapter.submit(intent)
    adapter.on_reconnect()
    adapter.cancel("basket-1")
    adapter.close()
    assert client.cancelled == ["R-17:basket-1"]
    assert client.closed
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Close the provider client and permanently reject further operations.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.close` · **Source:** [integrations/rithmic/live_adapter.py:666](../../../../integrations/rithmic/live_adapter.py#L666)

**Observed usage:**

1. [test fixture: `test_disconnect_and_close_fail_closed`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L255)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_disconnect_and_close_fail_closed(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    adapter.on_disconnect()
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError):
        adapter.submit(intent)
    adapter.on_reconnect()
    adapter.cancel("basket-1")
    adapter.close()
    assert client.cancelled == ["R-17:basket-1"]
    assert client.closed
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Bind a Rithmic client to the exact account and exchange routes in a profile.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.from_profile` · **Source:** [integrations/rithmic/live_adapter.py:240](../../../../integrations/rithmic/live_adapter.py#L240)

**Inputs and outputs:**

- **Args:**

  ```text
  client: Underlying provider transport or SDK client.
  loop: Asyncio event loop driving provider I/O.
  profile: Validated account and provider profile.
  timeout: Operation timeout in seconds.
  clock_ns: Callable returning current UTC time in nanoseconds.
  max_pending: Maximum number of buffered pending events.
  ```

- **Returns:**

  ```text
  Result value (RithmicAdapter).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_bind_profiles_without_guessing_provider_routes`](../../../../tests/unit/live/test_provider_profiles.py#L570)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    try:
        assert isinstance(
            IbkrAdapter.from_profile(cast(IbkrClient, object()), loop, base), IbkrAdapter
        )
        assert isinstance(
            RithmicAdapter.from_profile(cast(RithmicClient, object()), loop, rithmic_profile),
            RithmicAdapter,
        )
        assert isinstance(
            CQGWebAPIAdapter.from_profile(cast(CQGWebAPIClient, object()), loop, cqg_profile),
            CQGWebAPIAdapter,
# … caller assertions omitted …
```

2. [production caller: `build`](../../../../integrations/provider_factories.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        lambda p, c: NativeRithmicClient.connect_profile(p, dict(c))
                    )
                    client = _submit(
                        provider_loop, lambda: connector(profile, credentials), timeout
                    )
                    return RithmicAdapter.from_profile(
                        client, provider_loop, profile, timeout=timeout
                    )
                if provider == ProviderKind.TRADOVATE:
                    from integrations.tradovate.adapter import TradovateAdapter
                    from integrations.tradovate.native_client import TradovateNativeClient

                    connector = tradovate_factory or (
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.heartbeat_ns`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return the local receive time of the most recent Rithmic message.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.heartbeat_ns` · **Source:** [integrations/rithmic/live_adapter.py:657](../../../../integrations/rithmic/live_adapter.py#L657)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (int).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicAdapter(...)
result = instance.heartbeat_ns()
```

**Lifecycle context:** This callable participates in `RithmicAdapter`: Implement the synchronous live broker contract over an injected Rithmic client. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.from_profile`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.instruments_from_profile`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.submit`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.cancel`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_disconnect`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_reconnect`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_report`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_execution`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.instruments_from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Build exact Rithmic units and exchange routes from a validated profile.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.instruments_from_profile` · **Source:** [integrations/rithmic/live_adapter.py:274](../../../../integrations/rithmic/live_adapter.py#L274)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated account and provider profile.
  ```

- **Returns:**

  ```text
  Result value (tuple[RithmicInstrument, ...]).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_build_unit_routes_from_profile_identity`](../../../../tests/unit/live/test_provider_profiles.py#L527)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        provider_id="tradovate",
        scope=BrokerScope("tradovate", "42"),
        provider_settings=(("account_spec", "trader-x"),),
    )

    assert RithmicAdapter.instruments_from_profile(rithmic_profile) == (
        RithmicInstrument("ESM7", "CME", Decimal("0.25"), 1),
    )
    assert CQGWebAPIAdapter.instruments_from_profile(cqg_profile) == (
        CQGInstrument("ESM7", 7912, Decimal("0.25"), 1),
    )
# … caller assertions omitted …
```

2. [production caller: `from_profile`](../../../../integrations/rithmic/live_adapter.py#L267)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def from_profile(
    cls,
    client: RithmicClient,
    loop: asyncio.AbstractEventLoop,
    profile: BrokerProfile,
    *,
    timeout: float = 10.0,
    clock_ns: Callable[[], int] = time.time_ns,
    max_pending: int = 4096,
) -> RithmicAdapter:
    return cls(
        client,
        loop,
        profile.scope,
        cls.instruments_from_profile(profile),
        timeout=timeout,
        clock_ns=clock_ns,
        max_pending=max_pending,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.on_disconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Require full reconciliation after a Rithmic plant disconnect.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_disconnect` · **Source:** [integrations/rithmic/live_adapter.py:410](../../../../integrations/rithmic/live_adapter.py#L410)

**Observed usage:**

1. [test fixture: `test_disconnect_and_close_fail_closed`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L249)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_disconnect_and_close_fail_closed(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    adapter.on_disconnect()
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError):
        adapter.submit(intent)
    adapter.on_reconnect()
    adapter.cancel("basket-1")
    adapter.close()
    assert client.cancelled == ["R-17:basket-1"]
    assert client.closed
```

2. [production caller: `on_report`](../../../../integrations/rithmic/live_adapter.py#L464)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            or (
                report.filled_lots is not None
                and (type(report.filled_lots) is not int or report.filled_lots < 0)
            )
        ):
            self.on_disconnect()
            raise BrokerError("Rithmic order report is malformed or out of scope")
        with self._lock:
            self._heartbeat = report.receive_ns
            self._enqueue(self._reports, report)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.on_execution`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Queue a validated execution once by account-scoped Rithmic execution ID.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_execution` · **Source:** [integrations/rithmic/live_adapter.py:470](../../../../integrations/rithmic/live_adapter.py#L470)

**Inputs and outputs:**

- **Args:**

  ```text
  execution: Value for ``execution`` (Execution).
  ```

**Observed usage:**

1. [test fixture: `test_callbacks_validate_account_and_instrument_and_dedupe_executions`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L202)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "exec-1", "basket-1", "client-1", Side.BUY, 1, 20000, 20, 21, 1, scope, "NQM6"
    )
    report = BrokerOrderReport("basket-1", "client-1", "Open", "", 20, 21, 1, scope)
    quote = MarketQuote("NQM6", 20000, 20001, 20, 21, 1)

    adapter.on_execution(execution)
    adapter.on_execution(execution)
    adapter.on_report(report)
    adapter.on_quote(quote)
    assert adapter.poll_executions() == [execution]
    assert adapter.poll_reports() == [report]
# … caller assertions omitted …
```

2. [production caller: `__init__`](../../../../integrations/rithmic/live_adapter.py#L237)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            quote_listener(self.on_quote)
        execution_listener = getattr(client, "add_execution_listener", None)
        if bool(getattr(client, "supports_execution_callbacks", False)) and callable(
            execution_listener
        ):
            execution_listener(self.on_execution)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.on_quote`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Queue a validated quote for one configured Rithmic contract.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_quote` · **Source:** [integrations/rithmic/live_adapter.py:508](../../../../integrations/rithmic/live_adapter.py#L508)

**Inputs and outputs:**

- **Args:**

  ```text
  quote: Value for ``quote`` (MarketQuote).
  ```

**Observed usage:**

1. [test fixture: `test_callbacks_validate_account_and_instrument_and_dedupe_executions`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L205)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    quote = MarketQuote("NQM6", 20000, 20001, 20, 21, 1)

    adapter.on_execution(execution)
    adapter.on_execution(execution)
    adapter.on_report(report)
    adapter.on_quote(quote)
    assert adapter.poll_executions() == [execution]
    assert adapter.poll_reports() == [report]
    assert adapter.poll_quotes() == [quote]

    with pytest.raises(BrokerError):
# … caller assertions omitted …
```

2. [production caller: `__init__`](../../../../integrations/rithmic/live_adapter.py#L232)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        order_listener = getattr(client, "add_order_listener", None)
        if bool(getattr(client, "supports_order_callbacks", False)) and callable(order_listener):
            order_listener(self.on_report)
        quote_listener = getattr(client, "add_quote_listener", None)
        if self.supports_quotes and callable(quote_listener):
            quote_listener(self.on_quote)
        execution_listener = getattr(client, "add_execution_listener", None)
        if bool(getattr(client, "supports_execution_callbacks", False)) and callable(
            execution_listener
        ):
            execution_listener(self.on_execution)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.on_reconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Restore transport availability while keeping order entry disabled.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_reconnect` · **Source:** [integrations/rithmic/live_adapter.py:416](../../../../integrations/rithmic/live_adapter.py#L416)

**Observed usage:**

1. [test fixture: `test_callbacks_validate_account_and_instrument_and_dedupe_executions`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L212)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert adapter.poll_reports() == [report]
    assert adapter.poll_quotes() == [quote]

    with pytest.raises(BrokerError):
        adapter.on_execution(replace(execution, scope=replace(scope, account_id="R-18")))
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_quote(replace(quote, symbol="ESM6"))
```

2. [test fixture: `test_reconciliation_requires_complete_exact_account_and_window`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L240)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_reconciliation_requires_complete_exact_account_and_window(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    client.snapshot = _complete_snapshot(scope)
    assert adapter.reconciliation_snapshot(100, 200) == client.snapshot

    client.snapshot = replace(client.snapshot, scope=replace(scope, account_id="R-18"))
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.reconciliation_snapshot(100, 200)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.on_report`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Queue one account-scoped normalized Rithmic order update.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_report` · **Source:** [integrations/rithmic/live_adapter.py:436](../../../../integrations/rithmic/live_adapter.py#L436)

**Inputs and outputs:**

- **Args:**

  ```text
  report: Value for ``report`` (BrokerOrderReport).
  ```

**Observed usage:**

1. [test fixture: `test_callbacks_validate_account_and_instrument_and_dedupe_executions`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L204)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    report = BrokerOrderReport("basket-1", "client-1", "Open", "", 20, 21, 1, scope)
    quote = MarketQuote("NQM6", 20000, 20001, 20, 21, 1)

    adapter.on_execution(execution)
    adapter.on_execution(execution)
    adapter.on_report(report)
    adapter.on_quote(quote)
    assert adapter.poll_executions() == [execution]
    assert adapter.poll_reports() == [report]
    assert adapter.poll_quotes() == [quote]

# … caller assertions omitted …
```

2. [production caller: `__init__`](../../../../integrations/rithmic/live_adapter.py#L229)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        self._quotes: deque[MarketQuote] = deque()
        self._seen_executions: set[str] = set()
        self._execution_order: deque[str] = deque()
        order_listener = getattr(client, "add_order_listener", None)
        if bool(getattr(client, "supports_order_callbacks", False)) and callable(order_listener):
            order_listener(self.on_report)
        quote_listener = getattr(client, "add_quote_listener", None)
        if self.supports_quotes and callable(quote_listener):
            quote_listener(self.on_quote)
        execution_listener = getattr(client, "add_execution_listener", None)
        if bool(getattr(client, "supports_execution_callbacks", False)) and callable(
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return and clear deduplicated fills received since the last poll.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.poll_executions` · **Source:** [integrations/rithmic/live_adapter.py:563](../../../../integrations/rithmic/live_adapter.py#L563)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[Execution]).
  ```

**Observed usage:**

1. [test fixture: `test_callbacks_validate_account_and_instrument_and_dedupe_executions`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L206)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    adapter.on_execution(execution)
    adapter.on_execution(execution)
    adapter.on_report(report)
    adapter.on_quote(quote)
    assert adapter.poll_executions() == [execution]
    assert adapter.poll_reports() == [report]
    assert adapter.poll_quotes() == [quote]

    with pytest.raises(BrokerError):
        adapter.on_execution(replace(execution, scope=replace(scope, account_id="R-18")))
# … caller assertions omitted …
```

2. [test fixture: `test_bbo_callbacks_reach_the_synchronous_adapter_with_exact_ticks`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L284)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                "source_ssboe": 1700000000,
                "source_usecs": 3,
                "source_nsecs": 0,
            }
        )
        execution = adapter.poll_executions()[0]
        assert (execution.execution_id, execution.client_order_id, execution.price_ticks) == (
            "fill-1",
            "client-1",
            72002,
        )
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return and clear quotes received since the last poll.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.poll_quotes` · **Source:** [integrations/rithmic/live_adapter.py:547](../../../../integrations/rithmic/live_adapter.py#L547)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[MarketQuote]).
  ```

**Observed usage:**

1. [test fixture: `test_callbacks_validate_account_and_instrument_and_dedupe_executions`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L208)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter.on_execution(execution)
    adapter.on_report(report)
    adapter.on_quote(quote)
    assert adapter.poll_executions() == [execution]
    assert adapter.poll_reports() == [report]
    assert adapter.poll_quotes() == [quote]

    with pytest.raises(BrokerError):
        adapter.on_execution(replace(execution, scope=replace(scope, account_id="R-18")))
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
# … caller assertions omitted …
```

2. [test fixture: `test_bbo_callbacks_reach_the_synchronous_adapter_with_exact_ticks`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L251)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                "bid_price": 18000.5,
                "ssboe": 1700000000,
                "usecs": 1,
            }
        )
        assert adapter.poll_quotes() == []
        await callback(
            {
                "data_type": SimpleNamespace(name="BBO"),
                "symbol": "NQZ6",
                "exchange": "CME",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return and clear order reports received since the last poll.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.poll_reports` · **Source:** [integrations/rithmic/live_adapter.py:555](../../../../integrations/rithmic/live_adapter.py#L555)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[BrokerOrderReport]).
  ```

**Observed usage:**

1. [test fixture: `test_callbacks_validate_account_and_instrument_and_dedupe_executions`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L207)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter.on_execution(execution)
    adapter.on_execution(execution)
    adapter.on_report(report)
    adapter.on_quote(quote)
    assert adapter.poll_executions() == [execution]
    assert adapter.poll_reports() == [report]
    assert adapter.poll_quotes() == [quote]

    with pytest.raises(BrokerError):
        adapter.on_execution(replace(execution, scope=replace(scope, account_id="R-18")))
    adapter.on_reconnect()
# … caller assertions omitted …
```

2. [test fixture: `test_exchange_reject_callback_reports_reason_through_live_adapter`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L587)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "user_tag": "client-1",
            "text": "risk rejected",
            "sequence_number": "12",
        }
    )
    reports = adapter.poll_reports()
    assert len(reports) == 1
    assert reports[0].status == "rejected"
    assert reports[0].reason == "risk rejected"
    await client.close()
    loop.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return a validated complete position snapshot for the configured account.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.positions` · **Source:** [integrations/rithmic/live_adapter.py:571](../../../../integrations/rithmic/live_adapter.py#L571)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[PositionSnapshot]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicAdapter(...)
result = instance.positions()
```

**Lifecycle context:** This callable participates in `RithmicAdapter`: Implement the synchronous live broker contract over an injected Rithmic client. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.from_profile`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.instruments_from_profile`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.submit`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.cancel`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_disconnect`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_reconnect`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_report`, {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.on_execution`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return complete exact-window evidence and enable entry only after verification.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.reconciliation_snapshot` · **Source:** [integrations/rithmic/live_adapter.py:614](../../../../integrations/rithmic/live_adapter.py#L614)

**Inputs and outputs:**

- **Args:**

  ```text
  history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
  as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.
  ```

- **Returns:**

  ```text
  Result value (BrokerSnapshot).
  ```

**Observed usage:**

1. [test fixture: `test_submit_maps_account_symbol_quantity_and_tick_price`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L113)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_submit_maps_account_symbol_quantity_and_tick_price(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    client.snapshot = _complete_snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

    assert adapter.submit(intent) == "basket-1"
    assert client.submissions == [
        ("R-17", "client-1", "NQM6", "CME", Side.BUY, 6, OrderKind.LIMIT, Decimal("5000.25"))
    ]
```

2. [test fixture: `test_submission_stays_disabled_until_exact_complete_snapshot`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L186)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_submission_stays_disabled_until_exact_complete_snapshot(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    client.snapshot = replace(_complete_snapshot(scope), execution_final_through_ns=199)
    with pytest.raises(BrokerError, match="incomplete"):
        adapter.reconciliation_snapshot(100, 200)
    client.snapshot = _complete_snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    assert adapter.submit(intent) == "basket-1"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicAdapter.submit`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Submit one mapped market or limit order after complete reconciliation.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicAdapter.submit` · **Source:** [integrations/rithmic/live_adapter.py:339](../../../../integrations/rithmic/live_adapter.py#L339)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Account-scoped runtime intent whose symbol is a provider contract.
  ```

- **Returns:**

  ```text
  Rithmic basket identifier; acknowledgement does not prove a fill.
  ```

- **Raises:**

  ```text
  BrokerError: If scope, instrument, order semantics, or transport is invalid.
  ```

**Observed usage:**

1. [test fixture: `test_submit_maps_account_symbol_quantity_and_tick_price`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L116)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_submit_maps_account_symbol_quantity_and_tick_price(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    adapter, client, scope = _adapter(running_loop)
    client.snapshot = _complete_snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

    assert adapter.submit(intent) == "basket-1"
    assert client.submissions == [
        ("R-17", "client-1", "NQM6", "CME", Side.BUY, 6, OrderKind.LIMIT, Decimal("5000.25"))
    ]
```

2. [test fixture: `test_submit_rejects_wrong_scope_symbol_and_unsupported_semantics_before_send`](../../../../tests/unit/integrations/rithmic/test_rithmic_adapter.py#L172)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    wrong_account = replace(wrong_intent, symbol="NQM6", scope=wrong_scope)
    protected = replace(wrong_intent, protective=True)

    for intent in (wrong_intent, wrong_account, protected):
        with pytest.raises(BrokerError):
            adapter.submit(intent)
    assert client.submissions == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return normalized account values for the exact account.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicClient.account_snapshot` · **Source:** [integrations/rithmic/live_adapter.py:88](../../../../integrations/rithmic/live_adapter.py#L88)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Explicit account selected by the broker profile.
  ```

- **Returns:**

  ```text
  Current balance and equity values.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicClient(...)
result = await instance.account_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `RithmicClient`: Normalized async binding for the Rithmic Order, PnL, and market-data plants. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicClient.submit_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.cancel_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Request cancellation of one Rithmic basket.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicClient.cancel_order` · **Source:** [integrations/rithmic/live_adapter.py:68](../../../../integrations/rithmic/live_adapter.py#L68)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Explicit account selected by the broker profile.
  broker_order_id: Rithmic basket identifier previously returned by submit.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicClient(...)
result = await instance.cancel_order(account_id=..., broker_order_id=...)
```

**Lifecycle context:** This callable participates in `RithmicClient`: Normalized async binding for the Rithmic Order, PnL, and market-data plants. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicClient.submit_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.cancel_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Close provider plant sessions and stop callback delivery.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicClient.close` · **Source:** [integrations/rithmic/live_adapter.py:114](../../../../integrations/rithmic/live_adapter.py#L114)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicClient(...)
result = await instance.close()
```

**Lifecycle context:** This callable participates in `RithmicClient`: Normalized async binding for the Rithmic Order, PnL, and market-data plants. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicClient.submit_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.cancel_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return normalized positions for the exact account.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicClient.positions_snapshot` · **Source:** [integrations/rithmic/live_adapter.py:77](../../../../integrations/rithmic/live_adapter.py#L77)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Explicit account selected by the broker profile.
  ```

- **Returns:**

  ```text
  Current positions from the Rithmic PnL plant.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicClient(...)
result = await instance.positions_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `RithmicClient`: Normalized async binding for the Rithmic Order, PnL, and market-data plants. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicClient.submit_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.cancel_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Return provider-confirmed orders, executions, positions, and account coverage.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicClient.reconciliation_snapshot` · **Source:** [integrations/rithmic/live_adapter.py:99](../../../../integrations/rithmic/live_adapter.py#L99)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Explicit account selected by the broker profile.
  history_from_ns: Inclusive start of the required execution history.
  as_of_ns: Requested snapshot cutoff.
  ```

- **Returns:**

  ```text
  Complete normalized evidence for the exact requested interval.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicClient(...)
result = await instance.reconciliation_snapshot(account_id=..., history_from_ns=..., as_of_ns=...)
```

**Lifecycle context:** This callable participates in `RithmicClient`: Normalized async binding for the Rithmic Order, PnL, and market-data plants. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicClient.submit_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.cancel_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicClient.submit_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.live_adapter`

**Purpose:** Submit one exact Rithmic account order and return its basket identifier.

**Exact API:** {py:obj}`integrations.rithmic.live_adapter.RithmicClient.submit_order` · **Source:** [integrations/rithmic/live_adapter.py:40](../../../../integrations/rithmic/live_adapter.py#L40)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Explicit account selected by the broker profile.
  client_order_id: Stable local idempotency key sent as Rithmic ``user_tag``.
  symbol: Exact Rithmic contract symbol.
  exchange: Explicit exchange used to resolve the Rithmic trade route.
  side: Buy or sell direction.
  quantity: Positive provider contract count.
  order_type: Supported market or limit order type.
  limit_price: Exact decimal price for a limit order, otherwise ``None``.
  ```

- **Returns:**

  ```text
  Rithmic basket identifier. It is an acknowledgement, not evidence of a fill.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = RithmicClient(...)
result = await instance.submit_order(account_id=..., client_order_id=..., symbol=..., exchange=..., side=..., quantity=..., order_type=..., limit_price=...)
```

**Lifecycle context:** This callable participates in `RithmicClient`: Normalized async binding for the Rithmic Order, PnL, and market-data plants. Related public lifecycle methods: {py:obj}`integrations.rithmic.live_adapter.RithmicClient.submit_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.cancel_order`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.live_adapter.RithmicClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
