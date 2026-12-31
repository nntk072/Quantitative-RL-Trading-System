# Integrations · `tradovate.adapter`

This page contains 27 public callable records owned by `integrations.tradovate.adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TradovateAdapter`

**Kind:** class · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Enforce Tradovate account semantics over an injected async API client.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter` · **Source:** [integrations/tradovate/adapter.py:147](../../../../integrations/tradovate/adapter.py#L147)

**Observed usage:**

1. [test fixture: `test_order_payload_uses_exact_account_provider_units_and_automated_flag`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L110)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_order_payload_uses_exact_account_provider_units_and_automated_flag(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("tradovate", "42")
    client = FakeTradovateClient()
    adapter = TradovateAdapter(
        client,
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

    assert adapter.submit(intent) == "812"
# … caller assertions omitted …
```

2. [test fixture: `test_adapter_respects_native_client_reconciliation_capabilities`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L144)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
) -> None:
    client = FakeTradovateClient()
    client.supports_reconciliation = False
    client.supports_execution_finality = False
    client.supports_quotes = False
    adapter = TradovateAdapter(
        client,
        running_loop,
        BrokerScope("tradovate", "42"),
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
    )
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supports_quotes is False
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Injected async REST/WebSocket client with normalized stream and snapshot reads.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient` · **Source:** [integrations/tradovate/adapter.py:31](../../../../integrations/tradovate/adapter.py#L31)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
```

**Lifecycle context:** Injected async REST/WebSocket client with normalized stream and snapshot reads.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateInstrument`

**Kind:** class · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Bind one Tradovate contract to exact project price and lot units.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateInstrument` · **Source:** [integrations/tradovate/adapter.py:121](../../../../integrations/tradovate/adapter.py#L121)

**Observed usage:**

1. [test fixture: `test_order_payload_uses_exact_account_provider_units_and_automated_flag`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L115)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter = TradovateAdapter(
        client,
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

# … caller assertions omitted …
```

2. [test fixture: `test_adapter_respects_native_client_reconciliation_capabilities`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L149)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter = TradovateAdapter(
        client,
        running_loop,
        BrokerScope("tradovate", "42"),
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
    )
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
    assert adapter.supports_quotes is False
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.account`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return account values for the exact numeric Tradovate entity ID.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account` · **Source:** [integrations/tradovate/adapter.py:586](../../../../integrations/tradovate/adapter.py#L586)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (AccountSnapshot).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateAdapter(...)
result = instance.account()
```

**Lifecycle context:** This callable participates in `TradovateAdapter`: Enforce Tradovate account semantics over an injected async API client. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateAdapter.from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account_spec_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.instruments_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.submit`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.cancel`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_disconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_reconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_quotes`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.account_spec_from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Require the exact Tradovate account owner name from provider settings.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account_spec_from_profile` · **Source:** [integrations/tradovate/adapter.py:272](../../../../integrations/tradovate/adapter.py#L272)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated account and provider profile.
  ```

- **Returns:**

  ```text
  Result value (str).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_build_unit_routes_from_profile_identity`](../../../../tests/unit/live/test_provider_profiles.py#L536)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        CQGInstrument("ESM7", 7912, Decimal("0.25"), 1),
    )
    assert TradovateAdapter.instruments_from_profile(tradovate_profile) == (
        TradovateInstrument("ESM7", Decimal("0.25"), Decimal("1"), 6179201),
    )
    assert TradovateAdapter.account_spec_from_profile(tradovate_profile) == "trader-x"
    with pytest.raises(ValueError, match="account_spec"):
        TradovateAdapter.account_spec_from_profile(replace(tradovate_profile, provider_settings=()))
    assert IbkrAdapter.mappings_from_profile(base) == (
        IbkrMapping(base.scope, Decimal("0.25"), "ESM7", 1, 6179201, "CME"),
    )
```

2. [production caller: `from_profile`](../../../../integrations/tradovate/adapter.py#L264)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def from_profile(
    cls,
    client: TradovateClient,
    loop: asyncio.AbstractEventLoop,
    profile: BrokerProfile,
    *,
    timeout: float = 10.0,
    clock_ns: Callable[[], int] = time.time_ns,
    max_pending: int = 4096,
) -> TradovateAdapter:
    return cls(
        client,
        loop,
        profile.scope,
        cls.account_spec_from_profile(profile),
        cls.instruments_from_profile(profile),
        timeout=timeout,
        clock_ns=clock_ns,
        max_pending=max_pending,
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.cancel`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Cancel one exact numeric Tradovate order ID under the configured account.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.cancel` · **Source:** [integrations/tradovate/adapter.py:423](../../../../integrations/tradovate/adapter.py#L423)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Broker-assigned order identifier.
  ```

**Observed usage:**

1. [test fixture: `test_cancel_rejects_noncanonical_order_id`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L237)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_cancel_rejects_noncanonical_order_id(running_loop: asyncio.AbstractEventLoop) -> None:
    scope = BrokerScope("tradovate", "42")
    adapter = TradovateAdapter(
        FakeTradovateClient(),
        running_loop,
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("1")),),
    )
    with pytest.raises(BrokerError):
        adapter.cancel("08x")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Close the API client and reject all further broker operations.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.close` · **Source:** [integrations/tradovate/adapter.py:655](../../../../integrations/tradovate/adapter.py#L655)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateAdapter(...)
result = instance.close()
```

**Lifecycle context:** This callable participates in `TradovateAdapter`: Enforce Tradovate account semantics over an injected async API client. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateAdapter.from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account_spec_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.instruments_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.submit`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.cancel`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_disconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_reconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_quotes`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Bind a client to the exact account spec and instruments in a profile.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.from_profile` · **Source:** [integrations/tradovate/adapter.py:237](../../../../integrations/tradovate/adapter.py#L237)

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
  Result value (TradovateAdapter).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_bind_profiles_without_guessing_provider_routes`](../../../../tests/unit/live/test_provider_profiles.py#L578)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        assert isinstance(
            CQGWebAPIAdapter.from_profile(cast(CQGWebAPIClient, object()), loop, cqg_profile),
            CQGWebAPIAdapter,
        )
        assert isinstance(
            TradovateAdapter.from_profile(cast(TradovateClient, object()), loop, tradovate_profile),
            TradovateAdapter,
        )
    finally:
        loop.close()
```

2. [production caller: `build`](../../../../integrations/provider_factories.py#L213)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        )
                    )
                    client = _submit(
                        provider_loop, lambda: connector(profile, credentials), timeout
                    )
                    return TradovateAdapter.from_profile(
                        client, provider_loop, profile, timeout=timeout
                    )
                if provider == ProviderKind.CQG_WEBAPI:
                    from integrations.cqg_webapi.adapter import CQGWebAPIAdapter
                    from integrations.cqg_webapi.native_client import CQGNativeClient

                    def connect_cqg() -> Any:
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.heartbeat_ns`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return the local time of the most recently received Tradovate response/event.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.heartbeat_ns` · **Source:** [integrations/tradovate/adapter.py:647](../../../../integrations/tradovate/adapter.py#L647)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (int).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateAdapter(...)
result = instance.heartbeat_ns()
```

**Lifecycle context:** This callable participates in `TradovateAdapter`: Enforce Tradovate account semantics over an injected async API client. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateAdapter.from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account_spec_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.instruments_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.submit`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.cancel`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_disconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_reconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_quotes`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.instruments_from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Build exact Tradovate symbols and units from a validated profile.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.instruments_from_profile` · **Source:** [integrations/tradovate/adapter.py:289](../../../../integrations/tradovate/adapter.py#L289)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated account and provider profile.
  ```

- **Returns:**

  ```text
  Result value (tuple[TradovateInstrument, ...]).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_build_unit_routes_from_profile_identity`](../../../../tests/unit/live/test_provider_profiles.py#L533)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        RithmicInstrument("ESM7", "CME", Decimal("0.25"), 1),
    )
    assert CQGWebAPIAdapter.instruments_from_profile(cqg_profile) == (
        CQGInstrument("ESM7", 7912, Decimal("0.25"), 1),
    )
    assert TradovateAdapter.instruments_from_profile(tradovate_profile) == (
        TradovateInstrument("ESM7", Decimal("0.25"), Decimal("1"), 6179201),
    )
    assert TradovateAdapter.account_spec_from_profile(tradovate_profile) == "trader-x"
    with pytest.raises(ValueError, match="account_spec"):
        TradovateAdapter.account_spec_from_profile(replace(tradovate_profile, provider_settings=()))
# … caller assertions omitted …
```

2. [production caller: `from_profile`](../../../../integrations/tradovate/adapter.py#L265)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def from_profile(
    cls,
    client: TradovateClient,
    loop: asyncio.AbstractEventLoop,
    profile: BrokerProfile,
    *,
    timeout: float = 10.0,
    clock_ns: Callable[[], int] = time.time_ns,
    max_pending: int = 4096,
) -> TradovateAdapter:
    return cls(
        client,
        loop,
        profile.scope,
        cls.account_spec_from_profile(profile),
        cls.instruments_from_profile(profile),
        timeout=timeout,
        clock_ns=clock_ns,
        max_pending=max_pending,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.on_disconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Require a full reconciliation before entry after disconnect.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_disconnect` · **Source:** [integrations/tradovate/adapter.py:439](../../../../integrations/tradovate/adapter.py#L439)

**Observed usage:**

1. [test fixture: `test_reconnect_requires_a_complete_snapshot_before_submission`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L221)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    adapter.on_disconnect()
    adapter.on_reconnect()
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
```

2. [production caller: `submit`](../../../../integrations/tradovate/adapter.py#L414)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        except BrokerError:
            with self._lock:
                self._reconciled = False
            raise
        if not isinstance(response, Mapping):
            self.on_disconnect()
            raise BrokerError("Tradovate placeorder returned a malformed response")
        error_text = response.get("errorText")
        order_id = response.get("orderId")
        if error_text is not None or type(order_id) is not int or order_id <= 0:
            self.on_disconnect()
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.on_reconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Restore transport availability while keeping entry disabled pending reconciliation.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_reconnect` · **Source:** [integrations/tradovate/adapter.py:445](../../../../integrations/tradovate/adapter.py#L445)

**Observed usage:**

1. [test fixture: `test_reconnect_requires_a_complete_snapshot_before_submission`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L222)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    adapter.on_disconnect()
    adapter.on_reconnect()
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
```

2. [test fixture: `test_quote_stream_rows_have_no_account_scope_but_require_exact_symbol`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L256)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("1")),),
    )

    assert adapter.poll_quotes() == client.quote_rows
    client.quote_rows = [MarketQuote("ESM6", 20000, 20001, 20, 21, 2)]
    adapter.on_reconnect()
    with pytest.raises(BrokerError, match="symbol"):
        adapter.poll_quotes()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return account-scoped execution events after bounded duplicate suppression.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_executions` · **Source:** [integrations/tradovate/adapter.py:554](../../../../integrations/tradovate/adapter.py#L554)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[Execution]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateAdapter(...)
result = instance.poll_executions()
```

**Lifecycle context:** This callable participates in `TradovateAdapter`: Enforce Tradovate account semantics over an injected async API client. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateAdapter.from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account_spec_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.instruments_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.submit`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.cancel`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_disconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_reconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_quotes`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return account-independent quotes only for configured Tradovate symbols.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_quotes` · **Source:** [integrations/tradovate/adapter.py:534](../../../../integrations/tradovate/adapter.py#L534)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[MarketQuote]).
  ```

**Observed usage:**

1. [test fixture: `test_quote_stream_rows_have_no_account_scope_but_require_exact_symbol`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L254)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("1")),),
    )

    assert adapter.poll_quotes() == client.quote_rows
    client.quote_rows = [MarketQuote("ESM6", 20000, 20001, 20, 21, 2)]
    adapter.on_reconnect()
    with pytest.raises(BrokerError, match="symbol"):
        adapter.poll_quotes()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return order events after exact-account validation.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_reports` · **Source:** [integrations/tradovate/adapter.py:544](../../../../integrations/tradovate/adapter.py#L544)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[BrokerOrderReport]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateAdapter(...)
result = instance.poll_reports()
```

**Lifecycle context:** This callable participates in `TradovateAdapter`: Enforce Tradovate account semantics over an injected async API client. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateAdapter.from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account_spec_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.instruments_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.submit`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.cancel`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_disconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_reconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_quotes`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return exact-account positions with no duplicate contract rows.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.positions` · **Source:** [integrations/tradovate/adapter.py:573](../../../../integrations/tradovate/adapter.py#L573)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[PositionSnapshot]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateAdapter(...)
result = instance.positions()
```

**Lifecycle context:** This callable participates in `TradovateAdapter`: Enforce Tradovate account semantics over an injected async API client. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateAdapter.from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.account_spec_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.instruments_from_profile`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.submit`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.cancel`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_disconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.on_reconnect`, {py:obj}`integrations.tradovate.adapter.TradovateAdapter.poll_quotes`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return complete exact-window evidence and enable entry only after verification.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.reconciliation_snapshot` · **Source:** [integrations/tradovate/adapter.py:606](../../../../integrations/tradovate/adapter.py#L606)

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

1. [test fixture: `test_order_payload_uses_exact_account_provider_units_and_automated_flag`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L118)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        scope,
        "trader-x",
        (TradovateInstrument("NQM6", Decimal("0.25"), Decimal("2")),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

    assert adapter.submit(intent) == "812"
    assert client.requests == [
        {
# … caller assertions omitted …
```

2. [test fixture: `test_reconnect_requires_a_complete_snapshot_before_submission`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L220)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    adapter.on_disconnect()
    adapter.on_reconnect()
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateAdapter.submit`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Build and send one supported automated Tradovate futures order.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateAdapter.submit` · **Source:** [integrations/tradovate/adapter.py:349](../../../../integrations/tradovate/adapter.py#L349)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Exact account and provider-symbol order intent.
  ```

- **Returns:**

  ```text
  Canonical string form of the positive Tradovate order entity ID.
  ```

- **Raises:**

  ```text
  BrokerError: If scope, units, semantics, response, or transport is invalid.
  ```

**Observed usage:**

1. [test fixture: `test_order_payload_uses_exact_account_provider_units_and_automated_flag`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L121)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.LIMIT, 3, 20001, 10, scope=scope)

    assert adapter.submit(intent) == "812"
    assert client.requests == [
        {
            "accountSpec": "trader-x",
            "accountId": 42,
            "action": "Buy",
# … caller assertions omitted …
```

2. [test fixture: `test_tradovate_adapter_rejects_mismatched_and_unsupported_intents`](../../../../tests/unit/integrations/tradovate/test_tradovate_adapter.py#L200)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    wrong_scope = replace(intent, scope=replace(scope, account_id="43"))
    protected = replace(intent, protective=True)

    for candidate in (wrong_scope, protected):
        with pytest.raises(BrokerError):
            adapter.submit(candidate)
    assert client.requests == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return current normalized cash and equity for one integer account ID.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot` · **Source:** [integrations/tradovate/adapter.py:89](../../../../integrations/tradovate/adapter.py#L89)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  ```

- **Returns:**

  ```text
  Result value (AccountSnapshot).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.account_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Call ``/order/cancelorder`` for one exact account and order identity.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order` · **Source:** [integrations/tradovate/adapter.py:45](../../../../integrations/tradovate/adapter.py#L45)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  order_id: Provider order identifier.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.cancel_order(account_id=..., order_id=...)
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Close REST and WebSocket resources and stop event delivery.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.close` · **Source:** [integrations/tradovate/adapter.py:115](../../../../integrations/tradovate/adapter.py#L115)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.close()
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.place_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Call ``/order/placeorder`` with an already validated provider request.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order` · **Source:** [integrations/tradovate/adapter.py:34](../../../../integrations/tradovate/adapter.py#L34)

**Inputs and outputs:**

- **Args:**

  ```text
  payload: Provider message payload.
  ```

- **Returns:**

  ```text
  Result value (Mapping[str, object]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.place_order(payload=...)
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return normalized execution reports from the subscribed stream.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions` · **Source:** [integrations/tradovate/adapter.py:70](../../../../integrations/tradovate/adapter.py#L70)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[Execution]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.poll_executions()
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return normalized quote events from the subscribed WebSocket stream.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes` · **Source:** [integrations/tradovate/adapter.py:54](../../../../integrations/tradovate/adapter.py#L54)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[MarketQuote]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.poll_quotes()
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return normalized order property events from the subscribed stream.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports` · **Source:** [integrations/tradovate/adapter.py:62](../../../../integrations/tradovate/adapter.py#L62)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[BrokerOrderReport]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.poll_reports()
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return current normalized positions for one integer account entity ID.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot` · **Source:** [integrations/tradovate/adapter.py:78](../../../../integrations/tradovate/adapter.py#L78)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  ```

- **Returns:**

  ```text
  Result value (list[PositionSnapshot]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.positions_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.adapter`

**Purpose:** Return explicitly complete orders, fills, positions, and account evidence.

**Exact API:** {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot` · **Source:** [integrations/tradovate/adapter.py:100](../../../../integrations/tradovate/adapter.py#L100)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
  as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.
  ```

- **Returns:**

  ```text
  Result value (BrokerSnapshot).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateClient(...)
result = await instance.reconciliation_snapshot(account_id=..., history_from_ns=..., as_of_ns=...)
```

**Lifecycle context:** This callable participates in `TradovateClient`: Injected async REST/WebSocket client with normalized stream and snapshot reads. Related public lifecycle methods: {py:obj}`integrations.tradovate.adapter.TradovateClient.place_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.cancel_order`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_quotes`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_reports`, {py:obj}`integrations.tradovate.adapter.TradovateClient.poll_executions`, {py:obj}`integrations.tradovate.adapter.TradovateClient.positions_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.account_snapshot`, {py:obj}`integrations.tradovate.adapter.TradovateClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
