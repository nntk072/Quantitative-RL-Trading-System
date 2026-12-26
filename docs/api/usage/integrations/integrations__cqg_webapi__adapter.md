# Integrations · `cqg_webapi.adapter`

This page contains 26 public callable records owned by `integrations.cqg_webapi.adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CQGInstrument`

**Kind:** class · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Bind one CQG contract ID to project symbol, price tick, and lot units.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGInstrument` · **Source:** [integrations/cqg_webapi/adapter.py:136](../../../../integrations/cqg_webapi/adapter.py#L136)

**Observed usage:**

1. [test fixture: `test_submission_uses_exact_account_contract_units_and_price_scale`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L121)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    client = FakeCQGClient()
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 2),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.SELL, OrderKind.LIMIT, 3, 19999, 10, scope=scope)

# … caller assertions omitted …
```

2. [test fixture: `test_submission_requires_cqg_reconciliation_and_exact_account`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L142)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    client = FakeCQGClient()
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    with pytest.raises(BrokerError):
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter`

**Kind:** class · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Enforce CQG account and instrument identity over an injected WebAPI client.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter` · **Source:** [integrations/cqg_webapi/adapter.py:161](../../../../integrations/cqg_webapi/adapter.py#L161)

**Observed usage:**

1. [test fixture: `test_submission_uses_exact_account_contract_units_and_price_scale`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L117)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_submission_uses_exact_account_contract_units_and_price_scale(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("cqg_webapi", "42")
    client = FakeCQGClient()
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 2),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.SELL, OrderKind.LIMIT, 3, 19999, 10, scope=scope)

    assert adapter.submit(intent) == "cqg-order-1"
# … caller assertions omitted …
```

2. [test fixture: `test_submission_requires_cqg_reconciliation_and_exact_account`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L138)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_submission_requires_cqg_reconciliation_and_exact_account(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("cqg_webapi", "42")
    client = FakeCQGClient()
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    with pytest.raises(BrokerError):
        adapter.submit(replace(intent, scope=replace(scope, account_id="43")))
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Injected protobuf/WebSocket binding with account-scoped normalized events.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient` · **Source:** [integrations/cqg_webapi/adapter.py:31](../../../../integrations/cqg_webapi/adapter.py#L31)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIClient(...)
```

**Lifecycle context:** Injected protobuf/WebSocket binding with account-scoped normalized events.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.account`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return current account values for the exact CQG account ID.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.account` · **Source:** [integrations/cqg_webapi/adapter.py:549](../../../../integrations/cqg_webapi/adapter.py#L549)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (AccountSnapshot).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.account()
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.cancel`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Cancel one exact account-scoped CQG order identity.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel` · **Source:** [integrations/cqg_webapi/adapter.py:392](../../../../integrations/cqg_webapi/adapter.py#L392)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Broker-assigned order identifier.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.cancel(broker_order_id=...)
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Close the CQG WebSocket client and permanently reject further operations.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.close` · **Source:** [integrations/cqg_webapi/adapter.py:616](../../../../integrations/cqg_webapi/adapter.py#L616)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.close()
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Bind a CQG client to the exact account and contract IDs in a profile.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile` · **Source:** [integrations/cqg_webapi/adapter.py:245](../../../../integrations/cqg_webapi/adapter.py#L245)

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
  Result value (CQGWebAPIAdapter).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_bind_profiles_without_guessing_provider_routes`](../../../../tests/unit/live/test_provider_profiles.py#L574)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        assert isinstance(
            RithmicAdapter.from_profile(cast(RithmicClient, object()), loop, rithmic_profile),
            RithmicAdapter,
        )
        assert isinstance(
            CQGWebAPIAdapter.from_profile(cast(CQGWebAPIClient, object()), loop, cqg_profile),
            CQGWebAPIAdapter,
        )
        assert isinstance(
            TradovateAdapter.from_profile(cast(TradovateClient, object()), loop, tradovate_profile),
            TradovateAdapter,
# … caller assertions omitted …
```

2. [production caller: `build`](../../../../integrations/provider_factories.py#L285)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                                raise

                        return connect_sync_socket()

                    client = _submit(provider_loop, connect_cqg, timeout)
                    return CQGWebAPIAdapter.from_profile(
                        client, provider_loop, profile, timeout=timeout
                    )
                raise ValueError("unknown provider key")
            except Exception:
                if client is not None:
                    if provider == ProviderKind.MT5_TERMINAL:
                        shutdown = getattr(client, "shutdown", None)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.heartbeat_ns`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return the local receive time of the latest CQG client message.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.heartbeat_ns` · **Source:** [integrations/cqg_webapi/adapter.py:608](../../../../integrations/cqg_webapi/adapter.py#L608)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (int).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.heartbeat_ns()
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.instruments_from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Build exact CQG contract IDs and units from a validated profile.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile` · **Source:** [integrations/cqg_webapi/adapter.py:279](../../../../integrations/cqg_webapi/adapter.py#L279)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated account and provider profile.
  ```

- **Returns:**

  ```text
  Result value (tuple[CQGInstrument, ...]).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_build_unit_routes_from_profile_identity`](../../../../tests/unit/live/test_provider_profiles.py#L530)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )

    assert RithmicAdapter.instruments_from_profile(rithmic_profile) == (
        RithmicInstrument("ESM7", "CME", Decimal("0.25"), 1),
    )
    assert CQGWebAPIAdapter.instruments_from_profile(cqg_profile) == (
        CQGInstrument("ESM7", 7912, Decimal("0.25"), 1),
    )
    assert TradovateAdapter.instruments_from_profile(tradovate_profile) == (
        TradovateInstrument("ESM7", Decimal("0.25"), Decimal("1"), 6179201),
    )
# … caller assertions omitted …
```

2. [production caller: `from_profile`](../../../../integrations/cqg_webapi/adapter.py#L272)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def from_profile(
    cls,
    client: CQGWebAPIClient,
    loop: asyncio.AbstractEventLoop,
    profile: BrokerProfile,
    *,
    timeout: float = 10.0,
    clock_ns: Callable[[], int] = time.time_ns,
    max_pending: int = 4096,
) -> CQGWebAPIAdapter:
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

## `CQGWebAPIAdapter.on_disconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Require a complete reconciliation after WebSocket loss.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect` · **Source:** [integrations/cqg_webapi/adapter.py:402](../../../../integrations/cqg_webapi/adapter.py#L402)

**Observed usage:**

1. [production caller: `submit`](../../../../integrations/cqg_webapi/adapter.py#L388)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        except BrokerError:
            with self._lock:
                self._reconciled = False
            raise
        if not isinstance(order_id, str) or not order_id.strip():
            self.on_disconnect()
            raise BrokerError("CQG did not resolve an order identity for the request")
        return order_id
```

2. [production caller: `_validate_rows`](../../../../integrations/cqg_webapi/adapter.py#L438)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if not isinstance(rows, list) or any(not isinstance(row, row_type) for row in rows):
            raise BrokerError("CQG client returned malformed normalized event rows")
        for row in rows:
            if account_scoped and getattr(row, "scope", None) != self._scope:
                self.on_disconnect()
                raise BrokerError("CQG event account scope does not match configured account")
            if symbol_field and getattr(row, "symbol", None) not in self._instruments:
                self.on_disconnect()
                raise BrokerError("CQG event symbol is not configured")
            if isinstance(row, MarketQuote) and (
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.on_reconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Restore transport availability but keep entry disabled until snapshot completion.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect` · **Source:** [integrations/cqg_webapi/adapter.py:408](../../../../integrations/cqg_webapi/adapter.py#L408)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.on_reconnect()
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return account-scoped CQG fills after bounded duplicate suppression.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_executions` · **Source:** [integrations/cqg_webapi/adapter.py:517](../../../../integrations/cqg_webapi/adapter.py#L517)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[Execution]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.poll_executions()
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return normalized market data for configured CQG contracts.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes` · **Source:** [integrations/cqg_webapi/adapter.py:497](../../../../integrations/cqg_webapi/adapter.py#L497)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[MarketQuote]).
  ```

**Observed usage:**

1. [test fixture: `test_quote_stream_rows_are_symbol_checked_without_account_field`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L222)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_quote_stream_rows_are_symbol_checked_without_account_field(
    running_loop: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("cqg_webapi", "42")
    client = FakeCQGClient()
    client.quote_rows = [MarketQuote("NQM6", 20000, 20001, 20, 21, 1)]
    adapter = CQGWebAPIAdapter(
        client,
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )

    assert adapter.poll_quotes() == client.quote_rows
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return CQG order reports after exact-account validation.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports` · **Source:** [integrations/cqg_webapi/adapter.py:507](../../../../integrations/cqg_webapi/adapter.py#L507)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[BrokerOrderReport]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.poll_reports()
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return CQG position rows with exact account and symbol identity.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.positions` · **Source:** [integrations/cqg_webapi/adapter.py:536](../../../../integrations/cqg_webapi/adapter.py#L536)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[PositionSnapshot]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIAdapter(...)
result = instance.positions()
```

**Lifecycle context:** This callable participates in `CQGWebAPIAdapter`: Enforce CQG account and instrument identity over an injected WebAPI client. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.instruments_from_profile`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.cancel`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_disconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.on_reconnect`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.poll_reports`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Accept only complete order, execution, account, and position evidence.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.reconciliation_snapshot` · **Source:** [integrations/cqg_webapi/adapter.py:569](../../../../integrations/cqg_webapi/adapter.py#L569)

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

1. [test fixture: `test_submission_uses_exact_account_contract_units_and_price_scale`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L124)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        running_loop,
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 2),),
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.SELL, OrderKind.LIMIT, 3, 19999, 10, scope=scope)

    assert adapter.submit(intent) == "cqg-order-1"
    assert client.requests == [
        (42, 7912, "client-1", Side.SELL, 6, OrderKind.LIMIT, Decimal("4999.75"))
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIAdapter.submit`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Submit one exact-account market or limit order after reconciliation.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIAdapter.submit` · **Source:** [integrations/cqg_webapi/adapter.py:344](../../../../integrations/cqg_webapi/adapter.py#L344)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Normalized order submission intent.
  ```

- **Returns:**

  ```text
  Result value (str).
  ```

**Observed usage:**

1. [test fixture: `test_submission_uses_exact_account_contract_units_and_price_scale`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L127)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    client.snapshot = _snapshot(scope)
    adapter.reconciliation_snapshot(100, 200)
    intent = OrderIntent("client-1", "NQM6", Side.SELL, OrderKind.LIMIT, 3, 19999, 10, scope=scope)

    assert adapter.submit(intent) == "cqg-order-1"
    assert client.requests == [
        (42, 7912, "client-1", Side.SELL, 6, OrderKind.LIMIT, Decimal("4999.75"))
    ]
```

2. [test fixture: `test_submission_requires_cqg_reconciliation_and_exact_account`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_adapter.py#L146)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        scope,
        (CQGInstrument("NQM6", 7912, Decimal("0.25"), 1),),
    )
    intent = OrderIntent("client-1", "NQM6", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    with pytest.raises(BrokerError, match="reconciled"):
        adapter.submit(intent)
    with pytest.raises(BrokerError):
        adapter.submit(replace(intent, scope=replace(scope, account_id="43")))
    assert client.requests == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return current CQG account summary for one exact account ID.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot` · **Source:** [integrations/cqg_webapi/adapter.py:104](../../../../integrations/cqg_webapi/adapter.py#L104)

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
instance = CQGWebAPIClient(...)
result = await instance.account_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Send one CQG CancelOrder request for the specified account and chain order.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order` · **Source:** [integrations/cqg_webapi/adapter.py:60](../../../../integrations/cqg_webapi/adapter.py#L60)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  broker_order_id: Broker-assigned order identifier.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIClient(...)
result = await instance.cancel_order(account_id=..., broker_order_id=...)
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Close the WebSocket and stop CQG stream delivery.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.close` · **Source:** [integrations/cqg_webapi/adapter.py:130](../../../../integrations/cqg_webapi/adapter.py#L130)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIClient(...)
result = await instance.close()
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return normalized CQG trade records from order status updates.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions` · **Source:** [integrations/cqg_webapi/adapter.py:85](../../../../integrations/cqg_webapi/adapter.py#L85)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[Execution]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIClient(...)
result = await instance.poll_executions()
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return normalized quote events from the CQG market-data subscription.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes` · **Source:** [integrations/cqg_webapi/adapter.py:69](../../../../integrations/cqg_webapi/adapter.py#L69)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[MarketQuote]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIClient(...)
result = await instance.poll_quotes()
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return normalized CQG order status events from TradeSubscription.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports` · **Source:** [integrations/cqg_webapi/adapter.py:77](../../../../integrations/cqg_webapi/adapter.py#L77)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[BrokerOrderReport]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIClient(...)
result = await instance.poll_reports()
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return current CQG positions for one exact account ID.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot` · **Source:** [integrations/cqg_webapi/adapter.py:93](../../../../integrations/cqg_webapi/adapter.py#L93)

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
instance = CQGWebAPIClient(...)
result = await instance.positions_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Return explicitly complete CQG orders, trades, positions, and account evidence.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot` · **Source:** [integrations/cqg_webapi/adapter.py:115](../../../../integrations/cqg_webapi/adapter.py#L115)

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
instance = CQGWebAPIClient(...)
result = await instance.reconciliation_snapshot(account_id=..., history_from_ns=..., as_of_ns=...)
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebAPIClient.submit_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.adapter`

**Purpose:** Send one subscribed CQG OrderRequest and resolve its OrderStatus identity.

**Exact API:** {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order` · **Source:** [integrations/cqg_webapi/adapter.py:34](../../../../integrations/cqg_webapi/adapter.py#L34)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Exact authorized CQG trading account ID.
  contract_id: CQG server contract ID from the configured instrument map.
  client_order_id: Stable local identity bound to the CQG client order ID.
  side: Buy or sell direction.
  quantity: Positive provider contract count.
  order_type: Market or limit order type.
  limit_price: Exact decimal limit price, or ``None`` for market.
  ```

- **Returns:**

  ```text
  CQG chain order identity after matching the request to a provider response.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebAPIClient(...)
result = await instance.submit_order(account_id=..., contract_id=..., client_order_id=..., side=..., quantity=..., order_type=..., limit_price=...)
```

**Lifecycle context:** This callable participates in `CQGWebAPIClient`: Injected protobuf/WebSocket binding with account-scoped normalized events. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.submit_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.cancel_order`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_reports`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.poll_executions`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.positions_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.account_snapshot`, {py:obj}`integrations.cqg_webapi.adapter.CQGWebAPIClient.reconciliation_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
