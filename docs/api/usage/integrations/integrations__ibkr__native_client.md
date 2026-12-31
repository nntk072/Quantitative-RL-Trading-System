# Integrations · `ibkr.native_client`

This page contains 9 public callable records owned by `integrations.ibkr.native_client`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `IbAsyncNativeClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Normalize ib_async callbacks and methods for the shared IBKR adapter.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient` · **Source:** [integrations/ibkr/native_client.py:33](../../../../integrations/ibkr/native_client.py#L33)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbAsyncNativeClient(ib=..., profile=..., sdk_module=..., clock_ns=...)
```

**Lifecycle context:** Normalize ib_async callbacks and methods for the shared IBKR adapter.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Read exact-account cash and net liquidation in the configured currency.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot` · **Source:** [integrations/ibkr/native_client.py:314](../../../../integrations/ibkr/native_client.py#L314)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (AccountSnapshot).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbAsyncNativeClient(...)
result = await instance.account_snapshot()
```

**Lifecycle context:** This callable participates in `IbAsyncNativeClient`: Normalize ib_async callbacks and methods for the shared IBKR adapter. Related public lifecycle methods: {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Request cancellation of an order returned by this exact client.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order` · **Source:** [integrations/ibkr/native_client.py:261](../../../../integrations/ibkr/native_client.py#L261)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Broker-assigned order identifier.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbAsyncNativeClient(...)
result = await instance.cancel_order(broker_order_id=...)
```

**Lifecycle context:** This callable participates in `IbAsyncNativeClient`: Normalize ib_async callbacks and methods for the shared IBKR adapter. Related public lifecycle methods: {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Stop data delivery and disconnect the owned TWS/Gateway client.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close` · **Source:** [integrations/ibkr/native_client.py:355](../../../../integrations/ibkr/native_client.py#L355)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbAsyncNativeClient(...)
result = await instance.close()
```

**Lifecycle context:** This callable participates in `IbAsyncNativeClient`: Normalize ib_async callbacks and methods for the shared IBKR adapter. Related public lifecycle methods: {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.connect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Connect through the pinned SDK and verify the configured account exactly.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect` · **Source:** [integrations/ibkr/native_client.py:95](../../../../integrations/ibkr/native_client.py#L95)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Enabled IBKR profile with verified entitlement evidence.
  ib_factory: Test seam for an SDK IB constructor.
  sdk_module: Test seam for SDK value constructors and startup options.
  clock_ns: Injected UTC nanosecond clock.
  ```

- **Returns:**

  ```text
  A connected client scoped to the profile account and contracts.
  ```

- **Raises:**

  ```text
  BrokerError: If the SDK, connection, account, or provider route is unavailable.
  ```

**Observed usage:**

1. [test fixture: `test_connect_uses_exact_account_and_contract_route`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L168)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_connect_uses_exact_account_and_contract_route() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])

    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )

    assert ib.connect_args == ("127.0.0.1", 7497)
    assert ib.connect_kwargs["clientId"] == 7
    assert ib.connect_kwargs["account"] == profile.scope.account_id
# … caller assertions omitted …
```

2. [test fixture: `test_connect_disconnects_when_exact_account_is_unavailable`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L187)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_connect_disconnects_when_exact_account_is_unavailable() -> None:
    ib = FakeIb(["DU999"])

    with pytest.raises(BrokerError, match="exact configured account"):
        asyncio.run(
            IbAsyncNativeClient.connect(_profile(), ib_factory=lambda: ib, sdk_module=FakeSdk)
        )

    assert ib.disconnect_count == 1
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Read exact-account positions and fail on unknown active contracts.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot` · **Source:** [integrations/ibkr/native_client.py:277](../../../../integrations/ibkr/native_client.py#L277)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[PositionSnapshot]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbAsyncNativeClient(...)
result = await instance.positions_snapshot()
```

**Lifecycle context:** This callable participates in `IbAsyncNativeClient`: Normalize ib_async callbacks and methods for the shared IBKR adapter. Related public lifecycle methods: {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Refuse to invent an execution-finality watermark IBKR does not attest.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot` · **Source:** [integrations/ibkr/native_client.py:339](../../../../integrations/ibkr/native_client.py#L339)

**Inputs and outputs:**

- **Args:**

  ```text
  scope: Bound venue and account scope.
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
instance = IbAsyncNativeClient(...)
result = await instance.reconciliation_snapshot(scope=..., history_from_ns=..., as_of_ns=...)
```

**Lifecycle context:** This callable participates in `IbAsyncNativeClient`: Normalize ib_async callbacks and methods for the shared IBKR adapter. Related public lifecycle methods: {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.set_event_handlers`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Set normalized callback targets owned by the synchronous adapter.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers` · **Source:** [integrations/ibkr/native_client.py:174](../../../../integrations/ibkr/native_client.py#L174)

**Inputs and outputs:**

- **Args:**

  ```text
  on_quote: Value for ``on_quote`` (Callable[[MarketQuote], None]).
  on_report: Value for ``on_report`` (Callable[[BrokerOrderReport], None]).
  on_execution: Value for ``on_execution`` (Callable[[Execution], None]).
  on_disconnect: Value for ``on_disconnect`` (Callable[[], None]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbAsyncNativeClient(...)
result = instance.set_event_handlers(on_quote=..., on_report=..., on_execution=..., on_disconnect=...)
```

**Lifecycle context:** This callable participates in `IbAsyncNativeClient`: Normalize ib_async callbacks and methods for the shared IBKR adapter. Related public lifecycle methods: {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbAsyncNativeClient.submit_intent`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.native_client`

**Purpose:** Submit one exact-account market or limit order and return its IB order ID.

**Exact API:** {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent` · **Source:** [integrations/ibkr/native_client.py:197](../../../../integrations/ibkr/native_client.py#L197)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Normalized order submission intent.
  ```

- **Returns:**

  ```text
  Result value (str).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbAsyncNativeClient(...)
result = await instance.submit_intent(intent=...)
```

**Lifecycle context:** This callable participates in `IbAsyncNativeClient`: Normalize ib_async callbacks and methods for the shared IBKR adapter. Related public lifecycle methods: {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.connect`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.set_event_handlers`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.submit_intent`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.cancel_order`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.positions_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.account_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.native_client.IbAsyncNativeClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
