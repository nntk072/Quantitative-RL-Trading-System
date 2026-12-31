# Integrations · `cqg_webapi.native_client`

This page contains 24 public callable records owned by `integrations.cqg_webapi.native_client`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `CQGNativeClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Normalize adapter operations over a CQG protobuf/WSS transport.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient` · **Source:** [integrations/cqg_webapi/native_client.py:427](../../../../integrations/cqg_webapi/native_client.py#L427)

**Observed usage:**

1. [test fixture: `test_unsupported_cancel_or_modify_outcome_fails_closed`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L137)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        symbol="NQ",
        provider_contract_id=7912,
        price_tick=Decimal("0.25"),
        provider_quantity_per_lot=Decimal("1"),
    )
    client = CQGNativeClient(FakeTransport(), 42, _pb(), instrument_routes=(route,))
    status = SimpleNamespace(
        account_id=42,
        transaction_statuses=[
            SimpleNamespace(
                status=transaction_status,
# … caller assertions omitted …
```

2. [test fixture: `test_fill_correction_transaction_requires_reconciliation`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L161)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        symbol="NQ",
        provider_contract_id=7912,
        price_tick=Decimal("0.25"),
        provider_quantity_per_lot=Decimal("1"),
    )
    client = CQGNativeClient(FakeTransport(), 42, _pb(), instrument_routes=(route,))
    status = SimpleNamespace(
        account_id=42,
        transaction_statuses=[SimpleNamespace(status=transaction_status, trans_id=1)],
    )

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGTransport`

**Kind:** class · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Generated-protobuf-aware transport supplied by deployment integration.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGTransport` · **Source:** [integrations/cqg_webapi/native_client.py:41](../../../../integrations/cqg_webapi/native_client.py#L41)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGTransport(...)
```

**Lifecycle context:** Generated-protobuf-aware transport supplied by deployment integration.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebSocketTransport`

**Kind:** class · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Concrete protobuf/WSS session with an exact account order subscription.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport` · **Source:** [integrations/cqg_webapi/native_client.py:77](../../../../integrations/cqg_webapi/native_client.py#L77)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebSocketTransport(generated_module=..., socket=..., account_id=..., contract_ids=..., timeout=...)
```

**Lifecycle context:** Concrete protobuf/WSS session with an exact account order subscription.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Return a normalized account snapshot for the configured account.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.account_snapshot` · **Source:** [integrations/cqg_webapi/native_client.py:1134](../../../../integrations/cqg_webapi/native_client.py#L1134)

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
instance = CQGNativeClient(...)
result = await instance.account_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `CQGNativeClient`: Normalize adapter operations over a CQG protobuf/WSS transport. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.from_sdk`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.connect_profile`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.submit_order`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.cancel_order`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_reports`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_executions`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.positions_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Send an account-scoped CQG cancel request for one broker order ID.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.cancel_order` · **Source:** [integrations/cqg_webapi/native_client.py:1053](../../../../integrations/cqg_webapi/native_client.py#L1053)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  broker_order_id: Broker-assigned order identifier.
  ```

**Observed usage:**

1. [test fixture: `test_account_scope_mismatch_fails_before_transport_call`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L200)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_account_scope_mismatch_fails_before_transport_call() -> None:
    transport = FakeTransport()
    client = CQGNativeClient(transport, 42)
    with pytest.raises(ValueError, match="configured account"):
        await client.cancel_order(43, "order-1")
    assert transport.calls == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Close the CQG client transport once and reject later operations.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.close` · **Source:** [integrations/cqg_webapi/native_client.py:1185](../../../../integrations/cqg_webapi/native_client.py#L1185)

**Observed usage:**

1. [test fixture: `test_close_is_idempotent_and_blocks_later_calls`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L226)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_close_is_idempotent_and_blocks_later_calls() -> None:
    transport = FakeTransport()
    client = CQGNativeClient(transport, 42)
    await client.close()
    await client.close()
    assert transport.closed
    with pytest.raises(RuntimeError, match="closed"):
        await client.poll_quotes()
```

2. [test fixture: `test_native_client_keeps_order_submission_blocked_after_disconnect`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L385)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        await client.submit_order(42, 7912, "order-a", Side.BUY, 1, OrderKind.MARKET, None)
    with pytest.raises(RuntimeError, match="order subscription is not ready"):
        await client.poll_reports()

    assert len(socket.sent) == 2
    await client.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.connect_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Open a CQG session for one enabled, entitled, exactly mapped profile.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.connect_profile` · **Source:** [integrations/cqg_webapi/native_client.py:536](../../../../integrations/cqg_webapi/native_client.py#L536)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated account and provider profile.
  credentials: Value for ``credentials`` (dict[str, str]).
  sdk_module: Value for ``sdk_module`` (str).
  socket: Value for ``socket`` (Any).
  timeout: Operation timeout in seconds.
  ```

- **Returns:**

  ```text
  Result value (CQGNativeClient).
  ```

**Observed usage:**

1. [test fixture: `test_connect_profile_uses_exact_refs_settings_account_and_contracts`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L814)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                price_tick=Decimal("0.25"),
                provider_quantity_per_lot=Decimal("1"),
            ),
        ),
    )
    client = await CQGNativeClient.connect_profile(
        profile,
        {"username": "u", "password": "p"},
        sdk_module="fake_cqg_generated",
        socket=socket,
        timeout=0.1,
    )
    assert client._account_id == 42
    assert client._contract_ids == frozenset({7912, 8123})
    assert cast(ClientMessage, socket.sent[1]).trade_subscriptions.items[0].account_ids == [42]
    await client.close()
```

2. [production caller: `connect_cqg`](../../../../integrations/provider_factories.py#L231)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
                        if cqg_factory is not None:
                            return cqg_factory(profile, credentials)
                        if not cqg_sdk_module:
                            raise RuntimeError("CQG generated SDK module is required")
                        if cqg_socket_factory is None:
                            return CQGNativeClient.connect_profile(
                                profile, dict(credentials), sdk_module=cqg_sdk_module
                            )
                        socket = cqg_socket_factory(profile, credentials)
                        if inspect.isawaitable(socket):

                            async def connect_socket() -> Any:
                                """Await the injected socket and close it if CQG login fails.
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.from_sdk`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Load a deployment's generated CQG module lazily and build transport.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.from_sdk` · **Source:** [integrations/cqg_webapi/native_client.py:499](../../../../integrations/cqg_webapi/native_client.py#L499)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  transport_factory: Value for ``transport_factory`` (Callable[..., CQGTransport]).
  sdk_module: Value for ``sdk_module`` (str).
  **transport_options: Additional keyword arguments for transport options.
  ```

- **Returns:**

  ```text
  Result value (CQGNativeClient).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = CQGNativeClient.from_sdk(account_id=..., transport_factory=..., sdk_module=..., **transport_options)
```

**Lifecycle context:** This callable participates in `CQGNativeClient`: Normalize adapter operations over a CQG protobuf/WSS transport. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.from_sdk`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.connect_profile`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.submit_order`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.cancel_order`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_reports`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_executions`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.positions_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Return normalized execution rows when the transport supports them.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_executions` · **Source:** [integrations/cqg_webapi/native_client.py:1098](../../../../integrations/cqg_webapi/native_client.py#L1098)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[Execution]).
  ```

**Observed usage:**

1. [test fixture: `test_order_stream_normalizes_acknowledgement_and_exact_fill`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L762)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        )
    )
    assert await asyncio.wait_for(request, 0.3) == "chain-a"

    reports = await client.poll_reports()
    executions = await client.poll_executions()
    await client.close()

    assert len(reports) == 1
    assert reports[0].broker_order_id == "chain-a"
    assert reports[0].client_order_id == "order-a"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Return normalized quote rows when the transport supports them.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_quotes` · **Source:** [integrations/cqg_webapi/native_client.py:1079](../../../../integrations/cqg_webapi/native_client.py#L1079)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[MarketQuote]).
  ```

**Observed usage:**

1. [test fixture: `test_close_is_idempotent_and_blocks_later_calls`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L230)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_close_is_idempotent_and_blocks_later_calls() -> None:
    transport = FakeTransport()
    client = CQGNativeClient(transport, 42)
    await client.close()
    await client.close()
    assert transport.closed
    with pytest.raises(RuntimeError, match="closed"):
        await client.poll_quotes()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Return normalized order reports when the transport supports them.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_reports` · **Source:** [integrations/cqg_webapi/native_client.py:1087](../../../../integrations/cqg_webapi/native_client.py#L1087)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[BrokerOrderReport]).
  ```

**Observed usage:**

1. [test fixture: `test_native_client_keeps_order_submission_blocked_after_disconnect`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L382)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        await asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="order subscription is not ready"):
        await client.submit_order(42, 7912, "order-a", Side.BUY, 1, OrderKind.MARKET, None)
    with pytest.raises(RuntimeError, match="order subscription is not ready"):
        await client.poll_reports()

    assert len(socket.sent) == 2
    await client.close()
```

2. [test fixture: `test_order_stream_normalizes_acknowledgement_and_exact_fill`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L761)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ]
        )
    )
    assert await asyncio.wait_for(request, 0.3) == "chain-a"

    reports = await client.poll_reports()
    executions = await client.poll_executions()
    await client.close()

    assert len(reports) == 1
    assert reports[0].broker_order_id == "chain-a"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Return exact-account normalized positions when supported.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.positions_snapshot` · **Source:** [integrations/cqg_webapi/native_client.py:1119](../../../../integrations/cqg_webapi/native_client.py#L1119)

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
instance = CQGNativeClient(...)
result = await instance.positions_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `CQGNativeClient`: Normalize adapter operations over a CQG protobuf/WSS transport. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.from_sdk`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.connect_profile`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.submit_order`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.cancel_order`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_quotes`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_reports`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.poll_executions`, {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.positions_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Request a scoped reconciliation snapshot and require finality evidence.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.reconciliation_snapshot` · **Source:** [integrations/cqg_webapi/native_client.py:1150](../../../../integrations/cqg_webapi/native_client.py#L1150)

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

**Observed usage:**

1. [test fixture: `test_reconciliation_refuses_unproven_finality`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L219)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        account=AccountSnapshot(10, 10, 1, 10, scope),
        execution_final_through_ns=None,
    )
    client = CQGNativeClient(transport, 42)
    with pytest.raises(RuntimeError, match="finality is unproven"):
        await client.reconciliation_snapshot(42, 1, 10)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGNativeClient.submit_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Send one provider-coded new-order request and require its chain ID.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGNativeClient.submit_order` · **Source:** [integrations/cqg_webapi/native_client.py:635](../../../../integrations/cqg_webapi/native_client.py#L635)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Configured broker account identifier.
  contract_id: Provider numeric contract identifier.
  client_order_id: Client-assigned idempotent order identifier.
  side: Order side.
  quantity: Order or fill quantity.
  order_type: Value for ``order_type`` (OrderKind).
  limit_price: Value for ``limit_price`` (Any).
  ```

- **Returns:**

  ```text
  Result value (str).
  ```

**Observed usage:**

1. [test fixture: `test_order_request_preserves_account_contract_and_order_identity`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L175)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_order_request_preserves_account_contract_and_order_identity() -> None:
    transport = FakeTransport()
    client = CQGNativeClient(transport, 42)
    order_id = await client.submit_order(
        42, 7912, "client-1", Side.BUY, 2, OrderKind.LIMIT, Decimal("5000.25")
    )
    assert order_id == "chain-1"
    assert transport.calls == [
        (
            "submit_order",
            {
# … caller assertions omitted …
```

2. [test fixture: `test_native_client_keeps_order_submission_blocked_after_disconnect`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L380)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    for _ in range(20):
        await asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="order subscription is not ready"):
        await client.submit_order(42, 7912, "order-a", Side.BUY, 1, OrderKind.MARKET, None)
    with pytest.raises(RuntimeError, match="order subscription is not ready"):
        await client.poll_reports()

    assert len(socket.sent) == 2
    await client.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGTransport.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Close the provider socket and stop message delivery.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.close` · **Source:** [integrations/cqg_webapi/native_client.py:72](../../../../integrations/cqg_webapi/native_client.py#L72)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGTransport(...)
result = await instance.close()
```

**Lifecycle context:** This callable participates in `CQGTransport`: Generated-protobuf-aware transport supplied by deployment integration. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGTransport.invoke`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Run one normalized operation or fail closed when unsupported.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.invoke` · **Source:** [integrations/cqg_webapi/native_client.py:44](../../../../integrations/cqg_webapi/native_client.py#L44)

**Inputs and outputs:**

- **Args:**

  ```text
  operation: Transport operation name.
  **fields: Keyword fields forwarded to the provider operation.
  ```

- **Returns:**

  ```text
  Result value (object).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGTransport(...)
result = await instance.invoke(operation=..., **fields)
```

**Lifecycle context:** This callable participates in `CQGTransport`: Generated-protobuf-aware transport supplied by deployment integration. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGTransport.receive_server_message`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Return the next decoded ServerMsg or raise on timeout/disconnect.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.receive_server_message` · **Source:** [integrations/cqg_webapi/native_client.py:64](../../../../integrations/cqg_webapi/native_client.py#L64)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGTransport(...)
result = await instance.receive_server_message()
```

**Lifecycle context:** This callable participates in `CQGTransport`: Generated-protobuf-aware transport supplied by deployment integration. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGTransport.send_client_message`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Serialize and send one generated CQG ClientMsg.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.send_client_message` · **Source:** [integrations/cqg_webapi/native_client.py:56](../../../../integrations/cqg_webapi/native_client.py#L56)

**Inputs and outputs:**

- **Args:**

  ```text
  message: Protocol message payload.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGTransport(...)
result = await instance.send_client_message(message=...)
```

**Lifecycle context:** This callable participates in `CQGTransport`: Generated-protobuf-aware transport supplied by deployment integration. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebSocketTransport.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Stop the reader and close the WebSocket once.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.close` · **Source:** [integrations/cqg_webapi/native_client.py:417](../../../../integrations/cqg_webapi/native_client.py#L417)

**Observed usage:**

1. [production caller: `open`](../../../../integrations/cqg_webapi/native_client.py#L200)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            await self._wait_for_order_subscription(subscription_id)
            self._reader = asyncio.create_task(self._read_loop())
            return self
        except BaseException:
            with suppress(Exception):
                await self.close()
            raise
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebSocketTransport.invoke`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Reject normalized operations absent an explicit CQG provider codec.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.invoke` · **Source:** [integrations/cqg_webapi/native_client.py:397](../../../../integrations/cqg_webapi/native_client.py#L397)

**Inputs and outputs:**

- **Args:**

  ```text
  operation: Transport operation name.
  **fields: Keyword fields forwarded to the provider operation.
  ```

- **Returns:**

  ```text
  Result value (object).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebSocketTransport(...)
result = await instance.invoke(operation=..., **fields)
```

**Lifecycle context:** This callable participates in `CQGWebSocketTransport`: Concrete protobuf/WSS session with an exact account order subscription. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.open`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.order_subscription_ready`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebSocketTransport.open`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Connect WSS, authenticate, and subscribe to the configured scope.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.open` · **Source:** [integrations/cqg_webapi/native_client.py:124](../../../../integrations/cqg_webapi/native_client.py#L124)

**Inputs and outputs:**

- **Args:**

  ```text
  generated_module: CQG generated module exposing ClientMsg and ServerMsg.
  account_id: Exact positive CQG trading account ID.
  contract_ids: Exact positive server contract IDs to subscribe.
  username: CQG login name.
  password: CQG login secret.
  url: Secure CQG WebAPI endpoint.
  socket: Optional injected async WebSocket-compatible object.
  client_app_id: CQG registered client application ID.
  client_version: Client version string sent in Logon.
  protocol_version_major: CQG protocol major version.
  protocol_version_minor: CQG protocol minor version.
  timeout: Socket receive timeout in seconds.
  ```

- **Returns:**

  ```text
  An authenticated session with the configured account's order subscription.
  ```

**Observed usage:**

1. [test fixture: `test_websocket_logon_exact_subscriptions_and_ping_pong`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L237)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_websocket_logon_exact_subscriptions_and_ping_pong() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
        _pb(),
        42,
        (7912, 8123),
        "user",
        "secret",
        url="wss://test.invalid",
        socket=socket,
        client_app_id="app",
        client_version="v1",
        timeout=0.1,
    )
    logon = cast(ClientMessage, socket.sent[0])
    trade = cast(ClientMessage, socket.sent[1])
    assert logon.logon.user_name == "user"
    assert trade.trade_subscriptions.items[0].account_ids == [42]
    assert trade.trade_subscriptions.items[0].subscription_scopes == [1]
# … caller assertions omitted …
```

2. [test fixture: `test_websocket_subscription_failure_closes_socket`](../../../../tests/unit/integrations/cqg_webapi/test_cqg_native_client.py#L275)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    await socket.incoming.put(
        SimpleNamespace(trade_subscription_statuses=[SimpleNamespace(id=1, status_code=101)])
    )

    with pytest.raises(RuntimeError, match="order subscription failed"):
        await CQGWebSocketTransport.open(
            _pb(),
            42,
            (7912,),
            "user",
            "secret",
            url="wss://test.invalid",
            socket=socket,
            client_app_id="app",
            client_version="v1",
            timeout=0.1,
        )

    assert socket.closed
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebSocketTransport.order_subscription_ready`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Return whether the order subscription remains safe for requests.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.order_subscription_ready` · **Source:** [integrations/cqg_webapi/native_client.py:284](../../../../integrations/cqg_webapi/native_client.py#L284)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (bool).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebSocketTransport(...)
value = instance.order_subscription_ready
```

**Lifecycle context:** This callable participates in `CQGWebSocketTransport`: Concrete protobuf/WSS session with an exact account order subscription. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.open`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.order_subscription_ready`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebSocketTransport.receive_server_message`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Await the next buffered ServerMsg or report session failure.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.receive_server_message` · **Source:** [integrations/cqg_webapi/native_client.py:367](../../../../integrations/cqg_webapi/native_client.py#L367)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebSocketTransport(...)
result = await instance.receive_server_message()
```

**Lifecycle context:** This callable participates in `CQGWebSocketTransport`: Concrete protobuf/WSS session with an exact account order subscription. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.open`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.order_subscription_ready`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `CQGWebSocketTransport.send_client_message`

**Kind:** method · **Status:** stable · **Owner:** `integrations.cqg_webapi.native_client`

**Purpose:** Send a generated ClientMsg over the active WebSocket.

**Exact API:** {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.send_client_message` · **Source:** [integrations/cqg_webapi/native_client.py:359](../../../../integrations/cqg_webapi/native_client.py#L359)

**Inputs and outputs:**

- **Args:**

  ```text
  message: Protocol message payload.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = CQGWebSocketTransport(...)
result = await instance.send_client_message(message=...)
```

**Lifecycle context:** This callable participates in `CQGWebSocketTransport`: Concrete protobuf/WSS session with an exact account order subscription. Related public lifecycle methods: {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.open`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.order_subscription_ready`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.send_client_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.receive_server_message`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.invoke`, {py:obj}`integrations.cqg_webapi.native_client.CQGWebSocketTransport.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
