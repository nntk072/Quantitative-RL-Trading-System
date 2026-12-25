# Integrations · `rithmic.native_client`

This page contains 12 public callable records owned by `integrations.rithmic.native_client`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `NativeRithmicClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Adapt one connected SDK client to the normalized Rithmic client protocol.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient` · **Source:** [integrations/rithmic/native_client.py:32](../../../../integrations/rithmic/native_client.py#L32)

**Observed usage:**

1. [test fixture: `test_account_and_contract_binding_rejects_mismatch`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L166)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_account_and_contract_binding_rejects_mismatch():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)})
    with pytest.raises(ValueError):
        client._account_check("other")
    with pytest.raises(ValueError):
        client._route("NQZ6", "NYMEX")
```

2. [test fixture: `test_snapshots_normalize_exact_account_and_contract`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L175)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_snapshots_normalize_exact_account_and_contract():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)}, clock_ns=lambda: 123)
    positions = await client.positions_snapshot("acct")
    account = await client.account_snapshot("acct")
    assert positions[0].net_lots == 2
    assert positions[0].source_ns == 1_700_000_000_123_456_000
    assert (account.balance_cents, account.equity_cents) == (10000, 9925)
    assert account.source_ns == 1_700_000_001_000_002_000
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Read one account summary and convert balance and equity to cents.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.account_snapshot` · **Source:** [integrations/rithmic/native_client.py:422](../../../../integrations/rithmic/native_client.py#L422)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Bound Rithmic account identifier.
  ```

- **Returns:**

  ```text
  The scoped account balance and equity snapshot in integer cents.
  ```

- **Raises:**

  ```text
  ValueError: If the SDK returns a missing or ambiguous account row, or
      a monetary value cannot be represented in cents.
  ```

**Observed usage:**

1. [test fixture: `test_snapshots_normalize_exact_account_and_contract`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L177)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_snapshots_normalize_exact_account_and_contract():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)}, clock_ns=lambda: 123)
    positions = await client.positions_snapshot("acct")
    account = await client.account_snapshot("acct")
    assert positions[0].net_lots == 2
    assert positions[0].source_ns == 1_700_000_000_123_456_000
    assert (account.balance_cents, account.equity_cents) == (10000, 9925)
    assert account.source_ns == 1_700_000_001_000_002_000
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.add_execution_listener`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Register a consumer for exact, account-scoped normalized SDK fills.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.add_execution_listener` · **Source:** [integrations/rithmic/native_client.py:475](../../../../integrations/rithmic/native_client.py#L475)

**Inputs and outputs:**

- **Args:**

  ```text
  listener: Callback invoked for normalized provider events.
  ```

**Observed usage:**

1. [test fixture: `test_sdk_claims_order_callbacks_without_claiming_unavailable_quote_or_fill_units`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L204)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_sdk_claims_order_callbacks_without_claiming_unavailable_quote_or_fill_units():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 1)})
    assert client.supports_order_callbacks is True
    assert client.supports_execution_callbacks is False
    assert client.supports_quote_callbacks is False
    with pytest.raises(NotImplementedError, match="exact profile tick mappings"):
        client.add_execution_listener(lambda _execution: None)
```

2. [test fixture: `test_profile_tick_mapping_normalizes_fill_and_cancels_callback`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L365)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    sdk = FakeSdk()
    client = NativeRithmicClient(
        sdk, "acct", {"NQZ6": ("CME", 2, Decimal("0.25"))}, clock_ns=lambda: 99
    )
    seen: list[Execution] = []
    client.add_execution_listener(seen.append)
    notification = {
        "notify_type": 5,
        "account_id": "acct",
        "symbol": "NQZ6",
        "exchange": "CME",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.add_order_listener`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Register a consumer for exact, account-scoped Rithmic order reports.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.add_order_listener` · **Source:** [integrations/rithmic/native_client.py:485](../../../../integrations/rithmic/native_client.py#L485)

**Inputs and outputs:**

- **Args:**

  ```text
  listener: Callback invoked for normalized provider events.
  ```

**Observed usage:**

1. [test fixture: `test_native_client_does_not_claim_order_callbacks_without_event_stream`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L211)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_client_does_not_claim_order_callbacks_without_event_stream():
    client = NativeRithmicClient(SimpleNamespace(), "acct", {"NQZ6": ("CME", 1)})
    assert client.supports_order_callbacks is False
    with pytest.raises(NotImplementedError, match="order event stream"):
        client.add_order_listener(lambda _report: None)
```

2. [test fixture: `test_order_callbacks_normalize_open_and_terminal_complete_notifications`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L479)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    client = NativeRithmicClient(
        sdk, "acct", {"NQZ6": ("CME", 2, Decimal("0.25"))}, clock_ns=lambda: 99
    )
    client._submitted_order_ids.add("client-1")
    seen: list[BrokerOrderReport] = []
    client.add_order_listener(seen.append)
    callback = sdk.on_rithmic_order_notification.handlers[0]
    base = {
        "account_id": "acct",
        "symbol": "NQZ6",
        "exchange": "CME",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.add_quote_listener`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Register a consumer for exact, account-routed Rithmic BBO updates.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.add_quote_listener` · **Source:** [integrations/rithmic/native_client.py:495](../../../../integrations/rithmic/native_client.py#L495)

**Inputs and outputs:**

- **Args:**

  ```text
  listener: Callback invoked for normalized provider events.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = NativeRithmicClient(...)
result = instance.add_quote_listener(listener=...)
```

**Lifecycle context:** This callable participates in `NativeRithmicClient`: Adapt one connected SDK client to the normalized Rithmic client protocol. Related public lifecycle methods: {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.connect`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.connect_profile`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.submit_order`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.cancel_order`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.add_execution_listener`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Cancel one Rithmic basket in the bound account.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.cancel_order` · **Source:** [integrations/rithmic/native_client.py:367](../../../../integrations/rithmic/native_client.py#L367)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Bound Rithmic account identifier.
  broker_order_id: Rithmic basket identifier returned by submission.
  ```

- **Raises:**

  ```text
  ValueError: If the account differs or the basket identifier is empty.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = NativeRithmicClient(...)
result = await instance.cancel_order(account_id=..., broker_order_id=...)
```

**Lifecycle context:** This callable participates in `NativeRithmicClient`: Adapt one connected SDK client to the normalized Rithmic client protocol. Related public lifecycle methods: {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.connect`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.connect_profile`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.submit_order`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.cancel_order`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.positions_snapshot`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.account_snapshot`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.reconciliation_snapshot`, {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.add_execution_listener`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Unregister the fill callback and disconnect the SDK once.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.close` · **Source:** [integrations/rithmic/native_client.py:720](../../../../integrations/rithmic/native_client.py#L720)

**Observed usage:**

1. [test fixture: `test_close_disconnects_fake_sdk`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L194)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_close_disconnects_fake_sdk():
    sdk = FakeSdk()
    await NativeRithmicClient(sdk, "acct", {"NQZ6": ("CME", 1)}).close()
    assert sdk.closed
```

2. [test fixture: `test_bbo_callbacks_reach_the_synchronous_adapter_with_exact_ticks`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L291)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "fill-1",
            "client-1",
            72002,
        )
    finally:
        await client.close()
        loop.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.connect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Construct and connect the pinned SDK only when explicitly invoked.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.connect` · **Source:** [integrations/rithmic/native_client.py:144](../../../../integrations/rithmic/native_client.py#L144)

**Inputs and outputs:**

- **Args:**

  ```text
  user: Value for ``user`` (str).
  password: Broker terminal authentication password.
  system_name: Value for ``system_name`` (str).
  app_name: Value for ``app_name`` (str).
  app_version: Value for ``app_version`` (str).
  url: Provider endpoint URL.
  account_id: Configured broker account identifier.
  routes: Value for ``routes`` (Mapping[str, RouteConfig]).
  ```

- **Returns:**

  ```text
  Result value (NativeRithmicClient).
  ```

**Observed usage:**

1. [test fixture: `test_connection_subscribes_only_exact_configured_bbo_routes`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L308)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    provider_module.RithmicClient = lambda **_kwargs: sdk
    enum_module.DataType = SimpleNamespace(BBO=2)
    monkeypatch.setitem(sys.modules, "async_rithmic", provider_module)
    monkeypatch.setitem(sys.modules, "async_rithmic.enums", enum_module)

    client = await NativeRithmicClient.connect(
        user="user",
        password="secret",
        system_name="system",
        app_name="test",
        app_version="1",
        url="wss://test.invalid",
        account_id="acct",
        routes={"NQZ6": ("CME", 2, Decimal("0.25"))},
    )

    assert sdk.subscriptions == [("NQZ6", "CME", 2)]
    await client.close()
```

2. [production caller: `connect_profile`](../../../../integrations/rithmic/native_client.py#L251)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                int(quantity),
                route.price_tick,
            )
        if not routes:
            raise ValueError("Rithmic profile must bind at least one instrument")
        return await cls.connect(
            user=credentials["user"],
            password=credentials["password"],
            system_name=settings["system_name"],
            app_name=settings["app_name"],
            app_version=settings["app_version"],
            url=settings["url"],
            account_id=profile.scope.account_id,
            routes=routes,
        )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.connect_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Resolve one enabled Rithmic profile and connect using its exact bindings.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.connect_profile` · **Source:** [integrations/rithmic/native_client.py:203](../../../../integrations/rithmic/native_client.py#L203)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated account and provider profile.
  credentials: Value for ``credentials`` (dict[str, str]).
  ```

- **Returns:**

  ```text
  Result value (NativeRithmicClient).
  ```

**Observed usage:**

1. [test fixture: `test_connect_profile_builds_exact_routes_and_settings`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L333)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_connect_profile_builds_exact_routes_and_settings(monkeypatch):
    captured = {}
    native_client = cast(NativeRithmicClient, object())

    async def fake_connect(cls: type[NativeRithmicClient], /, **kwargs: Any) -> NativeRithmicClient:
        captured.update(kwargs)
        return native_client

    monkeypatch.setattr(NativeRithmicClient, "connect", classmethod(fake_connect))
    result = await NativeRithmicClient.connect_profile(_profile(), {"user": "u", "password": "p"})
    assert result is native_client
    assert captured["account_id"] == "acct"
    assert captured["routes"] == {"NQZ6": ("CME", 2, Decimal("0.25"))}
    assert captured["url"] == "example.invalid:443"
```

2. [test fixture: `test_connect_profile_rejects_disabled_or_extra_credentials`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L349)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    ) -> NativeRithmicClient:
        raise AssertionError("connect must not be reached")

    monkeypatch.setattr(NativeRithmicClient, "connect", classmethod(forbidden_connect))
    with pytest.raises(ValueError, match="entitlements"):
        await NativeRithmicClient.connect_profile(
            _profile(enabled=False), {"user": "u", "password": "p"}
        )
    with pytest.raises(ValueError, match="exactly match"):
        await NativeRithmicClient.connect_profile(
            _profile(), {"user": "u", "password": "p", "other": "x"}
        )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Read account positions and convert exact provider quantities to lots.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.positions_snapshot` · **Source:** [integrations/rithmic/native_client.py:382](../../../../integrations/rithmic/native_client.py#L382)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Bound Rithmic account identifier.
  ```

- **Returns:**

  ```text
  Position snapshots in configured symbol routes, with signed lot counts.
  ```

- **Raises:**

  ```text
  ValueError: If a row is outside the account or route scope, or its
      quantity is not an exact multiple of the configured lot unit.
  ```

**Observed usage:**

1. [test fixture: `test_snapshots_normalize_exact_account_and_contract`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L176)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_snapshots_normalize_exact_account_and_contract():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)}, clock_ns=lambda: 123)
    positions = await client.positions_snapshot("acct")
    account = await client.account_snapshot("acct")
    assert positions[0].net_lots == 2
    assert positions[0].source_ns == 1_700_000_000_123_456_000
    assert (account.balance_cents, account.equity_cents) == (10000, 9925)
    assert account.source_ns == 1_700_000_001_000_002_000
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Refuse reconciliation because the SDK exposes no proven as-of watermark.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.reconciliation_snapshot` · **Source:** [integrations/rithmic/native_client.py:452](../../../../integrations/rithmic/native_client.py#L452)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Bound Rithmic account identifier.
  history_from_ns: Requested inclusive execution-history start in UTC ns.
  as_of_ns: Requested reconciliation cutoff in UTC ns.
  ```

- **Returns:**

  ```text
  Result value (BrokerSnapshot).
  ```

- **Raises:**

  ```text
  ValueError: If ``account_id`` differs from the configured account.
  RuntimeError: Always, because complete execution history through the
      requested cutoff cannot be proven by this SDK contract.
  ```

**Observed usage:**

1. [test fixture: `test_reconciliation_fails_closed_without_finality_watermark`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L188)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def test_reconciliation_fails_closed_without_finality_watermark():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)})
    with pytest.raises(RuntimeError, match="watermark"):
        await client.reconciliation_snapshot("acct", 10, 20)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NativeRithmicClient.submit_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.native_client`

**Purpose:** Submit a market or limit order using the exact bound route.

**Exact API:** {py:obj}`integrations.rithmic.native_client.NativeRithmicClient.submit_order` · **Source:** [integrations/rithmic/native_client.py:292](../../../../integrations/rithmic/native_client.py#L292)

**Inputs and outputs:**

- **Args:**

  ```text
  account_id: Bound Rithmic account identifier.
  client_order_id: Caller-assigned order correlation identifier.
  symbol: Configured provider contract symbol.
  exchange: Configured provider exchange code.
  side: Buy or sell direction.
  quantity: Positive provider contract count.
  order_type: Supported market or limit order kind.
  limit_price: Required only for a limit order, in provider price units.
  ```

- **Returns:**

  ```text
  The accepted Rithmic basket identifier.
  ```

- **Raises:**

  ```text
  ValueError: If account, route, quantity, or order type is invalid.
  RuntimeError: If the SDK response does not contain a usable basket ID.
  ```

**Observed usage:**

1. [test fixture: `test_native_submit_validates_provider_units_and_tracks_client_order`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L425)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    monkeypatch.setitem(sys.modules, "async_rithmic.enums", enum_module)
    sdk = FakeSdk()
    client = NativeRithmicClient(sdk, "acct", {"NQZ6": ("CME", 2, Decimal("0.25"))})

    with pytest.raises(ValueError, match="side"):
        await client.submit_order(
            "acct", "client-1", "NQZ6", "CME", cast(Side, "buy"), 2, OrderKind.MARKET, None
        )
    with pytest.raises(ValueError, match="contract count"):
        await client.submit_order(
            "acct", "client-1", "NQZ6", "CME", Side.BUY, 1, OrderKind.MARKET, None
        )
    with pytest.raises(ValueError, match="representable"):
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
