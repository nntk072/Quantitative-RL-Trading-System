# Integrations · `tradovate.native_client`

This page contains 11 public callable records owned by `integrations.tradovate.native_client`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `TradovateNativeClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Use documented REST auth/orders and WebSocket sync frames without owning I/O libs.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient` · **Source:** [integrations/tradovate/native_client.py:67](../../../../integrations/tradovate/native_client.py#L67)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateNativeClient(profile=..., transport=..., token=..., clock_ns=...)
```

**Lifecycle context:** Use documented REST auth/orders and WebSocket sync frames without owning I/O libs.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Reject account snapshots because sync responses do not prove completeness.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot` · **Source:** [integrations/tradovate/native_client.py:638](../../../../integrations/tradovate/native_client.py#L638)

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
instance = TradovateNativeClient(...)
result = await instance.account_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Cancel one positive order ID scoped to the configured Tradovate account.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order` · **Source:** [integrations/tradovate/native_client.py:300](../../../../integrations/tradovate/native_client.py#L300)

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
instance = TradovateNativeClient(...)
result = await instance.cancel_order(account_id=..., order_id=...)
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Stop the reader and close the WebSocket and underlying transport once.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.close` · **Source:** [integrations/tradovate/native_client.py:667](../../../../integrations/tradovate/native_client.py#L667)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateNativeClient(...)
result = await instance.close()
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.connect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Authenticate and synchronize an enabled profile over HTTPS and WSS.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect` · **Source:** [integrations/tradovate/native_client.py:135](../../../../integrations/tradovate/native_client.py#L135)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Enabled Tradovate profile with verified entitlements and endpoints.
  credentials: Values matching the profile's credential references exactly.
  transport_factory: Optional injected transport constructor for offline use.
  clock_ns: Local receive-time clock used for normalized events.
  ```

- **Returns:**

  ```text
  An authenticated client after authorization and account sync complete.
  ```

**Observed usage:**

1. [test fixture: `test_connect_checks_entitlements_before_transport_creation`](../../../../tests/unit/integrations/tradovate/test_tradovate_native_client.py#L433)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            order_api_entitlement_verified=False,
            scope=BrokerScope("tradovate", "42"),
        ),
    )
    with pytest.raises(BrokerError, match="entitlements"):
        await TradovateNativeClient.connect(
            cast(Any, profile),
            {},
            transport_factory=lambda **kwargs: calls.append(kwargs),
        )
    assert calls == []
```

2. [test fixture: `test_connect_rejects_insecure_endpoints_before_transport_creation`](../../../../tests/unit/integrations/tradovate/test_tradovate_native_client.py#L468)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        scope=BrokerScope("tradovate", "42"),
    )

    test_cred = "unit-fixture"
    with pytest.raises(BrokerError, match="HTTPS and WSS"):
        await TradovateNativeClient.connect(
            cast(Any, profile),
            {"name": "user", "password": test_cred},
            transport_factory=lambda **kwargs: calls.append(kwargs),
        )

    assert calls == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.place_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Submit an automated order within the configured account and retain its client ID.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order` · **Source:** [integrations/tradovate/native_client.py:275](../../../../integrations/tradovate/native_client.py#L275)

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
instance = TradovateNativeClient(...)
result = await instance.place_order(payload=...)
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Return and clear normalized fill events from the exact-account sync stream.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions` · **Source:** [integrations/tradovate/native_client.py:614](../../../../integrations/tradovate/native_client.py#L614)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[Execution]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateNativeClient(...)
result = await instance.poll_executions()
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Drain currently queued quote events; this client does not currently produce quotes.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes` · **Source:** [integrations/tradovate/native_client.py:592](../../../../integrations/tradovate/native_client.py#L592)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[MarketQuote]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateNativeClient(...)
result = await instance.poll_quotes()
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Return and clear normalized order reports received from the sync stream.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports` · **Source:** [integrations/tradovate/native_client.py:603](../../../../integrations/tradovate/native_client.py#L603)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (list[BrokerOrderReport]).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = TradovateNativeClient(...)
result = await instance.poll_reports()
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Reject position snapshots because sync responses do not prove completeness.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot` · **Source:** [integrations/tradovate/native_client.py:625](../../../../integrations/tradovate/native_client.py#L625)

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
instance = TradovateNativeClient(...)
result = await instance.positions_snapshot(account_id=...)
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `TradovateNativeClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.tradovate.native_client`

**Purpose:** Reject reconciliation because Tradovate does not attest execution finality.

**Exact API:** {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.reconciliation_snapshot` · **Source:** [integrations/tradovate/native_client.py:651](../../../../integrations/tradovate/native_client.py#L651)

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
instance = TradovateNativeClient(...)
result = await instance.reconciliation_snapshot(account_id=..., history_from_ns=..., as_of_ns=...)
```

**Lifecycle context:** This callable participates in `TradovateNativeClient`: Use documented REST auth/orders and WebSocket sync frames without owning I/O libs. Related public lifecycle methods: {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.connect`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.place_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.cancel_order`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_quotes`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_reports`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.poll_executions`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.positions_snapshot`, {py:obj}`integrations.tradovate.native_client.TradovateNativeClient.account_snapshot`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
