# Integrations · `ibkr.adapter`

This page contains 28 public callable records owned by `integrations.ibkr.adapter`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `IbkrAdapter`

**Kind:** class · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Synchronous BrokerAdapter facade for a client owned by a running loop.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter` · **Source:** [integrations/ibkr/adapter.py:192](../../../../integrations/ibkr/adapter.py#L192)

**Observed usage:**

1. [test fixture: `test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L95)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    adapter = IbkrAdapter(
        client, running, IbkrMapping(scope, 0.25, symbol="ES"), clock_ns=lambda: 99
    )
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    client.snapshot = _complete_snapshot(scope, 1, 2)
    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot
    assert adapter.submit(intent) == "order-1"
    assert adapter.poll_executions() == []
# … caller assertions omitted …
```

2. [test fixture: `test_adapter_fails_closed_when_client_capabilities_are_undeclared`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L112)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_adapter_fails_closed_when_client_capabilities_are_undeclared(
    running: asyncio.AbstractEventLoop,
) -> None:
    adapter = IbkrAdapter(
        FakeClient(), running, IbkrMapping(BrokerScope("ibkr", "DU123"), 0.25, "ES")
    )

    assert adapter.supports_quotes is False
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrClient`

**Kind:** class · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Minimal normalized client API; methods execute on its event loop.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrClient` · **Source:** [integrations/ibkr/adapter.py:36](../../../../integrations/ibkr/adapter.py#L36)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrClient(...)
```

**Lifecycle context:** Minimal normalized client API; methods execute on its event loop.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrMapping`

**Kind:** class · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Explicit integer conversion parameters for one contract/account.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrMapping` · **Source:** [integrations/ibkr/adapter.py:98](../../../../integrations/ibkr/adapter.py#L98)

**Observed usage:**

1. [test fixture: `test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L96)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    client = FakeClient()
    adapter = IbkrAdapter(
        client, running, IbkrMapping(scope, 0.25, symbol="ES"), clock_ns=lambda: 99
    )
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    client.snapshot = _complete_snapshot(scope, 1, 2)
    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot
    assert adapter.submit(intent) == "order-1"
# … caller assertions omitted …
```

2. [test fixture: `test_adapter_fails_closed_when_client_capabilities_are_undeclared`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L113)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_adapter_fails_closed_when_client_capabilities_are_undeclared(
    running: asyncio.AbstractEventLoop,
) -> None:
    adapter = IbkrAdapter(
        FakeClient(), running, IbkrMapping(BrokerScope("ibkr", "DU123"), 0.25, "ES")
    )

    assert adapter.supports_quotes is False
    assert adapter.supports_reconciliation is False
    assert adapter.supports_execution_finality is False
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.account`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Fetch the account snapshot and verify its configured account scope.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.account` · **Source:** [integrations/ibkr/adapter.py:572](../../../../integrations/ibkr/adapter.py#L572)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current normalized account snapshot.
  ```

- **Raises:**

  ```text
  BrokerError: If transport fails or the snapshot has a mismatched scope.
  ```

**Observed usage:**

1. [test fixture: `test_full_scope_and_symbol_are_enforced`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L398)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    with pytest.raises(BrokerError):
        adapter.positions()
    client.account = AccountSnapshot(100, 100, 1, 2, bad_scope)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.account()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.cancel`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Request cancellation of a broker order.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.cancel` · **Source:** [integrations/ibkr/adapter.py:414](../../../../integrations/ibkr/adapter.py#L414)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Broker-assigned order identifier.
  ```

- **Raises:**

  ```text
  BrokerError: If the client operation fails or its outcome is ambiguous.
  ```

**Observed usage:**

1. [test fixture: `test_scope_integer_mapping_cancel_disconnect_and_shutdown`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L356)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    client = FakeClient()
    adapter = IbkrAdapter(client, running, mapping)
    wrong = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10)
    with pytest.raises(BrokerError):
        adapter.submit(wrong)
    adapter.cancel("order-1")
    assert client.cancelled == ["order-1"]
    adapter.on_disconnect()
    with pytest.raises(BrokerError):
        adapter.cancel("order-1")
    adapter.on_reconnect()
# … caller assertions omitted …
```

2. [test fixture: `test_callback_overflow_fails_closed_and_dedupe_uses_full_scope`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L419)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    with pytest.raises(BrokerError):
        adapter.on_execution(
            Execution("different", "o", None, Side.BUY, 1, 10, 1, 2, 1, scope, "ES")
        )
    with pytest.raises(BrokerError):
        adapter.cancel("o")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Latch shutdown and close the injected client on its owning event loop.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.close` · **Source:** [integrations/ibkr/adapter.py:680](../../../../integrations/ibkr/adapter.py#L680)

**Inputs and outputs:**

- **Raises:**

  ```text
  BrokerError: If the client close operation fails or does not complete before timeout.
  ```

**Observed usage:**

1. [test fixture: `test_scope_integer_mapping_cancel_disconnect_and_shutdown`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L363)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter.on_disconnect()
    with pytest.raises(BrokerError):
        adapter.cancel("order-1")
    adapter.on_reconnect()
    client.close_block.set()
    adapter.close()
    assert client.closed
```

2. [test fixture: `test_mapping_validation_and_close_latches_before_waiting`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L465)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    with pytest.raises(BrokerError):
        IbkrMapping(scope, 0.25, "ES").quantity_to_lots(1e300)
    client = FakeClient()
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"), timeout=0.02)
    with pytest.raises(BrokerError):
        adapter.close()
    client.close_block.set()
    with pytest.raises(BrokerError):
        adapter.cancel("o")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Bind an IBKR client to every exact account route in a profile.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.from_profile` · **Source:** [integrations/ibkr/adapter.py:281](../../../../integrations/ibkr/adapter.py#L281)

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
  Result value (IbkrAdapter).
  ```

**Observed usage:**

1. [test fixture: `test_provider_adapters_bind_profiles_without_guessing_provider_routes`](../../../../tests/unit/live/test_provider_profiles.py#L567)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        provider_settings=(("account_spec", "trader-x"),),
    )
    loop = asyncio.new_event_loop()
    try:
        assert isinstance(
            IbkrAdapter.from_profile(cast(IbkrClient, object()), loop, base), IbkrAdapter
        )
        assert isinstance(
            RithmicAdapter.from_profile(cast(RithmicClient, object()), loop, rithmic_profile),
            RithmicAdapter,
        )
# … caller assertions omitted …
```

2. [production caller: `build`](../../../../integrations/provider_factories.py#L187)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        lambda p, c: IbAsyncNativeClient.connect(p, sdk_module=ibkr_sdk_module)
                    )
                    client = _submit(
                        provider_loop, lambda: connector(profile, credentials), timeout
                    )
                    return IbkrAdapter.from_profile(client, provider_loop, profile, timeout=timeout)
                if provider == ProviderKind.RITHMIC:
                    from integrations.rithmic.live_adapter import RithmicAdapter
                    from integrations.rithmic.native_client import NativeRithmicClient

                    connector = rithmic_factory or (
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.heartbeat_ns`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Return the receive timestamp of the most recent accepted callback.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.heartbeat_ns` · **Source:** [integrations/ibkr/adapter.py:671](../../../../integrations/ibkr/adapter.py#L671)

**Inputs and outputs:**

- **Returns:**

  ```text
  Nanoseconds from the callback record's local receive clock, or zero before callbacks.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrAdapter(...)
result = instance.heartbeat_ns()
```

**Lifecycle context:** This callable participates in `IbkrAdapter`: Synchronous BrokerAdapter facade for a client owned by a running loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrAdapter.from_profile`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.mappings_from_profile`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.submit`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.cancel`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_disconnect`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_reconnect`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_report`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_execution`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.mappings_from_profile`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Build exact provider-symbol and unit mappings from a validated profile.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.mappings_from_profile` · **Source:** [integrations/ibkr/adapter.py:314](../../../../integrations/ibkr/adapter.py#L314)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated IBKR account and instrument profile.
  ```

- **Returns:**

  ```text
  Immutable account-scoped mapping for every configured instrument.
  ```

- **Raises:**

  ```text
  ValueError: If the provider or lot conversion is incompatible.
  ```

**Observed usage:**

1. [test fixture: `test_native_capabilities_prevent_profile_overclaim`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L343)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_capabilities_prevent_profile_overclaim() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])
    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )
    loop = asyncio.new_event_loop()
    try:
        adapter = IbkrAdapter(client, loop, IbkrAdapter.mappings_from_profile(profile))
        with pytest.raises(BrokerError, match="unsupported reconciliation capability"):
            ScopedBrokerAdapter(profile, adapter)
    finally:
        loop.close()
```

2. [test fixture: `test_provider_adapters_build_unit_routes_from_profile_identity`](../../../../tests/unit/live/test_provider_profiles.py#L539)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        TradovateInstrument("ESM7", Decimal("0.25"), Decimal("1"), 6179201),
    )
    assert TradovateAdapter.account_spec_from_profile(tradovate_profile) == "trader-x"
    with pytest.raises(ValueError, match="account_spec"):
        TradovateAdapter.account_spec_from_profile(replace(tradovate_profile, provider_settings=()))
    assert IbkrAdapter.mappings_from_profile(base) == (
        IbkrMapping(base.scope, Decimal("0.25"), "ESM7", 1, 6179201, "CME"),
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.on_disconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Latch the adapter disconnected so transport operations fail closed.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_disconnect` · **Source:** [integrations/ibkr/adapter.py:425](../../../../integrations/ibkr/adapter.py#L425)

**Observed usage:**

1. [test fixture: `test_submission_requires_reconciliation_and_reconnect_resets_readiness`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L136)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        adapter.submit(intent)
    assert client.sent == []

    adapter.reconciliation_snapshot(1, 2)
    assert adapter.submit(intent) == "order-1"
    adapter.on_disconnect()
    adapter.on_reconnect()

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    assert len(client.sent) == 1
```

2. [test fixture: `test_scope_integer_mapping_cancel_disconnect_and_shutdown`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L358)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    wrong = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10)
    with pytest.raises(BrokerError):
        adapter.submit(wrong)
    adapter.cancel("order-1")
    assert client.cancelled == ["order-1"]
    adapter.on_disconnect()
    with pytest.raises(BrokerError):
        adapter.cancel("order-1")
    adapter.on_reconnect()
    client.close_block.set()
    adapter.close()
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.on_execution`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Record a scoped execution once within the bounded recent dedupe window.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_execution` · **Source:** [integrations/ibkr/adapter.py:471](../../../../integrations/ibkr/adapter.py#L471)

**Inputs and outputs:**

- **Args:**

  ```text
  execution: Normalized execution callback, including its local receive timestamp.
  ```

- **Raises:**

  ```text
  BrokerError: If account or symbol attribution is unsafe, or the queue overflows.
  ```

**Observed usage:**

1. [test fixture: `test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L104)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    client.snapshot = _complete_snapshot(scope, 1, 2)
    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot
    assert adapter.submit(intent) == "order-1"
    assert adapter.poll_executions() == []
    execution = Execution("exec-1", "order-1", "c1", Side.BUY, 1, 20000, 11, 12, 1, scope, "ES")
    adapter.on_execution(execution)
    adapter.on_execution(execution)
    assert adapter.poll_executions() == [execution]
```

2. [test fixture: `test_execution_symbol_mismatch_and_unattributed_missing_symbol_rejected`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L218)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    adapter = IbkrAdapter(FakeClient(), running, IbkrMapping(scope, 0.25, "ES"))
    wrong = Execution("wrong", "order", None, Side.BUY, 1, 20000, 1, 2, 1, scope, "NQ")
    with pytest.raises(BrokerError):
        adapter.on_execution(wrong)
    adapter.on_reconnect()
    # Neither broker nor client order ID is known to this adapter; do not infer ES.
    unattributed = Execution(
        "missing",
        "unknown-broker-order",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.on_quote`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Record a quote callback after checking its configured instrument.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_quote` · **Source:** [integrations/ibkr/adapter.py:502](../../../../integrations/ibkr/adapter.py#L502)

**Inputs and outputs:**

- **Args:**

  ```text
  quote: Normalized quote with its local receive timestamp.
  ```

- **Raises:**

  ```text
  BrokerError: If the symbol mismatches or the quote queue overflows.
  ```

**Observed usage:**

1. [test fixture: `test_adapter_routes_multiple_profile_instruments_for_one_account`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L195)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter.reconciliation_snapshot(1, 2)

    assert adapter.submit(intent) == "order-1"
    assert client.sent == [intent]
    quote = MarketQuote("NQM7", 100, 101, 1, 2, 1)
    adapter.on_quote(quote)
    assert adapter.poll_quotes() == [quote]
```

2. [test fixture: `test_full_scope_and_symbol_are_enforced`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L390)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_execution(execution)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_quote(MarketQuote("NQ", 1, 2, 1, 2, 1))
    client.positions = [PositionSnapshot("ES", 1, 1, 2, bad_scope)]
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.positions()
    client.account = AccountSnapshot(100, 100, 1, 2, bad_scope)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.on_reconnect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Restore connectivity unless shutdown has already started.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_reconnect` · **Source:** [integrations/ibkr/adapter.py:431](../../../../integrations/ibkr/adapter.py#L431)

**Observed usage:**

1. [test fixture: `test_submission_requires_reconciliation_and_reconnect_resets_readiness`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L137)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert client.sent == []

    adapter.reconciliation_snapshot(1, 2)
    assert adapter.submit(intent) == "order-1"
    adapter.on_disconnect()
    adapter.on_reconnect()

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    assert len(client.sent) == 1
```

2. [test fixture: `test_execution_symbol_mismatch_and_unattributed_missing_symbol_rejected`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L219)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    scope = BrokerScope("ibkr", "DU123")
    adapter = IbkrAdapter(FakeClient(), running, IbkrMapping(scope, 0.25, "ES"))
    wrong = Execution("wrong", "order", None, Side.BUY, 1, 20000, 1, 2, 1, scope, "NQ")
    with pytest.raises(BrokerError):
        adapter.on_execution(wrong)
    adapter.on_reconnect()
    # Neither broker nor client order ID is known to this adapter; do not infer ES.
    unattributed = Execution(
        "missing",
        "unknown-broker-order",
        "unknown-client-order",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.on_report`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Record an order report callback after validating its account scope.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_report` · **Source:** [integrations/ibkr/adapter.py:454](../../../../integrations/ibkr/adapter.py#L454)

**Inputs and outputs:**

- **Args:**

  ```text
  report: Normalized broker report with its local receive timestamp.
  ```

- **Raises:**

  ```text
  BrokerError: If scope mismatches or the report queue overflows.
  ```

**Observed usage:**

1. [test fixture: `test_full_scope_and_symbol_are_enforced`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L384)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, symbol="ES"))
    bad_scope = BrokerScope("other", "DU")
    report = BrokerOrderReport("o", "c", "Submitted", "", 1, 2, 1, bad_scope)
    execution = Execution("x", "o", "c", Side.BUY, 1, 1, 1, 2, 1, bad_scope, "ES")
    with pytest.raises(BrokerError):
        adapter.on_report(report)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.on_execution(execution)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
# … caller assertions omitted …
```

2. [production caller: `__init__`](../../../../integrations/ibkr/adapter.py#L275)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            setattr(self, capability, value if type(value) is bool else False)
        bind_events = getattr(client, "set_event_handlers", None)
        if callable(bind_events):
            bind_events(
                on_quote=self.on_quote,
                on_report=self.on_report,
                on_execution=self.on_execution,
                on_disconnect=self.on_disconnect,
            )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Drain deduplicated executions received since the previous poll.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.poll_executions` · **Source:** [integrations/ibkr/adapter.py:549](../../../../integrations/ibkr/adapter.py#L549)

**Inputs and outputs:**

- **Returns:**

  ```text
  Queued normalized executions in callback arrival order.
  ```

**Observed usage:**

1. [test fixture: `test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L102)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    client.snapshot = _complete_snapshot(scope, 1, 2)
    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot
    assert adapter.submit(intent) == "order-1"
    assert adapter.poll_executions() == []
    execution = Execution("exec-1", "order-1", "c1", Side.BUY, 1, 20000, 11, 12, 1, scope, "ES")
    adapter.on_execution(execution)
    adapter.on_execution(execution)
    assert adapter.poll_executions() == [execution]
```

2. [test fixture: `test_execution_symbol_mismatch_and_unattributed_missing_symbol_rejected`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L235)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        2,
        scope,
    )
    with pytest.raises(BrokerError):
        adapter.on_execution(unattributed)
    assert adapter.poll_executions() == []
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Drain quotes received since the previous poll in arrival order.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.poll_quotes` · **Source:** [integrations/ibkr/adapter.py:533](../../../../integrations/ibkr/adapter.py#L533)

**Inputs and outputs:**

- **Returns:**

  ```text
  Queued normalized quotes, oldest callback first.
  ```

**Observed usage:**

1. [test fixture: `test_adapter_routes_multiple_profile_instruments_for_one_account`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L196)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert adapter.submit(intent) == "order-1"
    assert client.sent == [intent]
    quote = MarketQuote("NQM7", 100, 101, 1, 2, 1)
    adapter.on_quote(quote)
    assert adapter.poll_quotes() == [quote]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Drain order reports received since the previous poll in arrival order.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.poll_reports` · **Source:** [integrations/ibkr/adapter.py:541](../../../../integrations/ibkr/adapter.py#L541)

**Inputs and outputs:**

- **Returns:**

  ```text
  Queued normalized reports, oldest callback first.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrAdapter(...)
result = instance.poll_reports()
```

**Lifecycle context:** This callable participates in `IbkrAdapter`: Synchronous BrokerAdapter facade for a client owned by a running loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrAdapter.from_profile`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.mappings_from_profile`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.submit`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.cancel`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_disconnect`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_reconnect`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_report`, {py:obj}`integrations.ibkr.adapter.IbkrAdapter.on_execution`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.positions`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Fetch positions and verify every result belongs to the configured account.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.positions` · **Source:** [integrations/ibkr/adapter.py:557](../../../../integrations/ibkr/adapter.py#L557)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current normalized position snapshots.
  ```

- **Raises:**

  ```text
  BrokerError: If transport fails or any position has a mismatched scope.
  ```

**Observed usage:**

1. [test fixture: `test_full_scope_and_symbol_are_enforced`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L394)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    with pytest.raises(BrokerError):
        adapter.on_quote(MarketQuote("NQ", 1, 2, 1, 2, 1))
    client.positions = [PositionSnapshot("ES", 1, 1, 2, bad_scope)]
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.positions()
    client.account = AccountSnapshot(100, 100, 1, 2, bad_scope)
    adapter.on_reconnect()
    with pytest.raises(BrokerError):
        adapter.account()
```

2. [test fixture: `_invoke_on_loop`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L473)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
async def _invoke_on_loop(adapter: IbkrAdapter, client: FakeClient) -> str:
    try:
        adapter.positions()
    except (ValueError, BrokerError):
        return "blocked" if client.position_calls == 0 else "called"
    return "unexpected"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Request and validate one complete snapshot for the configured account.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.reconciliation_snapshot` · **Source:** [integrations/ibkr/adapter.py:587](../../../../integrations/ibkr/adapter.py#L587)

**Inputs and outputs:**

- **Args:**

  ```text
  history_from_ns: Inclusive beginning of the required execution history.
  as_of_ns: Requested snapshot time and inclusive history end.
  ```

- **Returns:**

  ```text
  Validated account-scoped broker snapshot.
  ```

- **Raises:**

  ```text
  BrokerError: If the client lacks the capability or returns incomplete,
      mismatched, malformed, or non-final evidence.
  ```

**Observed usage:**

1. [test fixture: `test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L100)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    adapter = IbkrAdapter(
        client, running, IbkrMapping(scope, 0.25, symbol="ES"), clock_ns=lambda: 99
    )
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    client.snapshot = _complete_snapshot(scope, 1, 2)
    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot
    assert adapter.submit(intent) == "order-1"
    assert adapter.poll_executions() == []
    execution = Execution("exec-1", "order-1", "c1", Side.BUY, 1, 20000, 11, 12, 1, scope, "ES")
    adapter.on_execution(execution)
    adapter.on_execution(execution)
# … caller assertions omitted …
```

2. [test fixture: `test_submission_requires_reconciliation_and_reconnect_resets_readiness`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L134)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    assert client.sent == []

    adapter.reconciliation_snapshot(1, 2)
    assert adapter.submit(intent) == "order-1"
    adapter.on_disconnect()
    adapter.on_reconnect()

    with pytest.raises(BrokerError, match="must be reconciled"):
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrAdapter.submit`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Submit an intent after enforcing its configured account and instrument.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrAdapter.submit` · **Source:** [integrations/ibkr/adapter.py:382](../../../../integrations/ibkr/adapter.py#L382)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Broker-neutral order intent.
  ```

- **Returns:**

  ```text
  Broker-assigned order identifier; this acknowledgement does not imply a fill.
  ```

- **Raises:**

  ```text
  BrokerError: If scope or symbol differs, transport fails, or no identifier is returned.
  ```

**Observed usage:**

1. [test fixture: `test_submit_ack_is_not_fill_and_duplicate_execution_is_deduplicated`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L101)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        client, running, IbkrMapping(scope, 0.25, symbol="ES"), clock_ns=lambda: 99
    )
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)
    client.snapshot = _complete_snapshot(scope, 1, 2)
    assert adapter.reconciliation_snapshot(1, 2) == client.snapshot
    assert adapter.submit(intent) == "order-1"
    assert adapter.poll_executions() == []
    execution = Execution("exec-1", "order-1", "c1", Side.BUY, 1, 20000, 11, 12, 1, scope, "ES")
    adapter.on_execution(execution)
    adapter.on_execution(execution)
    assert adapter.poll_executions() == [execution]
```

2. [test fixture: `test_submission_requires_reconciliation_and_reconnect_resets_readiness`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L131)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    client.snapshot = _complete_snapshot(scope, 1, 2)
    adapter = IbkrAdapter(client, running, IbkrMapping(scope, 0.25, "ES"))
    intent = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=scope)

    with pytest.raises(BrokerError, match="must be reconciled"):
        adapter.submit(intent)
    assert client.sent == []

    adapter.reconciliation_snapshot(1, 2)
    assert adapter.submit(intent) == "order-1"
    adapter.on_disconnect()
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrClient.account_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Return the client's current normalized account snapshot.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrClient.account_snapshot` · **Source:** [integrations/ibkr/adapter.py:66](../../../../integrations/ibkr/adapter.py#L66)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current account values as a normalized snapshot.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrClient(...)
result = await instance.account_snapshot()
```

**Lifecycle context:** This callable participates in `IbkrClient`: Minimal normalized client API; methods execute on its event loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrClient.submit_intent`, {py:obj}`integrations.ibkr.adapter.IbkrClient.cancel_order`, {py:obj}`integrations.ibkr.adapter.IbkrClient.positions_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.account_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrClient.cancel_order`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Request cancellation of a broker order.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrClient.cancel_order` · **Source:** [integrations/ibkr/adapter.py:50](../../../../integrations/ibkr/adapter.py#L50)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Broker-assigned identifier of the order to cancel.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrClient(...)
result = await instance.cancel_order(broker_order_id=...)
```

**Lifecycle context:** This callable participates in `IbkrClient`: Minimal normalized client API; methods execute on its event loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrClient.submit_intent`, {py:obj}`integrations.ibkr.adapter.IbkrClient.cancel_order`, {py:obj}`integrations.ibkr.adapter.IbkrClient.positions_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.account_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrClient.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Close the client transport and release its resources.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrClient.close` · **Source:** [integrations/ibkr/adapter.py:92](../../../../integrations/ibkr/adapter.py#L92)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrClient(...)
result = await instance.close()
```

**Lifecycle context:** This callable participates in `IbkrClient`: Minimal normalized client API; methods execute on its event loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrClient.submit_intent`, {py:obj}`integrations.ibkr.adapter.IbkrClient.cancel_order`, {py:obj}`integrations.ibkr.adapter.IbkrClient.positions_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.account_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrClient.positions_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Return the client's current normalized positions.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrClient.positions_snapshot` · **Source:** [integrations/ibkr/adapter.py:58](../../../../integrations/ibkr/adapter.py#L58)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current positions as normalized snapshots.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrClient(...)
result = await instance.positions_snapshot()
```

**Lifecycle context:** This callable participates in `IbkrClient`: Minimal normalized client API; methods execute on its event loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrClient.submit_intent`, {py:obj}`integrations.ibkr.adapter.IbkrClient.cancel_order`, {py:obj}`integrations.ibkr.adapter.IbkrClient.positions_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.account_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrClient.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Return one normalized, explicitly complete reconciliation snapshot.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrClient.reconciliation_snapshot` · **Source:** [integrations/ibkr/adapter.py:74](../../../../integrations/ibkr/adapter.py#L74)

**Inputs and outputs:**

- **Args:**

  ```text
  scope: Exact broker and account scope for the snapshot.
  history_from_ns: Inclusive start of the requested history window in UTC nanoseconds.
  as_of_ns: Snapshot cutoff time in UTC nanoseconds.
  ```

- **Returns:**

  ```text
  Complete normalized account, position, order, and execution evidence for the scope.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrClient(...)
result = await instance.reconciliation_snapshot(scope=..., history_from_ns=..., as_of_ns=...)
```

**Lifecycle context:** This callable participates in `IbkrClient`: Minimal normalized client API; methods execute on its event loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrClient.submit_intent`, {py:obj}`integrations.ibkr.adapter.IbkrClient.cancel_order`, {py:obj}`integrations.ibkr.adapter.IbkrClient.positions_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.account_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrClient.submit_intent`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Submit an intent and return its broker order identifier.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrClient.submit_intent` · **Source:** [integrations/ibkr/adapter.py:39](../../../../integrations/ibkr/adapter.py#L39)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Broker-neutral order intent to submit.
  ```

- **Returns:**

  ```text
  Broker-assigned order identifier; this acknowledgement is not a fill.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = IbkrClient(...)
result = await instance.submit_intent(intent=...)
```

**Lifecycle context:** This callable participates in `IbkrClient`: Minimal normalized client API; methods execute on its event loop. Related public lifecycle methods: {py:obj}`integrations.ibkr.adapter.IbkrClient.submit_intent`, {py:obj}`integrations.ibkr.adapter.IbkrClient.cancel_order`, {py:obj}`integrations.ibkr.adapter.IbkrClient.positions_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.account_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.reconciliation_snapshot`, {py:obj}`integrations.ibkr.adapter.IbkrClient.close`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrMapping.price_to_ticks`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Convert a positive price to exact configured ticks.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrMapping.price_to_ticks` · **Source:** [integrations/ibkr/adapter.py:137](../../../../integrations/ibkr/adapter.py#L137)

**Inputs and outputs:**

- **Args:**

  ```text
  price: Price in the instrument's quote currency.
  ```

- **Returns:**

  ```text
  Integer count of ``price_tick`` units.
  ```

- **Raises:**

  ```text
  BrokerError: If the price or tick is invalid, nonpositive, or not integral in ticks.
  ```

**Observed usage:**

1. [test fixture: `test_scope_integer_mapping_cancel_disconnect_and_shutdown`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L347)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_scope_integer_mapping_cancel_disconnect_and_shutdown(
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    mapping = IbkrMapping(scope, 0.25, "ES", 2)
    assert mapping.price_to_ticks(5000.25) == 20001
    assert mapping.quantity_to_lots(4) == 2
    with pytest.raises(BrokerError):
        mapping.price_to_ticks(5000.1)
    client = FakeClient()
    adapter = IbkrAdapter(client, running, mapping)
# … caller assertions omitted …
```

2. [test fixture: `test_mapping_validation_and_close_latches_before_waiting`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L452)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        mapping_constructor(scope, 0.25)
    with pytest.raises(ValueError):
        IbkrMapping(scope, 0.25, " ")
    for tick in (0, -1, float("nan"), float("inf")):
        with pytest.raises(BrokerError):
            IbkrMapping(scope, tick, "ES").price_to_ticks(1)
    with pytest.raises(BrokerError):
        IbkrMapping(scope, 0.25, "ES", 0).quantity_to_lots(1)
    for quantity in (0, -1, float("nan"), float("inf")):
        with pytest.raises(BrokerError):
            IbkrMapping(scope, 0.25, "ES").quantity_to_lots(quantity)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `IbkrMapping.quantity_to_lots`

**Kind:** method · **Status:** stable · **Owner:** `integrations.ibkr.adapter`

**Purpose:** Convert a positive contract quantity to exact configured lots.

**Exact API:** {py:obj}`integrations.ibkr.adapter.IbkrMapping.quantity_to_lots` · **Source:** [integrations/ibkr/adapter.py:161](../../../../integrations/ibkr/adapter.py#L161)

**Inputs and outputs:**

- **Args:**

  ```text
  quantity: Quantity in underlying contracts.
  ```

- **Returns:**

  ```text
  Integer count of ``lot_size`` units.
  ```

- **Raises:**

  ```text
  BrokerError: If the lot size or quantity is invalid or not an integral number of lots.
  ```

**Observed usage:**

1. [test fixture: `test_scope_integer_mapping_cancel_disconnect_and_shutdown`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L348)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    running: asyncio.AbstractEventLoop,
) -> None:
    scope = BrokerScope("ibkr", "DU123")
    mapping = IbkrMapping(scope, 0.25, "ES", 2)
    assert mapping.price_to_ticks(5000.25) == 20001
    assert mapping.quantity_to_lots(4) == 2
    with pytest.raises(BrokerError):
        mapping.price_to_ticks(5000.1)
    client = FakeClient()
    adapter = IbkrAdapter(client, running, mapping)
    wrong = OrderIntent("c1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10)
# … caller assertions omitted …
```

2. [test fixture: `test_mapping_validation_and_close_latches_before_waiting`](../../../../tests/unit/integrations/ibkr/test_adapter.py#L454)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        IbkrMapping(scope, 0.25, " ")
    for tick in (0, -1, float("nan"), float("inf")):
        with pytest.raises(BrokerError):
            IbkrMapping(scope, tick, "ES").price_to_ticks(1)
    with pytest.raises(BrokerError):
        IbkrMapping(scope, 0.25, "ES", 0).quantity_to_lots(1)
    for quantity in (0, -1, float("nan"), float("inf")):
        with pytest.raises(BrokerError):
            IbkrMapping(scope, 0.25, "ES").quantity_to_lots(quantity)
    with pytest.raises(BrokerError):
        IbkrMapping(scope, 1e-300, "ES").price_to_ticks(1e300)
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
