# Integrations · `mt5.native_api`

This page contains 14 public callable records owned by `integrations.mt5.native_api`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `MetaTrader5Terminal`

**Kind:** class · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Load and serialize one exact-account MetaTrader5 Python terminal session.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal` · **Source:** [integrations/mt5/native_api.py:142](../../../../integrations/mt5/native_api.py#L142)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(module=..., login=..., server=...)
```

**Lifecycle context:** Load and serialize one exact-account MetaTrader5 Python terminal session.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `create_mt5_adapter_from_profile`

**Kind:** function · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Connect the native terminal API and bind it to a validated MT5 account profile.

**Exact API:** {py:obj}`integrations.mt5.native_api.create_mt5_adapter_from_profile` · **Source:** [integrations/mt5/native_api.py:412](../../../../integrations/mt5/native_api.py#L412)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Exact enabled MT5 profile selected by the provider registry.
  credentials: Resolved secret fields supplied by the registry.
  terminal_path: Optional explicit terminal executable path.
  connection_timeout_ms: Provider connection timeout in milliseconds.
  adapter_timeout_seconds: Maximum age accepted by the generic terminal adapter.
  api_module: Injected vendor module for synthetic contract tests.
  ```

- **Returns:**

  ```text
  A generic broker adapter bound to the exact profile account, server, and routes.
  ```

- **Raises:**

  ```text
  BrokerError: If profile identity, credentials, terminal connection, or adapter mapping
      cannot be established.
  ```

**Observed usage:**

1. [test fixture: `test_profile_factory_binds_the_configured_mt5_account_and_routes`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L188)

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

2. [test fixture: `test_profile_factory_rejects_disabled_profile_before_terminal_initialization`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L203)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profile_factory_rejects_disabled_profile_before_terminal_initialization() -> None:
    module = FakeMetaTrader5()

    with pytest.raises(BrokerError, match="profile is disabled"):
        create_mt5_adapter_from_profile(
            _profile(enabled=False), {"password": _TEST_CRED}, api_module=module
        )

    assert module.initialize_call is None
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.account_info`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Return account information after rechecking the connected identity.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info` · **Source:** [integrations/mt5/native_api.py:294](../../../../integrations/mt5/native_api.py#L294)

**Inputs and outputs:**

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(...)
result = instance.account_info()
```

**Lifecycle context:** This callable participates in `MetaTrader5Terminal`: Load and serialize one exact-account MetaTrader5 Python terminal session. Related public lifecycle methods: {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.close`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Close the managed terminal session and release its process-wide binding.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.close` · **Source:** [integrations/mt5/native_api.py:396](../../../../integrations/mt5/native_api.py#L396)

**Observed usage:**

1. [test fixture: `test_native_terminal_connects_to_requested_identity_and_forwards_api`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L127)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        ("/opt/mt5/terminal64.exe",),
        {"login": 123, "password": _TEST_CRED, "server": "Demo", "timeout": 12_000},
    )
    assert terminal.symbol_info("EURUSD") == ("symbol", "EURUSD")
    assert terminal.history_orders_get(10, 20) == ("history_orders", 10, 20)
    terminal.close()
    assert module.shutdown_calls == 1
```

2. [test fixture: `test_native_terminal_rechecks_identity_before_each_api_call`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L170)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_terminal_rechecks_identity_before_each_api_call() -> None:
    module = FakeMetaTrader5()
    terminal = MetaTrader5Terminal.connect(
        123, password=_TEST_CRED, server="Demo", api_module=module
    )
    try:
        module.account = SimpleNamespace(login=456, server="Demo")
        with pytest.raises(BrokerError, match="identity changed"):
            terminal.positions_get()
    finally:
        terminal.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.connect`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Connect to an explicitly named account without accepting terminal defaults.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect` · **Source:** [integrations/mt5/native_api.py:175](../../../../integrations/mt5/native_api.py#L175)

**Inputs and outputs:**

- **Args:**

  ```text
  login: Positive numeric account login.
  password: Account password supplied by the caller's secret resolver.
  server: Exact broker server name.
  terminal_path: Optional terminal executable path.
  timeout_ms: Positive connection timeout in milliseconds.
  api_module: Injected vendor module for synthetic tests; production loads MetaTrader5.
  ```

- **Returns:**

  ```text
  A session whose active account and server matched the requested identity.
  ```

- **Raises:**

  ```text
  BrokerError: If the vendor API is unavailable, the session cannot initialize, or
      the terminal reports a different account.
  ValueError: If the requested identity or timeout is malformed.
  ```

**Observed usage:**

1. [test fixture: `test_native_terminal_connects_to_requested_identity_and_forwards_api`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L112)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_terminal_connects_to_requested_identity_and_forwards_api() -> None:
    module = FakeMetaTrader5()
    terminal = MetaTrader5Terminal.connect(
        123,
        password=_TEST_CRED,
        server="Demo",
        terminal_path="/opt/mt5/terminal64.exe",
        timeout_ms=12_000,
        api_module=module,
    )

    assert module.initialize_call == (
        ("/opt/mt5/terminal64.exe",),
        {"login": 123, "password": _TEST_CRED, "server": "Demo", "timeout": 12_000},
    )
# … caller assertions omitted …
```

2. [test fixture: `test_native_terminal_rejects_account_or_server_mismatch_and_shuts_down`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L136)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_terminal_rejects_account_or_server_mismatch_and_shuts_down() -> None:
    module = FakeMetaTrader5()
    module.account = SimpleNamespace(login=456, server="Other")

    with pytest.raises(BrokerError, match="identity"):
        MetaTrader5Terminal.connect(123, password=_TEST_CRED, server="Demo", api_module=module)

    assert module.shutdown_calls == 1
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.history_deals_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Return historical deals in a provider time interval.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get` · **Source:** [integrations/mt5/native_api.py:358](../../../../integrations/mt5/native_api.py#L358)

**Inputs and outputs:**

- **Args:**

  ```text
  start: Value for ``start`` (Any).
  end: Value for ``end`` (Any).
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(...)
result = instance.history_deals_get(start=..., end=...)
```

**Lifecycle context:** This callable participates in `MetaTrader5Terminal`: Load and serialize one exact-account MetaTrader5 Python terminal session. Related public lifecycle methods: {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.history_orders_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Return historical orders in a provider time interval.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get` · **Source:** [integrations/mt5/native_api.py:346](../../../../integrations/mt5/native_api.py#L346)

**Inputs and outputs:**

- **Args:**

  ```text
  start: Value for ``start`` (Any).
  end: Value for ``end`` (Any).
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Observed usage:**

1. [test fixture: `test_native_terminal_connects_to_requested_identity_and_forwards_api`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L126)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert module.initialize_call == (
        ("/opt/mt5/terminal64.exe",),
        {"login": 123, "password": _TEST_CRED, "server": "Demo", "timeout": 12_000},
    )
    assert terminal.symbol_info("EURUSD") == ("symbol", "EURUSD")
    assert terminal.history_orders_get(10, 20) == ("history_orders", 10, 20)
    terminal.close()
    assert module.shutdown_calls == 1
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.order_check`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Check one provider-native order request after checking account identity.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.order_check` · **Source:** [integrations/mt5/native_api.py:381](../../../../integrations/mt5/native_api.py#L381)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Value for ``request`` (dict[str, Any]).
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(...)
result = instance.order_check(request=...)
```

**Lifecycle context:** This callable participates in `MetaTrader5Terminal`: Load and serialize one exact-account MetaTrader5 Python terminal session. Related public lifecycle methods: {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.order_send`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Send one provider-native order request after checking account identity.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.order_send` · **Source:** [integrations/mt5/native_api.py:370](../../../../integrations/mt5/native_api.py#L370)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Value for ``request`` (dict[str, Any]).
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(...)
result = instance.order_send(request=...)
```

**Lifecycle context:** This callable participates in `MetaTrader5Terminal`: Load and serialize one exact-account MetaTrader5 Python terminal session. Related public lifecycle methods: {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.orders_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Return active orders matching provider filters.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get` · **Source:** [integrations/mt5/native_api.py:335](../../../../integrations/mt5/native_api.py#L335)

**Inputs and outputs:**

- **Args:**

  ```text
  **kwargs: Keyword arguments forwarded to the underlying call.
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(...)
result = instance.orders_get(**kwargs)
```

**Lifecycle context:** This callable participates in `MetaTrader5Terminal`: Load and serialize one exact-account MetaTrader5 Python terminal session. Related public lifecycle methods: {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.positions_get`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Return open positions matching provider filters.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get` · **Source:** [integrations/mt5/native_api.py:324](../../../../integrations/mt5/native_api.py#L324)

**Inputs and outputs:**

- **Args:**

  ```text
  **kwargs: Keyword arguments forwarded to the underlying call.
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Observed usage:**

1. [test fixture: `test_native_terminal_rechecks_identity_before_each_api_call`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L168)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_native_terminal_rechecks_identity_before_each_api_call() -> None:
    module = FakeMetaTrader5()
    terminal = MetaTrader5Terminal.connect(
        123, password=_TEST_CRED, server="Demo", api_module=module
    )
    try:
        module.account = SimpleNamespace(login=456, server="Demo")
        with pytest.raises(BrokerError, match="identity changed"):
            terminal.positions_get()
    finally:
        terminal.close()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.shutdown`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Close the terminal session through the generic MT5 adapter contract.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.shutdown` · **Source:** [integrations/mt5/native_api.py:392](../../../../integrations/mt5/native_api.py#L392)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(...)
result = instance.shutdown()
```

**Lifecycle context:** This callable participates in `MetaTrader5Terminal`: Load and serialize one exact-account MetaTrader5 Python terminal session. Related public lifecycle methods: {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.symbol_info`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Return terminal metadata for one provider symbol.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info` · **Source:** [integrations/mt5/native_api.py:302](../../../../integrations/mt5/native_api.py#L302)

**Inputs and outputs:**

- **Args:**

  ```text
  symbol: Canonical or provider instrument symbol.
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Observed usage:**

1. [test fixture: `test_native_terminal_connects_to_requested_identity_and_forwards_api`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L125)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    assert module.initialize_call == (
        ("/opt/mt5/terminal64.exe",),
        {"login": 123, "password": _TEST_CRED, "server": "Demo", "timeout": 12_000},
    )
    assert terminal.symbol_info("EURUSD") == ("symbol", "EURUSD")
    assert terminal.history_orders_get(10, 20) == ("history_orders", 10, 20)
    terminal.close()
    assert module.shutdown_calls == 1
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `MetaTrader5Terminal.symbol_info_tick`

**Kind:** method · **Status:** stable · **Owner:** `integrations.mt5.native_api`

**Purpose:** Return the latest quote for one provider symbol.

**Exact API:** {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick` · **Source:** [integrations/mt5/native_api.py:313](../../../../integrations/mt5/native_api.py#L313)

**Inputs and outputs:**

- **Args:**

  ```text
  symbol: Canonical or provider instrument symbol.
  ```

- **Returns:**

  ```text
  Result value (Any).
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = MetaTrader5Terminal(...)
result = instance.symbol_info_tick(symbol=...)
```

**Lifecycle context:** This callable participates in `MetaTrader5Terminal`: Load and serialize one exact-account MetaTrader5 Python terminal session. Related public lifecycle methods: {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.connect`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.account_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.symbol_info_tick`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.positions_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_orders_get`, {py:obj}`integrations.mt5.native_api.MetaTrader5Terminal.history_deals_get`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
