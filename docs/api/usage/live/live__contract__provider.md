# Live runtime · `contract.provider`

This page contains 26 public callable records owned by `live.contract.provider`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `BrokerCapabilities`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Provider operations explicitly supported by one account connection.

**Exact API:** {py:obj}`live.contract.provider.BrokerCapabilities` · **Source:** [live/contract/provider.py:200](../../../../live/contract/provider.py#L200)

**Observed usage:**

1. [test fixture: `_profile`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L133)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                provider_min_quantity=Decimal("4"),
                provider_exchange="CME",
                provider_contract_id=6179201,
            ),
        ),
        capabilities=BrokerCapabilities(
            order_kinds=frozenset({OrderKind.MARKET, OrderKind.LIMIT}),
            market_data_channels=frozenset({"l1"}),
            sequence_scope="account-symbol-channel",
            sequence_reset_semantics="connection-epoch",
            request_limit_per_second=10,
            session_policy_id="test-session",
            quotes=True,
            reconciliation=True,
            client_order_lookup=False,
            execution_finality=True,
            reduce_only=False,
            protective_orders=False,
            partial_fill_protection=False,
        ),
        enabled=True,
        provider_conformance_sha256="a" * 64,
        account_certification_sha256="b" * 64,
        capability_evidence_sha256="c" * 64,
        market_data_entitlement_verified=True,
# … caller assertions omitted …
```

2. [test fixture: `_profile`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L133)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            CredentialRef("password", "RITHMIC_PASSWORD"),
        ),
        instruments=(
            InstrumentRoute("NQ", "NQZ6", Decimal("0.25"), Decimal("2"), provider_exchange="CME"),
        ),
        capabilities=BrokerCapabilities(
            frozenset({OrderKind.MARKET, OrderKind.LIMIT}),
            frozenset(),
            "account",
            "reset",
            1,
            "session",
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        ),
        enabled=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        provider_conformance_sha256="a" * 64,
        account_certification_sha256="b" * 64,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerProfile`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Bind provider, environment, exact account, instruments, secrets, and policy.

**Exact API:** {py:obj}`live.contract.provider.BrokerProfile` · **Source:** [live/contract/provider.py:256](../../../../live/contract/provider.py#L256)

**Observed usage:**

1. [test fixture: `_profile`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L106)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _profile(*, account_id: str = "DU123") -> BrokerProfile:
    return BrokerProfile(
        profile_id="ibkr-test",
        provider_id="ibkr",
        account_class=ProviderAccountClass.FUTURES,
        environment=ProviderEnvironment.SIMULATED,
        scope=BrokerScope("ibkr", account_id),
        api_version="ib_async-3.1.0",
        adapter_version="test",
        routing_realm="paper",
        instrument_map_revision="route-1",
        firm_id=None,
        program_id=None,
        jurisdiction=None,
        platform=None,
        credential_refs=(CredentialRef("session", "QRL_IBKR_SESSION"),),
        instruments=(
            InstrumentRoute(
                "ES",
                "ESM7",
                Decimal("0.25"),
                Decimal("2"),
                provider_quantity_step=Decimal("2"),
                provider_min_quantity=Decimal("4"),
                provider_exchange="CME",
                provider_contract_id=6179201,
            ),
        ),
        capabilities=BrokerCapabilities(
            order_kinds=frozenset({OrderKind.MARKET, OrderKind.LIMIT}),
            market_data_channels=frozenset({"l1"}),
            sequence_scope="account-symbol-channel",
            sequence_reset_semantics="connection-epoch",
            request_limit_per_second=10,
            session_policy_id="test-session",
            quotes=True,
            reconciliation=True,
            client_order_lookup=False,
            execution_finality=True,
            reduce_only=False,
            protective_orders=False,
            partial_fill_protection=False,
        ),
        enabled=True,
        provider_conformance_sha256="a" * 64,
        account_certification_sha256="b" * 64,
        capability_evidence_sha256="c" * 64,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        provider_settings=(
            ("account_currency", "USD"),
            ("client_id", "7"),
            ("host", "127.0.0.1"),
            ("port", "7497"),
        ),
    )
```

2. [test fixture: `_profile`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L162)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ("app_version", "1"),
            ("url", "example.invalid:443"),
        ),
    )
    values.update(overrides)
    return BrokerProfile(**values)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerProviderRegistry`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Resolve each profile to its exact registered provider factory.

**Exact API:** {py:obj}`live.contract.provider.BrokerProviderRegistry` · **Source:** [live/contract/provider.py:706](../../../../live/contract/provider.py#L706)

**Observed usage:**

1. [test fixture: `test_registry_resolves_secret_references_and_has_no_provider_fallback`](../../../../tests/unit/live/test_provider_profiles.py#L320)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_registry_resolves_secret_references_and_has_no_provider_fallback() -> None:
    profile = _profile()
    captured: dict[str, object] = {}
    registry = BrokerProviderRegistry(profile_evidence_check=lambda _: None)

    def factory(bound_profile: BrokerProfile, credentials: Mapping[str, str]) -> FakeBroker:
        captured["profile"] = bound_profile
        captured["credentials"] = dict(credentials)
        return FakeBroker(bound_profile.scope, ("ESM7",))
# … caller assertions omitted …
```

2. [test fixture: `test_registry_selects_multiple_provider_factories_from_each_exact_profile`](../../../../tests/unit/live/test_provider_profiles.py#L348)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        profile_id="rithmic-es",
        scope=BrokerScope("rithmic", "R-17"),
        instruments=(replace(rithmic_base.instruments[0], provider_exchange="CME"),),
    )
    selected: list[str] = []
    registry = BrokerProviderRegistry(profile_evidence_check=lambda _: None)

    def ibkr_factory(profile: BrokerProfile, _: Mapping[str, str]) -> FakeBroker:
        selected.append(profile.provider_id)
        return FakeBroker(profile.scope, ("ESM7",))

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `CredentialRef`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Name one secret field and its environment-variable reference.

**Exact API:** {py:obj}`live.contract.provider.CredentialRef` · **Source:** [live/contract/provider.py:129](../../../../live/contract/provider.py#L129)

**Observed usage:**

1. [test fixture: `_profile`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L120)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        instrument_map_revision="route-1",
        firm_id=None,
        program_id=None,
        jurisdiction=None,
        platform=None,
        credential_refs=(CredentialRef("session", "QRL_IBKR_SESSION"),),
        instruments=(
            InstrumentRoute(
                "ES",
                "ESM7",
                Decimal("0.25"),
# … caller assertions omitted …
```

2. [test fixture: `_profile`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L127)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        firm_id=None,
        program_id=None,
        jurisdiction=None,
        platform=None,
        credential_refs=(
            CredentialRef("user", "RITHMIC_USER"),
            CredentialRef("password", "RITHMIC_PASSWORD"),
        ),
        instruments=(
            InstrumentRoute("NQ", "NQZ6", Decimal("0.25"), Decimal("2"), provider_exchange="CME"),
        ),
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `InstrumentRoute`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Map one runtime instrument name to a provider's exact symbol.

**Exact API:** {py:obj}`live.contract.provider.InstrumentRoute` · **Source:** [live/contract/provider.py:147](../../../../live/contract/provider.py#L147)

**Observed usage:**

1. [test fixture: `_profile`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L122)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        program_id=None,
        jurisdiction=None,
        platform=None,
        credential_refs=(CredentialRef("session", "QRL_IBKR_SESSION"),),
        instruments=(
            InstrumentRoute(
                "ES",
                "ESM7",
                Decimal("0.25"),
                Decimal("2"),
                provider_quantity_step=Decimal("2"),
                provider_min_quantity=Decimal("4"),
                provider_exchange="CME",
                provider_contract_id=6179201,
            ),
        ),
        capabilities=BrokerCapabilities(
            order_kinds=frozenset({OrderKind.MARKET, OrderKind.LIMIT}),
            market_data_channels=frozenset({"l1"}),
            sequence_scope="account-symbol-channel",
# … caller assertions omitted …
```

2. [test fixture: `_profile`](../../../../tests/unit/integrations/rithmic/test_rithmic_native_client.py#L131)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        credential_refs=(
            CredentialRef("user", "RITHMIC_USER"),
            CredentialRef("password", "RITHMIC_PASSWORD"),
        ),
        instruments=(
            InstrumentRoute("NQ", "NQZ6", Decimal("0.25"), Decimal("2"), provider_exchange="CME"),
        ),
        capabilities=BrokerCapabilities(
            frozenset({OrderKind.MARKET, OrderKind.LIMIT}),
            frozenset(),
            "account",
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ProviderAccountClass`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Account contract that determines the policy profile required.

**Exact API:** {py:obj}`live.contract.provider.ProviderAccountClass` · **Source:** [live/contract/provider.py:41](../../../../live/contract/provider.py#L41)

**Observed usage:**

1. [production caller: `from_mapping`](../../../../live/contract/provider.py#L602)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            ):
                raise ValueError("broker profile entries contain unsupported fields")
            return cls(
                profile_id=_required_text(values, "profile_id"),
                provider_id=_required_text(values, "provider_id"),
                account_class=ProviderAccountClass(_required_text(values, "account_class")),
                environment=ProviderEnvironment(_required_text(values, "environment")),
                scope=BrokerScope(
                    _required_text(values, "provider_id"), _required_text(values, "account_id")
                ),
                api_version=_required_text(values, "api_version"),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ProviderEnvironment`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Provider environment selected by an explicit account profile.

**Exact API:** {py:obj}`live.contract.provider.ProviderEnvironment` · **Source:** [live/contract/provider.py:48](../../../../live/contract/provider.py#L48)

**Observed usage:**

1. [production caller: `from_mapping`](../../../../live/contract/provider.py#L603)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                raise ValueError("broker profile entries contain unsupported fields")
            return cls(
                profile_id=_required_text(values, "profile_id"),
                provider_id=_required_text(values, "provider_id"),
                account_class=ProviderAccountClass(_required_text(values, "account_class")),
                environment=ProviderEnvironment(_required_text(values, "environment")),
                scope=BrokerScope(
                    _required_text(values, "provider_id"), _required_text(values, "account_id")
                ),
                api_version=_required_text(values, "api_version"),
                adapter_version=_required_text(values, "adapter_version"),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ProviderKind`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Built-in broker or terminal adapter keys.

**Exact API:** {py:obj}`live.contract.provider.ProviderKind` · **Source:** [live/contract/provider.py:31](../../../../live/contract/provider.py#L31)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = ProviderKind(...)
```

**Lifecycle context:** Built-in broker or terminal adapter keys.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter`

**Kind:** class · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Enforce provider account identity, instrument routes, and declared capabilities.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter` · **Source:** [live/contract/provider.py:822](../../../../live/contract/provider.py#L822)

**Observed usage:**

1. [test fixture: `test_native_capabilities_prevent_profile_overclaim`](../../../../tests/unit/integrations/ibkr/test_ibkr_native_client.py#L345)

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

2. [test fixture: `test_profiled_adapter_enforces_scope_capability_and_symbol_routes`](../../../../tests/unit/live/test_provider_profiles.py#L161)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profiled_adapter_enforces_scope_capability_and_symbol_routes() -> None:
    profile = _profile()
    client = FakeBroker(profile.scope, ("ESM7",))
    broker = ScopedBrokerAdapter(profile, client)

    intent = OrderIntent(
        "client-1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=profile.scope
    )
    assert broker.submit(intent) == "broker-1"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `broker_profile_from_config`

**Kind:** function · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Resolve one exact profile from canonical configuration.

**Exact API:** {py:obj}`live.contract.provider.broker_profile_from_config` · **Source:** [live/contract/provider.py:788](../../../../live/contract/provider.py#L788)

**Inputs and outputs:**

- **Args:**

  ```text
  config: Resolved application configuration.
  profile_id: Explicit name under ``broker_providers.profiles``. When omitted,
      ``default_profile_id`` must name one profile.
  ```

- **Returns:**

  ```text
  Validated account profile with no secret values loaded.
  ```

- **Raises:**

  ```text
  ValueError: If the profile is absent or malformed.
  ```

**Observed usage:**

1. [test fixture: `test_profile_loader_reads_dynamic_config_without_exposing_credentials`](../../../../tests/unit/live/test_provider_profiles.py#L422)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "protective_orders": False,
            "partial_fill_protection": False,
        },
        "enabled": False,
    }
    loaded = broker_profile_from_config(
        {"broker_providers": {"profiles": {"dev-es": values}}}, "dev-es"
    )
    assert loaded == BrokerProfile.from_mapping(values)
    assert loaded.provider_setting("account_spec") == "trader-x"
    assert loaded.provider_setting("api_url") == "https://demo.invalid"
    assert (
        broker_profile_from_config(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerProfile.from_mapping`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Parse one profile mapping from the canonical YAML configuration.

**Exact API:** {py:obj}`live.contract.provider.BrokerProfile.from_mapping` · **Source:** [live/contract/provider.py:477](../../../../live/contract/provider.py#L477)

**Inputs and outputs:**

- **Args:**

  ```text
  values: Profile fields from ``config/base/default.yaml``.
  ```

- **Returns:**

  ```text
  A fully validated immutable broker profile.
  ```

**Observed usage:**

1. [test fixture: `test_profile_loader_accepts_provider_volume_constraints`](../../../../tests/unit/integrations/mt5/test_live_adapter.py#L225)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "partial_fill_protection": False,
        },
        "enabled": False,
    }

    profile = BrokerProfile.from_mapping(profile_values)
    route = profile.instruments[0]
    assert route.provider_quantity_step == Decimal("0.1")
    assert route.provider_min_quantity == Decimal("0.1")

    api = FakeApi()
# … caller assertions omitted …
```

2. [test fixture: `_profile`](../../../../tests/unit/integrations/mt5/test_native_terminal.py#L55)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _profile(*, enabled: bool = True) -> BrokerProfile:
    digest = "a" * 64
    return BrokerProfile.from_mapping(
        {
            "profile_id": "ftmo-demo",
            "provider_id": "mt5_terminal",
            "account_id": "123",
            "account_class": "cfd",
            "environment": "demo",
            "api_version": "MetaTrader5-5.0.5260",
            "adapter_version": "1",
            "routing_realm": "Demo",
            "instrument_map_revision": "1",
            "firm_id": "ftmo",
            "program_id": "challenge",
            "jurisdiction": "GB",
            "platform": "mt5",
            "policy_profile_id": "ftmo-unverified-v1",
            "credential_refs": [{"field": "password", "env_var": "MT5_PASSWORD"}],
            "instruments": [
                {
                    "symbol": "US100",
                    "provider_symbol": "USTEC",
                    "price_tick": "0.1",
                    "provider_quantity_per_lot": "1",
                    "provider_quantity_step": "0.01",
                    "provider_min_quantity": "0.01",
                }
            ],
            "capabilities": {
                "order_kinds": ["market", "limit"],
                "market_data_channels": ["l1"],
                "sequence_scope": "account-symbol-channel",
                "sequence_reset_semantics": "connection-epoch",
                "request_limit_per_second": 10,
                "session_policy_id": "demo-hours-v1",
                "quotes": True,
                "reconciliation": False,
                "client_order_lookup": False,
                "execution_finality": False,
                "reduce_only": False,
                "protective_orders": False,
                "partial_fill_protection": False,
            },
            "enabled": enabled,
            "provider_conformance_sha256": digest if enabled else None,
            "account_certification_sha256": digest if enabled else None,
            "capability_evidence_sha256": digest if enabled else None,
            "market_data_entitlement_verified": enabled,
            "order_api_entitlement_verified": enabled,
        }
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerProfile.identity_sha256`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Return the content identity of all non-secret routing and capability fields.

**Exact API:** {py:obj}`live.contract.provider.BrokerProfile.identity_sha256` · **Source:** [live/contract/provider.py:405](../../../../live/contract/provider.py#L405)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 digest of the canonical profile payload.
  ```

**Observed usage:**

1. [test fixture: `test_profile_identity_binds_provider_quantity_step_and_minimum`](../../../../tests/unit/live/test_provider_profiles.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profile_identity_binds_provider_quantity_step_and_minimum() -> None:
    profile = _profile()
    route = replace(
        profile.instruments[0],
        provider_quantity_step=Decimal("0.25"),
        provider_min_quantity=Decimal("0.5"),
    )

    assert replace(profile, instruments=(route,)).identity_sha256 != profile.identity_sha256
```

2. [test fixture: `test_provider_route_native_identifiers_load_from_config_and_bind_identity`](../../../../tests/unit/live/test_provider_profiles.py#L498)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "enabled": False,
    }
    profile = BrokerProfile.from_mapping(values)
    assert profile.instruments[0].provider_exchange == "CME"
    assert (
        profile.identity_sha256
        != replace(
            profile, instruments=(replace(profile.instruments[0], provider_exchange="NYMEX"),)
        ).identity_sha256
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerProfile.provider_setting`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Return one non-secret provider-specific setting by its canonical key.

**Exact API:** {py:obj}`live.contract.provider.BrokerProfile.provider_setting` · **Source:** [live/contract/provider.py:691](../../../../live/contract/provider.py#L691)

**Inputs and outputs:**

- **Args:**

  ```text
  name: Configuration setting or field name.
  ```

- **Returns:**

  ```text
  Result value (str | None).
  ```

**Observed usage:**

1. [test fixture: `test_profile_loader_reads_dynamic_config_without_exposing_credentials`](../../../../tests/unit/live/test_provider_profiles.py#L426)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    }
    loaded = broker_profile_from_config(
        {"broker_providers": {"profiles": {"dev-es": values}}}, "dev-es"
    )
    assert loaded == BrokerProfile.from_mapping(values)
    assert loaded.provider_setting("account_spec") == "trader-x"
    assert loaded.provider_setting("api_url") == "https://demo.invalid"
    assert (
        broker_profile_from_config(
            {"broker_providers": {"default_profile_id": "dev-es", "profiles": {"dev-es": values}}}
        )
# … caller assertions omitted …
```

2. [production caller: `account_spec_from_profile`](../../../../integrations/tradovate/adapter.py#L283)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def account_spec_from_profile(profile: BrokerProfile) -> str:
    if profile.provider_id != ProviderKind.TRADOVATE:
        raise ValueError("Tradovate adapter requires a Tradovate broker profile")
    account_spec = profile.provider_setting("account_spec")
    if account_spec is None:
        raise ValueError("Tradovate profile requires an exact account_spec setting")
    return account_spec
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerProviderRegistry.build`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Build the exact enabled provider/account adapter with referenced secrets.

**Exact API:** {py:obj}`live.contract.provider.BrokerProviderRegistry.build` · **Source:** [live/contract/provider.py:740](../../../../live/contract/provider.py#L740)

**Inputs and outputs:**

- **Args:**

  ```text
  profile: Validated profile for one exact account.
  resolve_secret: Resolver from environment-variable reference to secret value.
  ```

- **Returns:**

  ```text
  Adapter enforcing the profile's account identity, symbol map, and capabilities.
  ```

- **Raises:**

  ```text
  BrokerError: If the profile is disabled, provider is unregistered, or credentials fail.
  ```

**Observed usage:**

1. [test fixture: `test_registry_resolves_secret_references_and_has_no_provider_fallback`](../../../../tests/unit/live/test_provider_profiles.py#L328)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        captured["profile"] = bound_profile
        captured["credentials"] = dict(credentials)
        return FakeBroker(bound_profile.scope, ("ESM7",))

    registry.register(ProviderKind.IBKR, factory)
    broker = registry.build(profile, lambda name: {"QRL_TEST_TOKEN": "synthetic-only"}[name])
    assert isinstance(broker, ScopedBrokerAdapter)
    assert captured["profile"] is profile
    assert captured["credentials"] == {"token": "synthetic-only"}

    missing = BrokerProviderRegistry(profile_evidence_check=lambda _: None)
# … caller assertions omitted …
```

2. [test fixture: `test_registry_selects_multiple_provider_factories_from_each_exact_profile`](../../../../tests/unit/live/test_provider_profiles.py#L360)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        selected.append(profile.provider_id)
        return FakeBroker(profile.scope, ("ESM7",))

    registry.register(ProviderKind.IBKR, ibkr_factory)
    registry.register(ProviderKind.RITHMIC, rithmic_factory)
    ibkr = registry.build(ibkr_profile, lambda _: "synthetic-only")
    rithmic = registry.build(rithmic_profile, lambda _: "synthetic-only")

    assert ibkr.profile is ibkr_profile
    assert rithmic.profile is rithmic_profile
    assert selected == ["ibkr", "rithmic"]
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `BrokerProviderRegistry.register`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Register one provider factory under an exact provider identifier.

**Exact API:** {py:obj}`live.contract.provider.BrokerProviderRegistry.register` · **Source:** [live/contract/provider.py:724](../../../../live/contract/provider.py#L724)

**Inputs and outputs:**

- **Args:**

  ```text
  provider_id: Provider key used by account profiles.
  factory: Factory that constructs the provider-specific transport adapter.
  ```

- **Raises:**

  ```text
  ValueError: If the identifier or factory is invalid, or the provider is already
      registered.
  ```

**Observed usage:**

1. [test fixture: `test_registry_resolves_secret_references_and_has_no_provider_fallback`](../../../../tests/unit/live/test_provider_profiles.py#L327)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    def factory(bound_profile: BrokerProfile, credentials: Mapping[str, str]) -> FakeBroker:
        captured["profile"] = bound_profile
        captured["credentials"] = dict(credentials)
        return FakeBroker(bound_profile.scope, ("ESM7",))

    registry.register(ProviderKind.IBKR, factory)
    broker = registry.build(profile, lambda name: {"QRL_TEST_TOKEN": "synthetic-only"}[name])
    assert isinstance(broker, ScopedBrokerAdapter)
    assert captured["profile"] is profile
    assert captured["credentials"] == {"token": "synthetic-only"}

# … caller assertions omitted …
```

2. [test fixture: `test_registry_selects_multiple_provider_factories_from_each_exact_profile`](../../../../tests/unit/live/test_provider_profiles.py#L358)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    def rithmic_factory(profile: BrokerProfile, _: Mapping[str, str]) -> FakeBroker:
        selected.append(profile.provider_id)
        return FakeBroker(profile.scope, ("ESM7",))

    registry.register(ProviderKind.IBKR, ibkr_factory)
    registry.register(ProviderKind.RITHMIC, rithmic_factory)
    ibkr = registry.build(ibkr_profile, lambda _: "synthetic-only")
    rithmic = registry.build(rithmic_profile, lambda _: "synthetic-only")

    assert ibkr.profile is ibkr_profile
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.account`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Read account values only from the profile's exact broker scope.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.account` · **Source:** [live/contract/provider.py:994](../../../../live/contract/provider.py#L994)

**Inputs and outputs:**

- **Returns:**

  ```text
  The normalized account snapshot for the configured scope.
  ```

**Observed usage:**

1. [test fixture: `test_profiled_adapter_enforces_declared_request_rate_limit`](../../../../tests/unit/live/test_provider_profiles.py#L727)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profiled_adapter_enforces_declared_request_rate_limit() -> None:
    base = _profile()
    profile = replace(
        base,
        capabilities=replace(base.capabilities, request_limit_per_second=1),
    )
    broker = ScopedBrokerAdapter(profile, FakeBroker(profile.scope, ("ESM7",)))
    assert broker.poll_quotes()
    with pytest.raises(BrokerError, match="rate limit"):
        broker.account()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.cancel`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Cancel an order through the selected account adapter.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.cancel` · **Source:** [live/contract/provider.py:909](../../../../live/contract/provider.py#L909)

**Inputs and outputs:**

- **Args:**

  ```text
  broker_order_id: Provider order identifier previously returned by submit.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = ScopedBrokerAdapter(...)
result = instance.cancel(broker_order_id=...)
```

**Lifecycle context:** This callable participates in `ScopedBrokerAdapter`: Enforce provider account identity, instrument routes, and declared capabilities. Related public lifecycle methods: {py:obj}`live.contract.provider.ScopedBrokerAdapter.submit`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.cancel`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_quotes`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_reports`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.lookup_client_order`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_executions`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.positions`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.account`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.close`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Close the provider adapter when its implementation exposes lifecycle cleanup.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.close` · **Source:** [live/contract/provider.py:1063](../../../../live/contract/provider.py#L1063)

**Observed usage:**

1. [test fixture: `test_profiled_adapter_preserves_transport_failures_and_closes_driver`](../../../../tests/unit/live/test_provider_profiles.py#L301)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profiled_adapter_preserves_transport_failures_and_closes_driver() -> None:
    profile = _profile()
    client = FakeBroker(profile.scope, ("ESM7",))
    client.fail_submit = True
    broker = ScopedBrokerAdapter(profile, client)
    intent = OrderIntent(
        "transport-failure", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=profile.scope
    )
    with pytest.raises(BrokerError, match="synthetic transport failure"):
        broker.submit(intent)
    broker.close()
    assert client.closed
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.heartbeat_ns`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Return the provider heartbeat timestamp after validating its type and range.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.heartbeat_ns` · **Source:** [live/contract/provider.py:1005](../../../../live/contract/provider.py#L1005)

**Inputs and outputs:**

- **Returns:**

  ```text
  Last successful provider receive timestamp in UTC nanoseconds.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = ScopedBrokerAdapter(...)
result = instance.heartbeat_ns()
```

**Lifecycle context:** This callable participates in `ScopedBrokerAdapter`: Enforce provider account identity, instrument routes, and declared capabilities. Related public lifecycle methods: {py:obj}`live.contract.provider.ScopedBrokerAdapter.submit`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.cancel`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_quotes`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_reports`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.lookup_client_order`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_executions`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.positions`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.account`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.lookup_client_order`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Resolve one idempotency key only when the exact driver declares support.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.lookup_client_order` · **Source:** [live/contract/provider.py:943](../../../../live/contract/provider.py#L943)

**Inputs and outputs:**

- **Args:**

  ```text
  client_order_id: Stable idempotency key assigned before submission.
  ```

- **Returns:**

  ```text
  The matching account-scoped report, or ``None`` when not found.
  ```

**Observed usage:**

1. [test fixture: `test_profiled_adapter_enforces_scope_capability_and_symbol_routes`](../../../../tests/unit/live/test_provider_profiles.py#L172)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert client.sent[0].symbol == "ESM7"
    assert client.sent[0].scope == profile.scope
    assert broker.poll_quotes()[0].symbol == "ES"
    assert broker.positions()[0].symbol == "ES"
    assert broker.reconciliation_snapshot(1, 2).positions[0].symbol == "ES"
    lookup = broker.lookup_client_order("client-1")
    assert lookup is not None
    assert lookup.client_order_id == "client-1"

    with pytest.raises(BrokerError, match="scope"):
        broker.submit(OrderIntent("wrong-scope", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10))
# … caller assertions omitted …
```

2. [test fixture: `test_profile_enforces_reduce_only_and_client_order_lookup_capabilities`](../../../../tests/unit/live/test_provider_profiles.py#L674)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    without_lookup = replace(
        profile,
        capabilities=replace(profile.capabilities, client_order_lookup=False),
    )
    with pytest.raises(BrokerError, match="does not support client-order lookup"):
        ScopedBrokerAdapter(
            without_lookup, FakeBroker(profile.scope, ("ESM7",))
        ).lookup_client_order("client-1")
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.poll_executions`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Read fills and convert mapped provider symbols to runtime symbols.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_executions` · **Source:** [live/contract/provider.py:969](../../../../live/contract/provider.py#L969)

**Inputs and outputs:**

- **Returns:**

  ```text
  Account-scoped execution rows with runtime instrument names.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = ScopedBrokerAdapter(...)
result = instance.poll_executions()
```

**Lifecycle context:** This callable participates in `ScopedBrokerAdapter`: Enforce provider account identity, instrument routes, and declared capabilities. Related public lifecycle methods: {py:obj}`live.contract.provider.ScopedBrokerAdapter.submit`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.cancel`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_quotes`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_reports`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.lookup_client_order`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_executions`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.positions`, {py:obj}`live.contract.provider.ScopedBrokerAdapter.account`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.poll_quotes`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Read quotes and convert provider symbols to configured runtime symbols.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_quotes` · **Source:** [live/contract/provider.py:918](../../../../live/contract/provider.py#L918)

**Inputs and outputs:**

- **Returns:**

  ```text
  Quotes mapped to canonical runtime instrument names.
  ```

**Observed usage:**

1. [test fixture: `test_profiled_adapter_enforces_scope_capability_and_symbol_routes`](../../../../tests/unit/live/test_provider_profiles.py#L169)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "client-1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=profile.scope
    )
    assert broker.submit(intent) == "broker-1"
    assert client.sent[0].symbol == "ESM7"
    assert client.sent[0].scope == profile.scope
    assert broker.poll_quotes()[0].symbol == "ES"
    assert broker.positions()[0].symbol == "ES"
    assert broker.reconciliation_snapshot(1, 2).positions[0].symbol == "ES"
    lookup = broker.lookup_client_order("client-1")
    assert lookup is not None
    assert lookup.client_order_id == "client-1"
# … caller assertions omitted …
```

2. [test fixture: `test_profiled_adapter_enforces_declared_request_rate_limit`](../../../../tests/unit/live/test_provider_profiles.py#L725)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profiled_adapter_enforces_declared_request_rate_limit() -> None:
    base = _profile()
    profile = replace(
        base,
        capabilities=replace(base.capabilities, request_limit_per_second=1),
    )
    broker = ScopedBrokerAdapter(profile, FakeBroker(profile.scope, ("ESM7",)))
    assert broker.poll_quotes()
    with pytest.raises(BrokerError, match="rate limit"):
        broker.account()
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.poll_reports`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Read order reports after checking every report belongs to this account.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.poll_reports` · **Source:** [live/contract/provider.py:932](../../../../live/contract/provider.py#L932)

**Inputs and outputs:**

- **Returns:**

  ```text
  Account-scoped normalized order reports.
  ```

**Observed usage:**

1. [test fixture: `test_profiled_adapter_rejects_foreign_account_rows_and_incomplete_snapshot`](../../../../tests/unit/live/test_provider_profiles.py#L248)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profiled_adapter_rejects_foreign_account_rows_and_incomplete_snapshot() -> None:
    profile = _profile()
    wrong_scope = BrokerScope("ibkr", "another-account")
    broker = ScopedBrokerAdapter(profile, FakeBroker(wrong_scope, ("ESM7",)))
    with pytest.raises(BrokerError, match="account scope"):
        broker.poll_reports()

    client = FakeBroker(profile.scope, ("ESM7",))
    client.snapshot = BrokerSnapshot(
        request_id="snapshot-incomplete",
        scope=profile.scope,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.positions`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Read positions after enforcing scope and instrument identity.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.positions` · **Source:** [live/contract/provider.py:983](../../../../live/contract/provider.py#L983)

**Inputs and outputs:**

- **Returns:**

  ```text
  Current positions mapped to runtime instrument names.
  ```

**Observed usage:**

1. [test fixture: `test_profiled_adapter_enforces_scope_capability_and_symbol_routes`](../../../../tests/unit/live/test_provider_profiles.py#L170)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    assert broker.submit(intent) == "broker-1"
    assert client.sent[0].symbol == "ESM7"
    assert client.sent[0].scope == profile.scope
    assert broker.poll_quotes()[0].symbol == "ES"
    assert broker.positions()[0].symbol == "ES"
    assert broker.reconciliation_snapshot(1, 2).positions[0].symbol == "ES"
    lookup = broker.lookup_client_order("client-1")
    assert lookup is not None
    assert lookup.client_order_id == "client-1"

# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.reconciliation_snapshot`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Require an explicit complete account-scoped snapshot from the provider adapter.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.reconciliation_snapshot` · **Source:** [live/contract/provider.py:1016](../../../../live/contract/provider.py#L1016)

**Inputs and outputs:**

- **Args:**

  ```text
  history_from_ns: Inclusive beginning of the execution-history interval in UTC ns.
  as_of_ns: Snapshot cutoff time in UTC nanoseconds.
  ```

- **Returns:**

  ```text
  Validated account, position, order, and execution evidence.
  ```

**Observed usage:**

1. [test fixture: `test_profiled_adapter_enforces_scope_capability_and_symbol_routes`](../../../../tests/unit/live/test_provider_profiles.py#L171)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    assert broker.submit(intent) == "broker-1"
    assert client.sent[0].symbol == "ESM7"
    assert client.sent[0].scope == profile.scope
    assert broker.poll_quotes()[0].symbol == "ES"
    assert broker.positions()[0].symbol == "ES"
    assert broker.reconciliation_snapshot(1, 2).positions[0].symbol == "ES"
    lookup = broker.lookup_client_order("client-1")
    assert lookup is not None
    assert lookup.client_order_id == "client-1"

    with pytest.raises(BrokerError, match="scope"):
# … caller assertions omitted …
```

2. [test fixture: `test_profiled_adapter_rejects_foreign_account_rows_and_incomplete_snapshot`](../../../../tests/unit/live/test_provider_profiles.py#L260)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        as_of_ns=2,
        complete=frozenset({SnapshotPart.ACCOUNT}),
        account=AccountSnapshot(100_000, 100_000, 2, 2, profile.scope),
    )
    with pytest.raises(BrokerError, match="reconciliation snapshot is invalid"):
        ScopedBrokerAdapter(profile, client).reconciliation_snapshot(1, 2)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`

## `ScopedBrokerAdapter.submit`

**Kind:** method · **Status:** stable · **Owner:** `live.contract.provider`

**Purpose:** Route one intent after enforcing scope, instrument, order kind, and protection.

**Exact API:** {py:obj}`live.contract.provider.ScopedBrokerAdapter.submit` · **Source:** [live/contract/provider.py:879](../../../../live/contract/provider.py#L879)

**Inputs and outputs:**

- **Args:**

  ```text
  intent: Runtime-symbol order intent scoped to this account profile.
  ```

- **Returns:**

  ```text
  The provider-assigned order identifier.
  ```

**Observed usage:**

1. [test fixture: `test_profiled_adapter_enforces_scope_capability_and_symbol_routes`](../../../../tests/unit/live/test_provider_profiles.py#L166)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    broker = ScopedBrokerAdapter(profile, client)

    intent = OrderIntent(
        "client-1", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=profile.scope
    )
    assert broker.submit(intent) == "broker-1"
    assert client.sent[0].symbol == "ESM7"
    assert client.sent[0].scope == profile.scope
    assert broker.poll_quotes()[0].symbol == "ES"
    assert broker.positions()[0].symbol == "ES"
    assert broker.reconciliation_snapshot(1, 2).positions[0].symbol == "ES"
# … caller assertions omitted …
```

2. [test fixture: `test_profiled_adapter_preserves_transport_failures_and_closes_driver`](../../../../tests/unit/live/test_provider_profiles.py#L300)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_profiled_adapter_preserves_transport_failures_and_closes_driver() -> None:
    profile = _profile()
    client = FakeBroker(profile.scope, ("ESM7",))
    client.fail_submit = True
    broker = ScopedBrokerAdapter(profile, client)
    intent = OrderIntent(
        "transport-failure", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=profile.scope
    )
    with pytest.raises(BrokerError, match="synthetic transport failure"):
        broker.submit(intent)
    broker.close()
    assert client.closed
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/live/index`
