"""Tests for dynamic, account-scoped broker provider profiles."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from typing import cast

import pytest

from integrations.cqg_webapi.adapter import CQGInstrument, CQGWebAPIAdapter, CQGWebAPIClient
from integrations.ibkr.adapter import IbkrAdapter, IbkrClient, IbkrMapping
from integrations.rithmic.live_adapter import RithmicAdapter, RithmicClient, RithmicInstrument
from integrations.tradovate.adapter import TradovateAdapter, TradovateClient, TradovateInstrument
from live.contract.broker import BrokerError
from live.contract.provider import (
    BrokerCapabilities,
    BrokerProfile,
    BrokerProviderRegistry,
    CredentialRef,
    InstrumentRoute,
    ProviderAccountClass,
    ProviderEnvironment,
    ProviderKind,
    ScopedBrokerAdapter,
    broker_profile_from_config,
)
from live.contract.reconcile import BrokerSnapshot, SnapshotPart
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    Execution,
    MarketQuote,
    OrderIntent,
    OrderKind,
    PositionSnapshot,
    Side,
)


class FakeBroker:
    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    supports_quotes = True
    supports_reconciliation = True
    supports_execution_finality = True

    def __init__(self, scope: BrokerScope, symbols: tuple[str, ...]) -> None:
        self.scope = scope
        self.symbols = symbols
        self.sent: list[OrderIntent] = []
        self.snapshot: BrokerSnapshot | None = None
        self.fail_submit = False
        self.closed = False

    def submit(self, intent: OrderIntent) -> str:
        if self.fail_submit:
            raise BrokerError("synthetic transport failure")
        self.sent.append(intent)
        return "broker-1"

    def cancel(self, broker_order_id: str) -> None:
        del broker_order_id

    def poll_quotes(self) -> list[MarketQuote]:
        return [MarketQuote(self.symbols[0], 10, 11, 1, 2, 1)]

    def poll_reports(self) -> list[BrokerOrderReport]:
        return [BrokerOrderReport("broker-1", "client-1", "accepted", "", 1, 2, 1, self.scope)]

    def lookup_client_order(self, client_order_id: str) -> BrokerOrderReport | None:
        return BrokerOrderReport("broker-1", client_order_id, "accepted", "", 1, 2, 1, self.scope)

    def poll_executions(self) -> list[Execution]:
        return []

    def positions(self) -> list[PositionSnapshot]:
        return [PositionSnapshot(self.symbols[0], 0, 1, 2, self.scope)]

    def account(self) -> AccountSnapshot:
        return AccountSnapshot(100_000, 100_000, 1, 2, self.scope)

    def heartbeat_ns(self) -> int:
        return 2

    def reconciliation_snapshot(self, history_from_ns: int, as_of_ns: int) -> BrokerSnapshot:
        if self.snapshot is not None:
            return self.snapshot
        account = AccountSnapshot(100_000, 100_000, as_of_ns, as_of_ns, self.scope)
        return BrokerSnapshot(
            request_id="snapshot-1",
            scope=self.scope,
            history_from_ns=history_from_ns,
            as_of_ns=as_of_ns,
            complete=frozenset(SnapshotPart),
            account=account,
            positions=(PositionSnapshot(self.symbols[0], 0, as_of_ns, as_of_ns, self.scope),),
            execution_final_through_ns=as_of_ns,
        )

    def close(self) -> None:
        self.closed = True


def _profile(*, enabled: bool = True, provider_id: str = "ibkr") -> BrokerProfile:
    return BrokerProfile(
        profile_id="dev-es",
        provider_id=provider_id,
        account_class=ProviderAccountClass.FUTURES,
        environment=ProviderEnvironment.SIMULATED,
        scope=BrokerScope(provider_id, "paper-123"),
        api_version="test-v1",
        adapter_version="1.0.0",
        routing_realm="synthetic",
        instrument_map_revision="test-map-v1",
        firm_id=None,
        program_id=None,
        jurisdiction=None,
        platform=None,
        credential_refs=(CredentialRef("token", "QRL_TEST_TOKEN"),),
        instruments=(
            InstrumentRoute(
                "ES",
                "ESM7",
                Decimal("0.25"),
                Decimal("1"),
                provider_exchange="CME" if provider_id in {"ibkr", "rithmic"} else None,
                provider_contract_id=6179201 if provider_id in {"ibkr", "cqg_webapi"} else None,
            ),
        ),
        capabilities=BrokerCapabilities(
            order_kinds=frozenset({OrderKind.MARKET}),
            market_data_channels=frozenset({"l1"}),
            sequence_scope="account-symbol-channel",
            sequence_reset_semantics="connection-epoch",
            request_limit_per_second=20,
            session_policy_id="synthetic-hours-v1",
            quotes=True,
            reconciliation=True,
            client_order_lookup=True,
            execution_finality=True,
            reduce_only=False,
            protective_orders=False,
            partial_fill_protection=False,
        ),
        enabled=enabled,
        policy_profile_id=None,
        provider_conformance_sha256="a" * 64 if enabled else None,
        account_certification_sha256="b" * 64 if enabled else None,
        capability_evidence_sha256="c" * 64 if enabled else None,
        market_data_entitlement_verified=enabled,
        order_api_entitlement_verified=enabled,
    )


def test_profiled_adapter_enforces_scope_capability_and_symbol_routes() -> None:
    profile = _profile()
    client = FakeBroker(profile.scope, ("ESM7",))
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
    lookup = broker.lookup_client_order("client-1")
    assert lookup is not None
    assert lookup.client_order_id == "client-1"

    with pytest.raises(BrokerError, match="scope"):
        broker.submit(OrderIntent("wrong-scope", "ES", Side.BUY, OrderKind.MARKET, 1, None, 10))
    with pytest.raises(BrokerError, match="does not support"):
        broker.submit(
            OrderIntent("limit", "ES", Side.BUY, OrderKind.LIMIT, 1, 10, 10, scope=profile.scope)
        )
    with pytest.raises(BrokerError, match="not configured"):
        broker.submit(
            OrderIntent(
                "wrong-symbol", "NQ", Side.BUY, OrderKind.MARKET, 1, None, 10, scope=profile.scope
            )
        )


def test_profile_identity_binds_provider_quantity_step_and_minimum() -> None:
    profile = _profile()
    route = replace(
        profile.instruments[0],
        provider_quantity_step=Decimal("0.25"),
        provider_min_quantity=Decimal("0.5"),
    )

    assert replace(profile, instruments=(route,)).identity_sha256 != profile.identity_sha256


def test_provider_routes_require_native_exchange_and_cqg_contract_identity() -> None:
    base = _profile()
    base_route = base.instruments[0]
    with pytest.raises(
        ValueError, match="IBKR instrument routes require an exact exchange and contract ID"
    ):
        replace(
            base,
            instruments=(replace(base_route, provider_exchange=None, provider_contract_id=None),),
        )
    with pytest.raises(ValueError, match="exchange"):
        replace(
            base,
            provider_id="rithmic",
            scope=BrokerScope("rithmic", "paper-123"),
            instruments=(replace(base_route, provider_exchange=None, provider_contract_id=None),),
        )
    rithmic_route = replace(base_route, provider_exchange="CME", provider_contract_id=None)
    rithmic = replace(
        base,
        provider_id="rithmic",
        scope=BrokerScope("rithmic", "paper-123"),
        instruments=(rithmic_route,),
    )
    assert rithmic.instruments[0].provider_exchange == "CME"
    with pytest.raises(ValueError, match="contract ID"):
        replace(
            base,
            provider_id="cqg_webapi",
            scope=BrokerScope("cqg_webapi", "42"),
            instruments=(replace(base_route, provider_exchange=None, provider_contract_id=None),),
        )
    cqg_route = replace(base_route, provider_exchange=None, provider_contract_id=7912)
    cqg = replace(
        base,
        provider_id="cqg_webapi",
        scope=BrokerScope("cqg_webapi", "42"),
        instruments=(cqg_route,),
    )
    assert cqg.instruments[0].provider_contract_id == 7912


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
        history_from_ns=1,
        as_of_ns=2,
        complete=frozenset({SnapshotPart.ACCOUNT}),
        account=AccountSnapshot(100_000, 100_000, 2, 2, profile.scope),
    )
    with pytest.raises(BrokerError, match="reconciliation snapshot is invalid"):
        ScopedBrokerAdapter(profile, client).reconciliation_snapshot(1, 2)


def test_profiled_adapter_requires_declared_execution_finality_and_protection_evidence() -> None:
    profile = _profile()
    client = FakeBroker(profile.scope, ("ESM7",))
    client.snapshot = BrokerSnapshot(
        request_id="snapshot-unfinalized",
        scope=profile.scope,
        history_from_ns=1,
        as_of_ns=2,
        complete=frozenset(SnapshotPart),
        account=AccountSnapshot(100_000, 100_000, 2, 2, profile.scope),
        positions=(PositionSnapshot("ESM7", 0, 2, 2, profile.scope),),
    )
    with pytest.raises(BrokerError, match="finality"):
        ScopedBrokerAdapter(profile, client).reconciliation_snapshot(1, 2)

    protected_profile = replace(
        profile,
        capabilities=replace(
            profile.capabilities, protective_orders=True, partial_fill_protection=True
        ),
    )
    protected_client = FakeBroker(profile.scope, ("ESM7",))
    snapshot = protected_client.reconciliation_snapshot(1, 2)
    protected_client.snapshot = replace(snapshot, protection_verified=False)
    with pytest.raises(BrokerError, match="protective"):
        ScopedBrokerAdapter(protected_profile, protected_client).reconciliation_snapshot(1, 2)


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


def test_profile_validation_fails_closed_for_enabled_uncertified_or_secret_values() -> None:
    with pytest.raises(ValueError, match="certification"):
        replace(
            _profile(enabled=False),
            enabled=True,
            provider_conformance_sha256=None,
            account_certification_sha256=None,
        )
    with pytest.raises(ValueError, match="environment variable"):
        CredentialRef("token", "plaintext-token-value")


def test_registry_resolves_secret_references_and_has_no_provider_fallback() -> None:
    profile = _profile()
    captured: dict[str, object] = {}
    registry = BrokerProviderRegistry(profile_evidence_check=lambda _: None)

    def factory(bound_profile: BrokerProfile, credentials: Mapping[str, str]) -> FakeBroker:
        captured["profile"] = bound_profile
        captured["credentials"] = dict(credentials)
        return FakeBroker(bound_profile.scope, ("ESM7",))

    registry.register(ProviderKind.IBKR, factory)
    broker = registry.build(profile, lambda name: {"QRL_TEST_TOKEN": "synthetic-only"}[name])
    assert isinstance(broker, ScopedBrokerAdapter)
    assert captured["profile"] is profile
    assert captured["credentials"] == {"token": "synthetic-only"}

    missing = BrokerProviderRegistry(profile_evidence_check=lambda _: None)
    with pytest.raises(BrokerError, match="no adapter registered"):
        missing.build(profile, lambda _: "synthetic-only")


def test_registry_selects_multiple_provider_factories_from_each_exact_profile() -> None:
    ibkr_profile = _profile()
    rithmic_base = _profile(provider_id="rithmic")
    rithmic_profile = replace(
        rithmic_base,
        profile_id="rithmic-es",
        scope=BrokerScope("rithmic", "R-17"),
        instruments=(replace(rithmic_base.instruments[0], provider_exchange="CME"),),
    )
    selected: list[str] = []
    registry = BrokerProviderRegistry(profile_evidence_check=lambda _: None)

    def ibkr_factory(profile: BrokerProfile, _: Mapping[str, str]) -> FakeBroker:
        selected.append(profile.provider_id)
        return FakeBroker(profile.scope, ("ESM7",))

    def rithmic_factory(profile: BrokerProfile, _: Mapping[str, str]) -> FakeBroker:
        selected.append(profile.provider_id)
        return FakeBroker(profile.scope, ("ESM7",))

    registry.register(ProviderKind.IBKR, ibkr_factory)
    registry.register(ProviderKind.RITHMIC, rithmic_factory)
    ibkr = registry.build(ibkr_profile, lambda _: "synthetic-only")
    rithmic = registry.build(rithmic_profile, lambda _: "synthetic-only")

    assert ibkr.profile is ibkr_profile
    assert rithmic.profile is rithmic_profile
    assert selected == ["ibkr", "rithmic"]


def test_registry_rejects_non_callable_provider_factory_at_registration() -> None:
    registry = BrokerProviderRegistry()

    with pytest.raises(ValueError, match="factory must be valid"):
        registry.register(ProviderKind.IBKR, cast(object, None))  # type: ignore[arg-type]


def test_disabled_profile_cannot_build_a_broker() -> None:
    registry = BrokerProviderRegistry()
    registry.register(ProviderKind.IBKR, lambda profile, _: FakeBroker(profile.scope, ("ESM7",)))
    with pytest.raises(BrokerError, match="disabled"):
        registry.build(_profile(enabled=False), lambda _: "synthetic-only")


def test_profile_loader_reads_dynamic_config_without_exposing_credentials() -> None:
    values = {
        "profile_id": "dev-es",
        "provider_id": "ibkr",
        "account_id": "paper-123",
        "account_class": "futures",
        "environment": "simulated",
        "api_version": "test-v1",
        "adapter_version": "1.0.0",
        "routing_realm": "synthetic",
        "instrument_map_revision": "test-map-v1",
        "provider_settings": {"account_spec": "trader-x", "api_url": "https://demo.invalid"},
        "credential_refs": [{"field": "token", "env_var": "QRL_TEST_TOKEN"}],
        "instruments": [
            {
                "symbol": "ES",
                "provider_symbol": "ESM7",
                "provider_exchange": "CME",
                "provider_contract_id": 6179201,
                "price_tick": "0.25",
                "provider_quantity_per_lot": "1",
            }
        ],
        "capabilities": {
            "order_kinds": ["market"],
            "market_data_channels": ["l1"],
            "sequence_scope": "account-symbol-channel",
            "sequence_reset_semantics": "connection-epoch",
            "request_limit_per_second": 20,
            "session_policy_id": "synthetic-hours-v1",
            "quotes": True,
            "reconciliation": True,
            "client_order_lookup": True,
            "execution_finality": True,
            "reduce_only": True,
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
            {"broker_providers": {"default_profile_id": "dev-es", "profiles": {"dev-es": values}}}
        )
        == loaded
    )
    with pytest.raises(ValueError, match="selection is not configured"):
        broker_profile_from_config(
            {"broker_providers": {"default_profile_id": "dev-es", "profiles": {"dev-es": values}}},
            "",
        )
    with pytest.raises(ValueError, match="provider settings cannot contain secrets"):
        BrokerProfile.from_mapping({**values, "provider_settings": {"access_token": "secret"}})
    with pytest.raises(ValueError, match="not configured"):
        broker_profile_from_config({"broker_providers": {"profiles": {}}}, "missing")
    with pytest.raises(ValueError, match="selection is not configured"):
        broker_profile_from_config({"broker_providers": {"profiles": {}}})
    values["instruments"] = [
        {
            "symbol": "ES",
            "provider_symbol": "ESM7",
            "price_tick": "0",
            "provider_quantity_per_lot": "1",
        }
    ]
    with pytest.raises(ValueError, match="price_tick"):
        BrokerProfile.from_mapping(values)


def test_provider_route_native_identifiers_load_from_config_and_bind_identity() -> None:
    values = {
        "profile_id": "rithmic-es",
        "provider_id": "rithmic",
        "account_id": "R-17",
        "account_class": "futures",
        "environment": "simulated",
        "api_version": "test-v1",
        "adapter_version": "1.0.0",
        "routing_realm": "synthetic",
        "instrument_map_revision": "test-map-v1",
        "credential_refs": [{"field": "token", "env_var": "QRL_TEST_TOKEN"}],
        "instruments": [
            {
                "symbol": "NQ",
                "provider_symbol": "NQM6",
                "provider_exchange": "CME",
                "price_tick": "0.25",
                "provider_quantity_per_lot": "1",
            }
        ],
        "capabilities": {
            "order_kinds": ["market"],
            "market_data_channels": ["l1"],
            "sequence_scope": "account-symbol-channel",
            "sequence_reset_semantics": "connection-epoch",
            "request_limit_per_second": 20,
            "session_policy_id": "synthetic-hours-v1",
            "quotes": True,
            "reconciliation": True,
            "client_order_lookup": False,
            "execution_finality": True,
            "reduce_only": False,
            "protective_orders": False,
            "partial_fill_protection": False,
        },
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


def test_provider_adapters_build_unit_routes_from_profile_identity() -> None:
    base = _profile()
    base_route = base.instruments[0]
    rithmic_profile = replace(
        base,
        provider_id="rithmic",
        scope=BrokerScope("rithmic", "R-17"),
        instruments=(replace(base_route, provider_exchange="CME"),),
    )
    cqg_profile = replace(
        base,
        provider_id="cqg_webapi",
        scope=BrokerScope("cqg_webapi", "42"),
        instruments=(replace(base_route, provider_contract_id=7912),),
    )
    tradovate_profile = replace(
        base,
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
    assert TradovateAdapter.instruments_from_profile(tradovate_profile) == (
        TradovateInstrument("ESM7", Decimal("0.25"), Decimal("1"), 6179201),
    )
    assert TradovateAdapter.account_spec_from_profile(tradovate_profile) == "trader-x"
    with pytest.raises(ValueError, match="account_spec"):
        TradovateAdapter.account_spec_from_profile(replace(tradovate_profile, provider_settings=()))
    assert IbkrAdapter.mappings_from_profile(base) == (
        IbkrMapping(base.scope, Decimal("0.25"), "ESM7", 1, 6179201, "CME"),
    )


def test_provider_adapters_bind_profiles_without_guessing_provider_routes() -> None:
    base = _profile()
    rithmic_profile = replace(
        base,
        provider_id="rithmic",
        scope=BrokerScope("rithmic", "R-17"),
        instruments=(replace(base.instruments[0], provider_exchange="CME"),),
    )
    cqg_profile = replace(
        base,
        provider_id="cqg_webapi",
        scope=BrokerScope("cqg_webapi", "42"),
        instruments=(replace(base.instruments[0], provider_contract_id=7912),),
    )
    tradovate_profile = replace(
        base,
        provider_id="tradovate",
        scope=BrokerScope("tradovate", "42"),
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


def test_cfd_profile_needs_an_active_policy_check_before_adapter_construction() -> None:
    cfd_profile = replace(
        _profile(provider_id="mt5_terminal"),
        account_class=ProviderAccountClass.CFD,
        firm_id="ftmo",
        program_id="challenge-2step",
        jurisdiction="EEA",
        platform="mt5",
        policy_profile_id="ftmo-2step-eu-v1",
    )

    def factory(profile: BrokerProfile, _: Mapping[str, str]) -> FakeBroker:
        return FakeBroker(profile.scope, ("US100.cash",))

    registry = BrokerProviderRegistry()
    registry.register(ProviderKind.MT5_TERMINAL, factory)
    with pytest.raises(BrokerError, match="versioned policy check"):
        registry.build(cfd_profile, lambda _: "synthetic-only")

    checked: list[str] = []
    registry = BrokerProviderRegistry(
        lambda profile: checked.append(profile.policy_profile_id or ""),
        profile_evidence_check=lambda _: None,
    )
    registry.register(ProviderKind.MT5_TERMINAL, factory)
    registry.build(cfd_profile, lambda _: "synthetic-only")
    assert checked == ["ftmo-2step-eu-v1"]


def test_registry_requires_verified_profile_evidence_before_resolving_secrets() -> None:
    profile = _profile()

    def reject_evidence(_: BrokerProfile) -> None:
        raise ValueError("synthetic evidence rejection")

    registry = BrokerProviderRegistry(profile_evidence_check=reject_evidence)
    registry.register(ProviderKind.IBKR, lambda selected, _: FakeBroker(selected.scope, ("ESM7",)))
    resolver_called = False

    def resolve_secret(_: str) -> str:
        nonlocal resolver_called
        resolver_called = True
        return "synthetic-only"

    with pytest.raises(BrokerError, match="certification evidence"):
        registry.build(profile, resolve_secret)
    assert not resolver_called


def test_profile_does_not_allow_a_protective_order_when_driver_lacks_support() -> None:
    profile = _profile()
    broker = ScopedBrokerAdapter(profile, FakeBroker(profile.scope, ("ESM7",)))
    protective = OrderIntent(
        "protective",
        "ES",
        Side.SELL,
        OrderKind.MARKET,
        1,
        None,
        10,
        scope=profile.scope,
        protective=True,
    )
    with pytest.raises(BrokerError, match="protective"):
        broker.submit(protective)


def test_profile_enforces_reduce_only_and_client_order_lookup_capabilities() -> None:
    profile = _profile()
    broker = ScopedBrokerAdapter(profile, FakeBroker(profile.scope, ("ESM7",)))
    reduce_only = OrderIntent(
        "reduce-only",
        "ES",
        Side.SELL,
        OrderKind.MARKET,
        1,
        None,
        10,
        scope=profile.scope,
        reduce_only=True,
    )
    with pytest.raises(BrokerError, match="reduce-only"):
        broker.submit(reduce_only)

    without_lookup = replace(
        profile,
        capabilities=replace(profile.capabilities, client_order_lookup=False),
    )
    with pytest.raises(BrokerError, match="does not support client-order lookup"):
        ScopedBrokerAdapter(
            without_lookup, FakeBroker(profile.scope, ("ESM7",))
        ).lookup_client_order("client-1")


def test_profile_cannot_overstate_adapter_capabilities() -> None:
    profile = _profile()
    overclaimed = replace(
        profile,
        capabilities=replace(profile.capabilities, reduce_only=True),
    )

    with pytest.raises(BrokerError, match="reduce_only capability"):
        ScopedBrokerAdapter(overclaimed, FakeBroker(profile.scope, ("ESM7",)))


def test_profile_order_kinds_must_be_supported_by_adapter() -> None:
    base = _profile()
    profile = replace(
        base,
        capabilities=replace(base.capabilities, order_kinds=frozenset({OrderKind.LIMIT})),
    )

    class MarketOnlyBroker(FakeBroker):
        supported_order_kinds = frozenset({OrderKind.MARKET})

    with pytest.raises(BrokerError, match="unsupported order kinds"):
        ScopedBrokerAdapter(profile, MarketOnlyBroker(profile.scope, ("ESM7",)))


def test_profile_identity_hash_binds_versions_realm_routing_and_capabilities() -> None:
    profile = _profile(enabled=False)
    assert profile.identity_sha256 != replace(profile, routing_realm="different").identity_sha256
    assert (
        profile.identity_sha256
        != replace(profile, provider_settings=(("host", "other"),)).identity_sha256
    )
    assert profile.identity_sha256 != replace(profile, adapter_version="2.0.0").identity_sha256
    assert (
        profile.identity_sha256
        != replace(profile, scope=BrokerScope("ibkr", "other")).identity_sha256
    )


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
