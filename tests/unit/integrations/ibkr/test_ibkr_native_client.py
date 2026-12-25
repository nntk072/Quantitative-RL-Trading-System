"""Synthetic tests for the pinned ib_async transport binding."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from integrations.ibkr.adapter import IbkrAdapter
from integrations.ibkr.native_client import IbAsyncNativeClient
from live.contract.broker import BrokerError
from live.contract.provider import (
    BrokerCapabilities,
    BrokerProfile,
    CredentialRef,
    InstrumentRoute,
    ProviderAccountClass,
    ProviderEnvironment,
    ScopedBrokerAdapter,
)
from live.contract.value_objects import BrokerScope, OrderIntent, OrderKind, Side


class Event:
    def __init__(self) -> None:
        self.handlers: list[Any] = []

    def __iadd__(self, handler: Any) -> Event:
        self.handlers.append(handler)
        return self

    def __isub__(self, handler: Any) -> Event:
        self.handlers.remove(handler)
        return self

    def emit(self, *args: Any) -> None:
        for handler in tuple(self.handlers):
            handler(*args)


class FakeIb:
    def __init__(self, accounts: list[str] | None = None) -> None:
        self.accounts = accounts or []
        self.connected = False
        self.disconnect_count = 0
        self.connect_args: tuple[Any, ...] = ()
        self.connect_kwargs: dict[str, Any] = {}
        self.contracts: list[Any] = []
        self.orders: list[Any] = []
        self.cancelled: list[Any] = []
        self.positions: list[Any] = []
        self.account_values: list[Any] = []
        self.disconnectedEvent = Event()
        self.pendingTickersEvent = Event()
        self.orderStatusEvent = Event()
        self.execDetailsEvent = Event()

    async def connectAsync(self, *args: Any, **kwargs: Any) -> None:
        self.connect_args = args
        self.connect_kwargs = kwargs
        self.connected = True

    def isConnected(self) -> bool:
        return self.connected

    def managedAccounts(self) -> list[str]:
        return self.accounts

    def reqMktData(self, contract: Any) -> None:
        self.contracts.append(contract)

    def cancelMktData(self, contract: Any) -> None:
        del contract

    def placeOrder(self, contract: Any, order: Any) -> Any:
        order.orderId = len(self.orders) + 17
        self.orders.append((contract, order))
        return SimpleNamespace(order=order)

    def cancelOrder(self, order: Any) -> None:
        self.cancelled.append(order)

    async def reqPositionsAsync(self) -> list[Any]:
        return self.positions

    async def accountSummaryAsync(self, account: str) -> list[Any]:
        del account
        return self.account_values

    def disconnect(self) -> None:
        self.disconnect_count += 1
        self.connected = False


class FakeSdk:
    Contract = SimpleNamespace
    Order = SimpleNamespace
    StartupFetchNONE = object()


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


def test_connect_uses_exact_account_and_contract_route() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])

    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )

    assert ib.connect_args == ("127.0.0.1", 7497)
    assert ib.connect_kwargs["clientId"] == 7
    assert ib.connect_kwargs["account"] == profile.scope.account_id
    assert len(ib.contracts) == 1
    assert ib.contracts[0].conId == 6179201
    assert ib.contracts[0].exchange == "CME"
    assert not client.supports_reconciliation
    asyncio.run(client.close())
    assert ib.disconnect_count == 1


def test_connect_disconnects_when_exact_account_is_unavailable() -> None:
    ib = FakeIb(["DU999"])

    with pytest.raises(BrokerError, match="exact configured account"):
        asyncio.run(
            IbAsyncNativeClient.connect(_profile(), ib_factory=lambda: ib, sdk_module=FakeSdk)
        )

    assert ib.disconnect_count == 1


def test_submit_builds_exact_provider_order_and_cancel_uses_returned_trade() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])
    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )
    intent = OrderIntent(
        "client-1",
        "ESM7",
        Side.BUY,
        OrderKind.LIMIT,
        3,
        20001,
        123,
        scope=profile.scope,
    )

    order_id = asyncio.run(client.submit_intent(intent))
    asyncio.run(client.cancel_order(order_id))

    contract, order = ib.orders[0]
    assert contract.conId == 6179201
    assert order.action == "BUY"
    assert order.totalQuantity == Decimal("6")
    assert order.orderType == "LMT"
    assert order.lmtPrice == Decimal("5000.25")
    assert order.account == profile.scope.account_id
    assert order.orderRef == "client-1"
    assert ib.cancelled == [order]


def test_quote_callbacks_normalize_and_reconciliation_fails_closed() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])
    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )
    quotes: list[Any] = []
    client.set_event_handlers(
        on_quote=quotes.append,
        on_report=lambda _: None,
        on_execution=lambda _: None,
        on_disconnect=lambda: None,
    )
    ib.pendingTickersEvent.emit(
        (
            SimpleNamespace(
                contract=SimpleNamespace(conId=6179201),
                bid=5000.0,
                ask=5000.25,
                time=datetime(2026, 12, 22, tzinfo=UTC),
            ),
        )
    )

    quote = quotes[0]
    assert (quote.symbol, quote.bid_ticks, quote.ask_ticks) == ("ESM7", 20000, 20001)
    with pytest.raises(BrokerError, match="cannot prove execution finality"):
        asyncio.run(client.reconciliation_snapshot(profile.scope, 0, quote.receive_ns))


def test_native_callbacks_normalize_order_reports_and_executions() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])
    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )
    reports: list[Any] = []
    executions: list[Any] = []
    client.set_event_handlers(
        on_quote=lambda _: None,
        on_report=reports.append,
        on_execution=executions.append,
        on_disconnect=lambda: None,
    )
    trade = SimpleNamespace(
        contract=SimpleNamespace(conId=6179201),
        order=SimpleNamespace(
            account="DU123", orderRef="client-1", orderId=17, totalQuantity=Decimal("6")
        ),
        orderStatus=SimpleNamespace(status="Submitted", filled=Decimal("2")),
        advancedError="",
    )
    fill = SimpleNamespace(
        contract=trade.contract,
        execution=SimpleNamespace(
            acctNumber="DU123",
            orderRef="client-1",
            side="BOT",
            shares=Decimal("2"),
            price=Decimal("5000.25"),
            execId="exec-1",
            orderId=17,
        ),
        time=datetime(2026, 12, 22, tzinfo=UTC),
    )

    ib.orderStatusEvent.emit(trade)
    ib.execDetailsEvent.emit(trade, fill)

    assert reports[0].status == "partially_filled"
    assert reports[0].filled_lots == 1
    assert (executions[0].execution_id, executions[0].lots, executions[0].price_ticks) == (
        "exec-1",
        1,
        20001,
    )


def test_account_and_position_snapshots_use_exact_units_and_scope() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])
    ib.positions = [
        SimpleNamespace(
            account=profile.scope.account_id,
            contract=SimpleNamespace(conId=6179201),
            position=Decimal("-4"),
        )
    ]
    ib.account_values = [
        SimpleNamespace(
            account=profile.scope.account_id,
            tag=tag,
            value=value,
            currency="USD",
            modelCode="",
        )
        for tag, value in (("TotalCashValue", "1200.00"), ("NetLiquidation", "1350.25"))
    ]
    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )

    positions = asyncio.run(client.positions_snapshot())
    account = asyncio.run(client.account_snapshot())

    assert positions[0].symbol == "ESM7"
    assert positions[0].net_lots == -2
    assert account.balance_cents == 120_000
    assert account.equity_cents == 135_025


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


def test_native_client_refuses_orders_from_a_different_account_scope() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])
    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )
    intent = OrderIntent(
        "client-1",
        "ESM7",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        123,
        scope=BrokerScope("ibkr", "DU999"),
    )

    with pytest.raises(BrokerError, match="configured IBKR account"):
        asyncio.run(client.submit_intent(intent))

    assert ib.orders == []


def test_native_client_enforces_provider_quantity_minimum_before_dispatch() -> None:
    profile = _profile()
    ib = FakeIb([profile.scope.account_id])
    client = asyncio.run(
        IbAsyncNativeClient.connect(profile, ib_factory=lambda: ib, sdk_module=FakeSdk)
    )
    intent = OrderIntent(
        "client-1", "ESM7", Side.BUY, OrderKind.MARKET, 1, None, 123, scope=profile.scope
    )

    with pytest.raises(BrokerError, match="below the configured provider minimum"):
        asyncio.run(client.submit_intent(intent))

    assert ib.orders == []
