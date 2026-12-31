"""Fake-only contract tests for the native Rithmic binding."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Coroutine
from decimal import Decimal
from functools import wraps
from types import ModuleType, SimpleNamespace
from typing import Any, ParamSpec, Self, TypeVar, cast

import pytest

from integrations.rithmic.live_adapter import RithmicAdapter, RithmicInstrument
from integrations.rithmic.native_client import NativeRithmicClient
from live.contract.provider import (
    BrokerCapabilities,
    BrokerProfile,
    CredentialRef,
    InstrumentRoute,
    ProviderAccountClass,
    ProviderEnvironment,
    ProviderKind,
)
from live.contract.value_objects import (
    BrokerOrderReport,
    BrokerScope,
    Execution,
    MarketQuote,
    OrderKind,
    Side,
)

P = ParamSpec("P")
R = TypeVar("R")


def _run_async_test(function: Callable[P, Coroutine[Any, Any, R]]) -> Callable[P, R]:
    @wraps(function)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        return asyncio.run(function(*args, **kwargs))

    return run


class FakeSdk:
    def __init__(self) -> None:
        self.args: Any = None
        self.closed = False
        self.accounts: list[Any] = []
        self.on_tick = FakeEvent()
        self.on_exchange_order_notification = FakeEvent()
        self.on_rithmic_order_notification = FakeEvent()
        self.subscriptions: list[tuple[str, str, object]] = []

    async def submit_order(self, *args: Any, **kwargs: Any) -> dict[str, str]:
        self.args = (args, kwargs)
        return {"basket_id": "basket-1"}

    async def cancel_order(self, **kwargs: Any) -> None:
        self.args = kwargs

    async def list_positions(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "account_id": "acct",
                "symbol": "NQZ6",
                "net_quantity": 4,
                "ssboe": 1700000000,
                "usecs": 123456,
            }
        ]

    async def list_account_summary(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "account_id": "acct",
                "account_balance": "100.00",
                "mtm_account": "99.25",
                "ssboe": 1700000001,
                "usecs": 2,
            }
        ]

    async def disconnect(self) -> None:
        self.closed = True

    async def connect(self) -> None:
        return None

    async def subscribe_to_market_data(
        self, symbol: str, exchange: str, update_bits: object
    ) -> None:
        self.subscriptions.append((symbol, exchange, update_bits))


class FakeEvent:
    def __init__(self) -> None:
        self.handlers: list[Callable[..., Any]] = []

    def __iadd__(self, handler: Callable[..., Any]) -> Self:
        self.handlers.append(handler)
        return self

    def __isub__(self, handler: Callable[..., Any]) -> Self:
        self.handlers.remove(handler)
        return self


def _profile(**overrides: Any) -> BrokerProfile:
    values: dict[str, Any] = dict(
        profile_id="unit-profile",
        provider_id=ProviderKind.RITHMIC,
        account_class=ProviderAccountClass.FUTURES,
        environment=ProviderEnvironment.SIMULATED,
        scope=BrokerScope("rithmic", "acct"),
        api_version="v1",
        adapter_version="v1",
        routing_realm="sim",
        instrument_map_revision="rev1",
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
        capability_evidence_sha256="c" * 64,
        provider_settings=(
            ("system_name", "Sim"),
            ("app_name", "test"),
            ("app_version", "1"),
            ("url", "example.invalid:443"),
        ),
    )
    values.update(overrides)
    return BrokerProfile(**values)


def test_account_and_contract_binding_rejects_mismatch():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)})
    with pytest.raises(ValueError):
        client._account_check("other")
    with pytest.raises(ValueError):
        client._route("NQZ6", "NYMEX")


@_run_async_test
async def test_snapshots_normalize_exact_account_and_contract():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)}, clock_ns=lambda: 123)
    positions = await client.positions_snapshot("acct")
    account = await client.account_snapshot("acct")
    assert positions[0].net_lots == 2
    assert positions[0].source_ns == 1_700_000_000_123_456_000
    assert (account.balance_cents, account.equity_cents) == (10000, 9925)
    assert account.source_ns == 1_700_000_001_000_002_000


@_run_async_test
async def test_reconciliation_fails_closed_without_finality_watermark():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)})
    with pytest.raises(RuntimeError, match="watermark"):
        await client.reconciliation_snapshot("acct", 10, 20)


@_run_async_test
async def test_close_disconnects_fake_sdk():
    sdk = FakeSdk()
    await NativeRithmicClient(sdk, "acct", {"NQZ6": ("CME", 1)}).close()
    assert sdk.closed


def test_sdk_claims_order_callbacks_without_claiming_unavailable_quote_or_fill_units():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 1)})
    assert client.supports_order_callbacks is True
    assert client.supports_execution_callbacks is False
    assert client.supports_quote_callbacks is False
    with pytest.raises(NotImplementedError, match="exact profile tick mappings"):
        client.add_execution_listener(lambda _execution: None)


def test_native_client_does_not_claim_order_callbacks_without_event_stream():
    client = NativeRithmicClient(SimpleNamespace(), "acct", {"NQZ6": ("CME", 1)})
    assert client.supports_order_callbacks is False
    with pytest.raises(NotImplementedError, match="order event stream"):
        client.add_order_listener(lambda _report: None)


def test_native_capabilities_match_implemented_operations():
    client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 1)})
    assert client.supported_order_kinds == frozenset({OrderKind.MARKET})
    assert client.supports_reconciliation is False
    assert client.supports_execution_finality is False
    assert client.supports_quotes is False


@_run_async_test
async def test_bbo_callbacks_reach_the_synchronous_adapter_with_exact_ticks() -> None:
    sdk = FakeSdk()
    client = NativeRithmicClient(
        sdk,
        "acct",
        {"NQZ6": ("CME", 2, Decimal("0.25"))},
        clock_ns=lambda: 99,
    )
    loop = asyncio.new_event_loop()
    try:
        adapter = RithmicAdapter(
            client,
            loop,
            BrokerScope("rithmic", "acct"),
            (RithmicInstrument("NQZ6", "CME", Decimal("0.25"), 2),),
        )
        callback = sdk.on_tick.handlers[0]
        await callback(
            {
                "data_type": SimpleNamespace(name="BBO"),
                "symbol": "NQZ6",
                "exchange": "CME",
                "presence_bits": 1,
                "bid_price": 18000.5,
                "ssboe": 1700000000,
                "usecs": 1,
            }
        )
        assert adapter.poll_quotes() == []
        await callback(
            {
                "data_type": SimpleNamespace(name="BBO"),
                "symbol": "NQZ6",
                "exchange": "CME",
                "presence_bits": 2,
                "ask_price": 18000.75,
                "ssboe": 1700000000,
                "usecs": 2,
            }
        )
        assert adapter.poll_quotes() == [
            MarketQuote("NQZ6", 72002, 72003, 1_700_000_000_000_002_000, 99, 1)
        ]
        await sdk.on_exchange_order_notification.handlers[0](
            {
                "notify_type": 5,
                "account_id": "acct",
                "symbol": "NQZ6",
                "exchange": "CME",
                "fill_id": "fill-1",
                "basket_id": "basket-1",
                "user_tag": "client-1",
                "fill_size": 2,
                "fill_price": 18000.5,
                "transaction_type": 1,
                "sequence_number": "8",
                "source_ssboe": 1700000000,
                "source_usecs": 3,
                "source_nsecs": 0,
            }
        )
        execution = adapter.poll_executions()[0]
        assert (execution.execution_id, execution.client_order_id, execution.price_ticks) == (
            "fill-1",
            "client-1",
            72002,
        )
    finally:
        await client.close()
        loop.close()


@_run_async_test
async def test_connection_subscribes_only_exact_configured_bbo_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    sdk.accounts = [SimpleNamespace(account_id="acct")]
    provider_module = cast(Any, ModuleType("async_rithmic"))
    enum_module = cast(Any, ModuleType("async_rithmic.enums"))
    provider_module.RithmicClient = lambda **_kwargs: sdk
    enum_module.DataType = SimpleNamespace(BBO=2)
    monkeypatch.setitem(sys.modules, "async_rithmic", provider_module)
    monkeypatch.setitem(sys.modules, "async_rithmic.enums", enum_module)

    test_cred = "unit-fixture"
    client = await NativeRithmicClient.connect(
        user="user",
        password=test_cred,
        system_name="system",
        app_name="test",
        app_version="1",
        url="wss://test.invalid",
        account_id="acct",
        routes={"NQZ6": ("CME", 2, Decimal("0.25"))},
    )

    assert sdk.subscriptions == [("NQZ6", "CME", 2)]
    await client.close()


@_run_async_test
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


@_run_async_test
async def test_connect_profile_rejects_disabled_or_extra_credentials(monkeypatch):
    async def forbidden_connect(
        cls: type[NativeRithmicClient], /, **kwargs: Any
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


@_run_async_test
async def test_profile_tick_mapping_normalizes_fill_and_cancels_callback():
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
        "fill_id": "fill-1",
        "basket_id": "basket-1",
        "user_tag": "client-1",
        "fill_size": 4,
        "fill_price": 18000.5,
        "transaction_type": 1,
        "sequence_number": "8",
        "source_ssboe": 1700000000,
        "source_usecs": 123,
        "source_nsecs": 456,
    }
    await sdk.on_exchange_order_notification.handlers[0](notification)
    assert seen[0].lots == 2
    assert seen[0].price_ticks == 72002
    assert seen[0].source_ns == 1_700_000_000_000_123_456
    await client.close()
    assert not sdk.on_exchange_order_notification.handlers


@_run_async_test
async def test_fill_callback_rejects_tick_rounding_and_account_mismatch():
    sdk = FakeSdk()
    client = NativeRithmicClient(sdk, "acct", {"NQZ6": ("CME", 1, Decimal("0.25"))})
    base = {
        "notify_type": 5,
        "account_id": "acct",
        "symbol": "NQZ6",
        "exchange": "CME",
        "fill_id": "fill-1",
        "basket_id": "basket-1",
        "fill_size": 1,
        "fill_price": 18000.1,
        "transaction_type": 1,
    }
    with pytest.raises(ValueError, match="representable"):
        await client._on_sdk_notification(base)
    with pytest.raises(ValueError, match="outside the bound"):
        await client._on_sdk_notification({**base, "account_id": "other", "fill_price": 18000.0})


@_run_async_test
async def test_native_submit_validates_provider_units_and_tracks_client_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_module = cast(Any, ModuleType("async_rithmic"))
    enum_module = cast(Any, ModuleType("async_rithmic.enums"))
    enum_module.OrderType = SimpleNamespace(MARKET=1, LIMIT=2)
    enum_module.TransactionType = SimpleNamespace(BUY=1, SELL=2)
    monkeypatch.setitem(sys.modules, "async_rithmic", provider_module)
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
        await client.submit_order(
            "acct",
            "client-1",
            "NQZ6",
            "CME",
            Side.BUY,
            2,
            OrderKind.LIMIT,
            Decimal("18000.1"),
        )

    assert sdk.args is None
    assert (
        await client.submit_order(
            "acct", "client-1", "NQZ6", "CME", Side.BUY, 2, OrderKind.MARKET, None
        )
        == "basket-1"
    )
    assert "client-1" in client._submitted_order_ids
    with pytest.raises(ValueError, match="already active"):
        await client.submit_order(
            "acct", "client-1", "NQZ6", "CME", Side.BUY, 2, OrderKind.MARKET, None
        )
    no_tick_client = NativeRithmicClient(FakeSdk(), "acct", {"NQZ6": ("CME", 2)})
    assert no_tick_client.supported_order_kinds == frozenset({OrderKind.MARKET})
    with pytest.raises(ValueError, match="unsupported"):
        await no_tick_client.submit_order(
            "acct",
            "client-2",
            "NQZ6",
            "CME",
            Side.BUY,
            2,
            OrderKind.LIMIT,
            Decimal("18000"),
        )


@_run_async_test
async def test_order_callbacks_normalize_open_and_terminal_complete_notifications():
    sdk = FakeSdk()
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
        "basket_id": "basket-1",
        "user_tag": "client-1",
        "sequence_number": "8",
        "source_ssboe": 1700000000,
        "source_usecs": 123,
        "source_nsecs": 456,
    }

    await callback({**base, "notify_type": 13, "status": "open"})
    await callback(
        {
            **base,
            "notify_type": 15,
            "status": "complete",
            "completion_reason": "C",
            "total_fill_size": 2,
        }
    )

    assert [report.status for report in seen] == ["accepted", "canceled"]
    assert seen[0].broker_order_id == "basket-1"
    assert seen[0].client_order_id == "client-1"
    assert seen[0].source_ns == 1_700_000_000_000_123_456
    assert seen[1].filled_lots == 1
    assert "client-1" not in client._submitted_order_ids
    await callback({**base, "notify_type": 13, "user_tag": "manual-order"})
    assert len(seen) == 2
    await client.close()
    assert not sdk.on_rithmic_order_notification.handlers


@_run_async_test
async def test_order_complete_notification_requires_known_reason_and_exact_fill_units():
    sdk = FakeSdk()
    client = NativeRithmicClient(sdk, "acct", {"NQZ6": ("CME", 2, Decimal("0.25"))})
    client._submitted_order_ids.add("client-1")
    base = {
        "notify_type": 15,
        "account_id": "acct",
        "symbol": "NQZ6",
        "exchange": "CME",
        "basket_id": "basket-1",
        "user_tag": "client-1",
        "total_fill_size": 3,
    }
    with pytest.raises(ValueError, match="completion reason"):
        await client._on_rithmic_notification({**base, "completion_reason": "?"})
    with pytest.raises(ValueError, match="completion reason"):
        await client._on_rithmic_notification({**base, "completion_reason": "R"})
    with pytest.raises(ValueError, match="contract multiple"):
        await client._on_rithmic_notification({**base, "completion_reason": "C"})


@_run_async_test
async def test_order_complete_fill_status_waits_for_exact_exchange_fill_event():
    sdk = FakeSdk()
    client = NativeRithmicClient(sdk, "acct", {"NQZ6": ("CME", 2, Decimal("0.25"))})
    client._submitted_order_ids.add("client-1")
    seen: list[BrokerOrderReport] = []
    client.add_order_listener(seen.append)
    await client._on_rithmic_notification(
        {
            "notify_type": 15,
            "completion_reason": "F",
            "account_id": "acct",
            "symbol": "NQZ6",
            "exchange": "CME",
            "basket_id": "basket-1",
            "user_tag": "client-1",
            "total_fill_size": 2,
        }
    )
    assert seen == []
    assert "client-1" not in client._submitted_order_ids


@_run_async_test
async def test_exchange_reject_callback_reports_reason_through_live_adapter():
    sdk = FakeSdk()
    client = NativeRithmicClient(
        sdk, "acct", {"NQZ6": ("CME", 2, Decimal("0.25"))}, clock_ns=lambda: 99
    )
    client._submitted_order_ids.add("client-1")
    loop = asyncio.new_event_loop()
    adapter = RithmicAdapter(
        client,
        loop,
        BrokerScope("rithmic", "acct"),
        (RithmicInstrument("NQZ6", "CME", Decimal("0.25"), 2),),
    )
    await client._on_sdk_notification(
        {
            "notify_type": 6,
            "account_id": "acct",
            "symbol": "NQZ6",
            "exchange": "CME",
            "basket_id": "basket-1",
            "user_tag": "client-1",
            "text": "risk rejected",
            "sequence_number": "12",
        }
    )
    reports = adapter.poll_reports()
    assert len(reports) == 1
    assert reports[0].status == "rejected"
    assert reports[0].reason == "risk rejected"
    await client.close()
    loop.close()
