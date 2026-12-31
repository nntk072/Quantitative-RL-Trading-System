"""Offline contracts for the injectable CQG native transport boundary."""

import asyncio
import sys
from collections.abc import Callable, Coroutine
from decimal import Decimal
from functools import wraps
from types import SimpleNamespace
from typing import Any, ParamSpec, TypeVar, cast

import pytest

from integrations.cqg_webapi.native_client import CQGNativeClient, CQGWebSocketTransport
from live.contract.reconcile import BrokerSnapshot, SnapshotPart
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerScope,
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


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.result: object = "chain-1"
        self.closed = False

    async def invoke(self, operation: str, **fields: object) -> object:
        self.calls.append((operation, fields))
        return self.result

    async def close(self) -> None:
        self.closed = True

    async def send_client_message(self, message: object) -> None:
        self.calls.append(("send_client_message", {"message": message}))

    async def receive_server_message(self) -> object:
        raise RuntimeError("unexpected fake message receive")


class Repeated:
    def __init__(self, item_factory: Callable[[], SimpleNamespace] | None = None) -> None:
        self.item_factory = item_factory
        self.items: list[SimpleNamespace] = []

    def add(self) -> SimpleNamespace:
        value = (
            self.item_factory()
            if self.item_factory is not None
            else SimpleNamespace(account_ids=[], subscription_scopes=[])
        )
        self.items.append(value)
        return value


class ClientMessage:
    def __init__(self) -> None:
        self.logon = SimpleNamespace()
        self.pong = SimpleNamespace(token="", ping_utc_time=0, pong_utc_time=0)
        self.order_requests = Repeated(
            lambda: SimpleNamespace(
                new_order=SimpleNamespace(order=SimpleNamespace(qty=SimpleNamespace())),
                cancel_order=SimpleNamespace(),
            )
        )
        self.trade_subscriptions = Repeated()
        self.market_data_subscriptions = Repeated()

    def SerializeToString(self) -> object:
        return self


class ServerMessage:
    def ParseFromString(self, raw: object) -> None:
        self.logon_result = getattr(raw, "logon_result", None)
        self.ping = getattr(raw, "ping", None)
        self.trade_subscription_statuses = getattr(raw, "trade_subscription_statuses", [])
        self.order_statuses = getattr(raw, "order_statuses", [])
        self.order_request_rejects = getattr(raw, "order_request_rejects", [])


class FakeSocket:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[object] = asyncio.Queue()
        self.sent: list[object] = []
        self.closed = False

    async def send(self, value: object) -> None:
        self.sent.append(value)

    async def recv(self) -> object:
        return await self.incoming.get()

    async def close(self) -> None:
        self.closed = True


def _pb() -> SimpleNamespace:
    return SimpleNamespace(ClientMsg=ClientMessage, ServerMsg=ServerMessage)


async def _queue_successful_order_subscription(socket: FakeSocket) -> None:
    await socket.incoming.put(SimpleNamespace(logon_result=SimpleNamespace(result_code=0)))
    await socket.incoming.put(
        SimpleNamespace(trade_subscription_statuses=[SimpleNamespace(id=1, status_code=0)])
    )


def test_native_client_exposes_only_implemented_capabilities() -> None:
    assert CQGNativeClient.supports_quotes is False
    assert CQGNativeClient.supports_reconciliation is False
    assert CQGNativeClient.supports_execution_finality is False
    assert CQGNativeClient.supported_order_kinds == frozenset({OrderKind.MARKET})


@pytest.mark.parametrize("transaction_status", [7, 9, 10])
def test_unsupported_cancel_or_modify_outcome_fails_closed(transaction_status: int) -> None:
    route = SimpleNamespace(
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
                trans_id=1,
                trans_utc_timestamp=SimpleNamespace(seconds=100, nanos=0),
            )
        ],
    )

    with pytest.raises(RuntimeError, match="unsupported CQG transaction status"):
        client._normalize_order_status(status, "chain-a", "order-a", 7912)


@pytest.mark.parametrize("transaction_status", [13, 14, 15])
def test_fill_correction_transaction_requires_reconciliation(transaction_status: int) -> None:
    route = SimpleNamespace(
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

    with pytest.raises(RuntimeError, match="fill correction, cancel, or bust requires"):
        client._normalize_order_status(status, "chain-a", "order-a", 7912)


@_run_async_test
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
                "account_id": 42,
                "contract_id": 7912,
                "client_order_id": "client-1",
                "side": Side.BUY,
                "quantity": 2,
                "order_type": OrderKind.LIMIT,
                "limit_price": Decimal("5000.25"),
            },
        )
    ]


@_run_async_test
async def test_account_scope_mismatch_fails_before_transport_call() -> None:
    transport = FakeTransport()
    client = CQGNativeClient(transport, 42)
    with pytest.raises(ValueError, match="configured account"):
        await client.cancel_order(43, "order-1")
    assert transport.calls == []


@_run_async_test
async def test_reconciliation_refuses_unproven_finality() -> None:
    transport = FakeTransport()
    scope = BrokerScope("cqg_webapi", "42")
    transport.result = BrokerSnapshot(
        "sync-1",
        scope,
        1,
        10,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10, 10, 1, 10, scope),
        execution_final_through_ns=None,
    )
    client = CQGNativeClient(transport, 42)
    with pytest.raises(RuntimeError, match="finality is unproven"):
        await client.reconciliation_snapshot(42, 1, 10)


@_run_async_test
async def test_close_is_idempotent_and_blocks_later_calls() -> None:
    transport = FakeTransport()
    client = CQGNativeClient(transport, 42)
    await client.close()
    await client.close()
    assert transport.closed
    with pytest.raises(RuntimeError, match="closed"):
        await client.poll_quotes()


@_run_async_test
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
    assert len(socket.sent) == 2
    await socket.incoming.put(SimpleNamespace(ping=SimpleNamespace(token="t1", ping_utc_time=55)))
    for _ in range(20):
        if len(socket.sent) > 4:
            break
        await asyncio.sleep(0)
    pong = cast(ClientMessage, socket.sent[-1]).pong
    assert pong.token == "t1" and pong.ping_utc_time == 55 and pong.pong_utc_time > 0
    await transport.close()
    assert socket.closed


@_run_async_test
async def test_websocket_subscription_failure_closes_socket() -> None:
    socket = FakeSocket()
    await socket.incoming.put(SimpleNamespace(logon_result=SimpleNamespace(result_code=0)))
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


@_run_async_test
async def test_websocket_subscription_confirmation_timeout_closes_socket() -> None:
    socket = FakeSocket()
    await socket.incoming.put(SimpleNamespace(logon_result=SimpleNamespace(result_code=0)))

    with pytest.raises(TimeoutError, match="order subscription confirmation timed out"):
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
            timeout=0.01,
        )

    assert socket.closed


@_run_async_test
async def test_websocket_waits_through_subscription_disconnect_and_keeps_messages() -> None:
    socket = FakeSocket()
    await socket.incoming.put(SimpleNamespace(logon_result=SimpleNamespace(result_code=0)))
    disconnected = SimpleNamespace(
        trade_subscription_statuses=[SimpleNamespace(id=1, status_code=1)],
        order_statuses=[SimpleNamespace(chain_order_id="snapshot-order")],
    )
    restored = SimpleNamespace(trade_subscription_statuses=[SimpleNamespace(id=1, status_code=0)])
    await socket.incoming.put(disconnected)
    await socket.incoming.put(restored)

    transport = await CQGWebSocketTransport.open(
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
    first = await transport.receive_server_message()
    second = await transport.receive_server_message()
    await transport.close()

    assert first.trade_subscription_statuses == []
    assert first.order_statuses[0].chain_order_id == "snapshot-order"
    assert second.trade_subscription_statuses[0].status_code == 0
    assert transport.order_subscription_ready


@_run_async_test
async def test_native_client_keeps_order_submission_blocked_after_disconnect() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    client = CQGNativeClient(transport, 42, _pb())
    assert transport.order_subscription_ready

    await socket.incoming.put(
        SimpleNamespace(trade_subscription_statuses=[SimpleNamespace(id=1, status_code=1)])
    )
    for _ in range(20):
        if not transport.order_subscription_ready:
            break
        await asyncio.sleep(0)
    await socket.incoming.put(
        SimpleNamespace(trade_subscription_statuses=[SimpleNamespace(id=1, status_code=0)])
    )
    for _ in range(20):
        await asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="order subscription is not ready"):
        await client.submit_order(42, 7912, "order-a", Side.BUY, 1, OrderKind.MARKET, None)
    with pytest.raises(RuntimeError, match="order subscription is not ready"):
        await client.poll_reports()

    assert len(socket.sent) == 2
    await client.close()


@_run_async_test
async def test_server_pings_do_not_expire_message_waiter() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    pending = asyncio.create_task(transport.receive_server_message())
    for token in ("t1", "t2"):
        await asyncio.sleep(0.06)
        await socket.incoming.put(
            SimpleNamespace(ping=SimpleNamespace(token=token, ping_utc_time=55))
        )
    await asyncio.sleep(0.06)
    expected = SimpleNamespace(order_statuses=[])
    await socket.incoming.put(expected)

    message = await asyncio.wait_for(pending, 0.3)
    await transport.close()

    assert message.order_statuses == expected.order_statuses


@_run_async_test
async def test_websocket_logon_failure_closes_socket() -> None:
    socket = FakeSocket()
    await socket.incoming.put(SimpleNamespace(logon_result=SimpleNamespace(result_code=1)))

    with pytest.raises(RuntimeError, match="logon failed"):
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


@_run_async_test
async def test_websocket_invalid_account_closes_injected_socket() -> None:
    socket = FakeSocket()

    with pytest.raises(ValueError, match="account ID must be positive"):
        await CQGWebSocketTransport.open(
            _pb(),
            0,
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


@_run_async_test
async def test_websocket_reader_overflow_fails_closed() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    transport._inbox = asyncio.Queue(maxsize=1)
    await socket.incoming.put(SimpleNamespace())
    await socket.incoming.put(SimpleNamespace())
    for _ in range(20):
        if transport._failure is not None:
            break
        await asyncio.sleep(0)
    assert transport._failure is not None
    assert socket.closed
    with pytest.raises(RuntimeError, match="reader failed"):
        await transport.receive_server_message()


@_run_async_test
async def test_native_order_is_bound_to_transport_account_and_contract() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    client = CQGNativeClient(transport, 42, _pb())
    with pytest.raises(ValueError, match="configured account"):
        await client.submit_order(43, 7912, "c1", Side.BUY, 1, OrderKind.MARKET, None)
    with pytest.raises(ValueError, match="configured contracts"):
        await client.submit_order(42, 9000, "c1", Side.BUY, 1, OrderKind.MARKET, None)
    assert len(socket.sent) == 2
    await transport.close()


@_run_async_test
async def test_native_order_rejects_non_enum_side_before_sending() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    client = CQGNativeClient(transport, 42, _pb())

    with pytest.raises(ValueError, match="CQG order requires a supported side"):
        await asyncio.wait_for(
            client.submit_order(42, 7912, "order-a", cast(Side, "buy"), 1, OrderKind.MARKET, None),
            0.1,
        )

    assert len(socket.sent) == 2
    await client.close()


@_run_async_test
async def test_native_order_rejects_quantity_outside_cqg_decimal_range() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    client = CQGNativeClient(transport, 42, _pb())

    with pytest.raises(ValueError, match="positive decimal range"):
        await asyncio.wait_for(
            client.submit_order(42, 7912, "order-a", Side.BUY, 1 << 63, OrderKind.MARKET, None),
            0.1,
        )

    assert len(socket.sent) == 2
    await client.close()


@_run_async_test
async def test_concurrent_orders_route_statuses_and_rejects_by_client_order_id() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    client = CQGNativeClient(transport, 42, _pb())
    requests = [
        asyncio.create_task(
            client.submit_order(42, 7912, client_id, Side.BUY, 1, OrderKind.MARKET, None)
        )
        for client_id in ("order-a", "order-b", "order-c", "order-d")
    ]
    for _ in range(20):
        if len(socket.sent) == 6:
            break
        await asyncio.sleep(0)
    assert len(socket.sent) == 6
    order_messages = [cast(ClientMessage, message) for message in socket.sent[2:]]
    rejected_request_id = next(
        message.order_requests.items[0].request_id
        for message in order_messages
        if message.order_requests.items[0].new_order.order.cl_order_id == "order-c"
    )
    await socket.incoming.put(
        SimpleNamespace(
            order_statuses=[
                SimpleNamespace(
                    order=SimpleNamespace(account_id=42, contract_id=7912, cl_order_id="order-b"),
                    chain_order_id="chain-b",
                ),
                SimpleNamespace(
                    order=SimpleNamespace(account_id=42, contract_id=7912, cl_order_id="order-a"),
                    chain_order_id="chain-a",
                ),
                SimpleNamespace(
                    order=SimpleNamespace(account_id=43, contract_id=7912, cl_order_id="order-d"),
                    chain_order_id="wrong-scope",
                ),
            ],
            order_request_rejects=[
                SimpleNamespace(request_id=rejected_request_id, text_message="rejected")
            ],
        )
    )
    results = await asyncio.wait_for(asyncio.gather(*requests, return_exceptions=True), 0.5)
    await client.close()

    assert results[:2] == ["chain-a", "chain-b"]
    assert isinstance(results[2], RuntimeError)
    assert str(results[2]) == "CQG rejected order"
    assert isinstance(results[3], RuntimeError)
    assert str(results[3]) == "CQG OrderStatus scope differs from submitted order"


@_run_async_test
async def test_canceled_order_wait_keeps_late_status_correlated() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    client = CQGNativeClient(transport, 42, _pb())
    request = asyncio.create_task(
        client.submit_order(42, 7912, "order-a", Side.BUY, 1, OrderKind.MARKET, None)
    )
    for _ in range(20):
        if len(socket.sent) == 3:
            break
        await asyncio.sleep(0)
    assert len(socket.sent) == 3
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    await socket.incoming.put(
        SimpleNamespace(
            order_statuses=[
                SimpleNamespace(
                    order=SimpleNamespace(account_id=42, contract_id=7912, cl_order_id="order-a"),
                    chain_order_id="chain-a",
                )
            ]
        )
    )
    for _ in range(20):
        if "order-a" not in client._pending_orders:
            break
        await asyncio.sleep(0)
    await client.close()

    assert "order-a" not in client._pending_orders


@_run_async_test
async def test_order_stream_normalizes_acknowledgement_and_exact_fill() -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    transport = await CQGWebSocketTransport.open(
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
    route = SimpleNamespace(
        symbol="NQ",
        provider_contract_id=7912,
        price_tick=Decimal("0.25"),
        provider_quantity_per_lot=Decimal("1"),
    )
    client = CQGNativeClient(transport, 42, _pb(), instrument_routes=(route,))
    request = asyncio.create_task(
        client.submit_order(42, 7912, "order-a", Side.BUY, 2, OrderKind.MARKET, None)
    )
    for _ in range(20):
        if len(socket.sent) == 3:
            break
        await asyncio.sleep(0)
    assert len(socket.sent) == 3
    await socket.incoming.put(
        SimpleNamespace(
            order_statuses=[
                SimpleNamespace(
                    account_id=42,
                    chain_order_id="chain-a",
                    order=SimpleNamespace(
                        account_id=42,
                        contract_id=7912,
                        cl_order_id="order-a",
                    ),
                    transaction_statuses=[
                        SimpleNamespace(
                            status=3,
                            trans_id=1,
                            cl_order_id="order-a",
                            trans_utc_timestamp=SimpleNamespace(seconds=100, nanos=250_000_000),
                        ),
                        SimpleNamespace(
                            status=11,
                            trans_id=2,
                            cl_order_id="order-a",
                            trans_utc_timestamp=SimpleNamespace(seconds=101, nanos=500_000_000),
                            trades=[
                                SimpleNamespace(
                                    trade_id="trade-a",
                                    contract_id=7912,
                                    side=1,
                                    qty=SimpleNamespace(significand=2, exponent=0),
                                    price_correct=5000.25,
                                    trade_utc_timestamp=SimpleNamespace(
                                        seconds=101,
                                        nanos=500_000_000,
                                    ),
                                )
                            ],
                        ),
                    ],
                )
            ]
        )
    )
    assert await asyncio.wait_for(request, 0.3) == "chain-a"

    reports = await client.poll_reports()
    executions = await client.poll_executions()
    await client.close()

    assert len(reports) == 1
    assert reports[0].broker_order_id == "chain-a"
    assert reports[0].client_order_id == "order-a"
    assert reports[0].status == "accepted"
    assert reports[0].sequence == 1
    assert reports[0].source_ns == 100_250_000_000
    assert len(executions) == 1
    assert executions[0].execution_id == "trade-a"
    assert executions[0].broker_order_id == "chain-a"
    assert executions[0].client_order_id == "order-a"
    assert executions[0].lots == 2
    assert executions[0].price_ticks == 20_001
    assert executions[0].source_ns == 101_500_000_000
    assert executions[0].scope == BrokerScope("cqg_webapi", "42")
    assert executions[0].symbol == "NQ"


@_run_async_test
async def test_connect_profile_uses_exact_refs_settings_account_and_contracts(monkeypatch) -> None:
    socket = FakeSocket()
    await _queue_successful_order_subscription(socket)
    monkeypatch.setitem(sys.modules, "fake_cqg_generated", _pb())
    profile = SimpleNamespace(
        provider_id="cqg_webapi",
        enabled=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        scope=BrokerScope("cqg_webapi", "42"),
        credential_refs=(SimpleNamespace(field="username"), SimpleNamespace(field="password")),
        provider_settings=(
            ("url", "wss://test.invalid"),
            ("client_app_id", "app"),
            ("client_version", "v1"),
        ),
        instruments=(
            SimpleNamespace(
                symbol="NQ",
                provider_contract_id=7912,
                price_tick=Decimal("0.25"),
                provider_quantity_per_lot=Decimal("1"),
            ),
            SimpleNamespace(
                symbol="ES",
                provider_contract_id=8123,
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
