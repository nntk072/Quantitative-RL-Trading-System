"""Offline tests for documented Tradovate REST and WebSocket framing."""

import asyncio
from collections import deque
from collections.abc import Callable, Coroutine, Sequence
from functools import wraps
from typing import Any, ParamSpec, TypeVar, cast

import pytest

from integrations.tradovate.native_client import TradovateNativeClient, _verify_account_access
from live.contract.broker import BrokerError

P = ParamSpec("P")
R = TypeVar("R")


def _run_async_test(function: Callable[P, Coroutine[Any, Any, R]]) -> Callable[P, R]:
    @wraps(function)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        return asyncio.run(function(*args, **kwargs))

    return run


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.closed = False

    async def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append((method, url, kwargs))
        if url.endswith("/auth/accessTokenRequest"):
            return {"accessToken": "fake-token"}
        return {"orderId": 7}

    async def close(self) -> None:
        self.closed = True


@_run_async_test
async def test_order_uses_bearer_and_exact_automated_payload() -> None:
    client = object.__new__(TradovateNativeClient)
    client._profile = cast(
        Any,
        type(
            "Profile",
            (),
            {
                "provider_settings": (("rest_url", "https://demo"),),
                "provider_setting": lambda _, k: "acct" if k == "account_spec" else None,
            },
        )(),
    )
    client._scope = cast(Any, type("Scope", (), {"account_id": "42"})())
    client._transport = FakeTransport()
    client._token = "fake-token"
    client._closed = False
    client._close_called = False
    client._order_clients = {}
    result = await client.place_order(
        {
            "accountId": 42,
            "accountSpec": "acct",
            "action": "Buy",
            "symbol": "NQ",
            "orderQty": 1,
            "orderType": "Market",
            "isAutomated": True,
            "text": "client-1",
        }
    )
    assert result["orderId"] == 7
    method, url, call = client._transport.calls[0]
    assert (method, url) == ("POST", "https://demo/order/placeorder")
    assert call["headers"]["Authorization"] == "Bearer fake-token"
    assert call["json"]["isAutomated"] is True
    assert client._order_clients == {7: "client-1"}


@_run_async_test
async def test_reconciliation_fails_closed_without_finality_watermark() -> None:
    client = object.__new__(TradovateNativeClient)
    with pytest.raises(BrokerError, match="does not attest execution finality"):
        await client.reconciliation_snapshot(42, 0, 1)


class FakeSocket:
    def __init__(self, frames: Sequence[str] = ()) -> None:
        import asyncio

        self.frames: list[str] = list(frames)
        self.wait = asyncio.Event()
        self.sent: list[str] = []
        self.closed = False

    async def send(self, frame: str) -> None:
        self.sent.append(frame)

    async def recv(self) -> str:
        if self.frames:
            return self.frames.pop(0)
        await self.wait.wait()
        raise RuntimeError("fake socket disconnected")

    async def close(self) -> None:
        self.closed = True
        self.wait.set()


def _stream_client(frames: Sequence[str]) -> TradovateNativeClient:
    from collections import defaultdict
    from decimal import Decimal
    from types import SimpleNamespace

    from live.contract.value_objects import BrokerScope

    client = object.__new__(TradovateNativeClient)
    client._ws = FakeSocket(frames)
    client._transport = FakeTransport()
    client._closed = False
    client._close_called = False
    client._seq = 0
    client._max_pending = 8
    client._reader_task = None
    client._request_id = 0
    client._pending_requests = {}
    client._stream_error = None
    client._events = defaultdict(deque)
    client._clock_ns = lambda: 100
    client._scope = BrokerScope("tradovate", "42")
    client._symbols = {
        "NQ": cast(
            Any,
            SimpleNamespace(
                symbol="NQ",
                price_tick=Decimal("0.25"),
                provider_quantity_per_lot=Decimal("1"),
                provider_contract_id=9001,
            ),
        )
    }
    client._contracts = {9001: "NQ"}
    client._order_clients = {}
    client._executions_by_id = {}
    return client


@_run_async_test
async def test_official_props_entity_order_frame_normalizes_exact_account() -> None:
    import json

    frame = "a" + json.dumps(
        [
            {
                "e": "props",
                "d": {
                    "entityType": "order",
                    "eventType": "Updated",
                    "entity": {
                        "accountId": 42,
                        "contractId": 9001,
                        "id": 8,
                        "ordStatus": "Working",
                        "text": "client-8",
                    },
                },
            }
        ]
    )
    client = _stream_client([frame])
    reports = await client.poll_reports()
    assert [(r.broker_order_id, r.client_order_id, r.scope.account_id) for r in reports] == [
        ("8", "client-8", "42")
    ]
    assert client.supports_quotes is False
    from live.contract.value_objects import OrderKind

    assert client.supported_order_kinds == {OrderKind.MARKET, OrderKind.LIMIT}
    assert await client.poll_quotes() == []


@_run_async_test
async def test_scoped_fill_property_normalizes_exact_ticks_lots_and_time() -> None:
    import json

    client = _stream_client(
        [
            "a"
            + json.dumps(
                [
                    {
                        "e": "props",
                        "d": {
                            "entityType": "fill",
                            "eventType": "Created",
                            "entity": {
                                "id": 91,
                                "orderId": 8,
                                "contractId": 9001,
                                "timestamp": "2026-12-22T12:00:00Z",
                                "action": "Buy",
                                "qty": 2,
                                "price": 20500.25,
                            },
                        },
                    }
                ]
            )
        ]
    )
    client._order_clients = {8: "client-8"}

    rows = await client.poll_executions()

    assert len(rows) == 1
    assert (
        rows[0].execution_id,
        rows[0].broker_order_id,
        rows[0].client_order_id,
        rows[0].side.value,
        rows[0].lots,
        rows[0].price_ticks,
        rows[0].symbol,
        rows[0].scope.account_id,
    ) == ("91", "8", "client-8", "buy", 2, 82001, "NQ", "42")
    assert rows[0].source_ns == 1_797_940_800_000_000_000


@_run_async_test
async def test_duplicate_fill_property_is_idempotent() -> None:
    import json

    def frame(event_type: str) -> str:
        return "a" + json.dumps(
            [
                {
                    "e": "props",
                    "d": {
                        "entityType": "fill",
                        "eventType": event_type,
                        "entity": {
                            "id": 91,
                            "orderId": 8,
                            "contractId": 9001,
                            "timestamp": "2026-12-22T12:00:00Z",
                            "action": "Buy",
                            "qty": 2,
                            "price": 20500.25,
                        },
                    },
                }
            ]
        )

    client = _stream_client([frame("Created"), frame("Updated")])
    client._order_clients = {8: "client-8"}

    rows = await client.poll_executions()

    assert len(rows) == 1
    assert rows[0].execution_id == "91"


@_run_async_test
async def test_conflicting_fill_update_fails_closed() -> None:
    import json

    def frame(price: float) -> str:
        return "a" + json.dumps(
            [
                {
                    "e": "props",
                    "d": {
                        "entityType": "fill",
                        "eventType": "Updated",
                        "entity": {
                            "id": 91,
                            "orderId": 8,
                            "contractId": 9001,
                            "timestamp": "2026-12-22T12:00:00Z",
                            "action": "Buy",
                            "qty": 2,
                            "price": price,
                        },
                    },
                }
            ]
        )

    client = _stream_client([frame(20500.25), frame(20500.5)])
    client._order_clients = {8: "client-8"}

    with pytest.raises(BrokerError, match="conflicting economics"):
        await client.poll_executions()


@_run_async_test
async def test_fill_with_non_tick_price_fails_closed() -> None:
    import json

    client = _stream_client(
        [
            "a"
            + json.dumps(
                [
                    {
                        "e": "props",
                        "d": {
                            "entityType": "fill",
                            "eventType": "Created",
                            "entity": {
                                "id": 91,
                                "orderId": 8,
                                "contractId": 9001,
                                "timestamp": "2026-12-22T12:00:00Z",
                                "action": "Buy",
                                "qty": 2,
                                "price": 20500.125,
                            },
                        },
                    }
                ]
            )
        ]
    )

    with pytest.raises(BrokerError, match="exact configured lot and tick"):
        await client.poll_executions()


@_run_async_test
@pytest.mark.parametrize("frame", ["a{bad", "a{}", "xpayload", "a[null]"])
async def test_malformed_frames_fail_closed(frame: str) -> None:
    client = _stream_client([frame])
    with pytest.raises(BrokerError):
        await client.poll_quotes()
    assert client._closed


@_run_async_test
async def test_wrong_account_and_unknown_route_fail_closed() -> None:
    import json

    client = _stream_client(
        [
            "a"
            + json.dumps(
                [
                    {
                        "e": "props",
                        "d": {
                            "entityType": "order",
                            "entity": {
                                "accountId": 43,
                                "contractId": 9001,
                                "id": 8,
                                "ordStatus": "Working",
                                "text": "client-8",
                            },
                        },
                    }
                ]
            )
        ]
    )
    with pytest.raises(BrokerError, match="account"):
        await client.poll_reports()
    assert client._closed


@_run_async_test
async def test_queue_overflow_and_server_close_fail_closed() -> None:
    import json

    client = _stream_client(
        [
            "a"
            + json.dumps(
                [
                    {
                        "e": "props",
                        "d": {
                            "entityType": "order",
                            "entity": {
                                "accountId": 42,
                                "contractId": 9001,
                                "id": 8,
                                "ordStatus": "Working",
                                "text": "client-8",
                            },
                        },
                    }
                    for _ in range(9)
                ]
            )
        ]
    )
    with pytest.raises(BrokerError, match="overflow"):
        await client.poll_quotes()
    assert client._closed
    client = _stream_client(["c{}"])
    with pytest.raises(BrokerError, match="closed by server"):
        await client.poll_quotes()


@_run_async_test
async def test_standard_async_websocket_reader_handles_unsupported_market_events() -> None:
    client = _stream_client(["a[]"])
    assert await client.poll_quotes() == []
    await client.close()


@_run_async_test
async def test_connect_checks_entitlements_before_transport_creation() -> None:
    from types import SimpleNamespace

    from live.contract.provider import BrokerProfile, ProviderKind
    from live.contract.value_objects import BrokerScope

    calls = []
    profile = cast(
        BrokerProfile,
        SimpleNamespace(
            provider_id=ProviderKind.TRADOVATE,
            enabled=True,
            market_data_entitlement_verified=False,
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


@_run_async_test
async def test_connect_rejects_insecure_endpoints_before_transport_creation() -> None:
    from types import SimpleNamespace

    from live.contract.provider import ProviderKind
    from live.contract.value_objects import BrokerScope

    calls: list[object] = []
    profile = SimpleNamespace(
        provider_id=ProviderKind.TRADOVATE,
        enabled=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        credential_refs=(SimpleNamespace(field="name"), SimpleNamespace(field="password")),
        provider_settings=(
            ("app_id", "app"),
            ("app_version", "1"),
            ("cid", "client"),
            ("device_id", "device"),
            ("rest_url", "http://example.test"),
            ("ws_url", "ws://example.test"),
        ),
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


@_run_async_test
async def test_connect_uses_declared_default_transport_when_not_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from live.contract.provider import ProviderKind
    from live.contract.value_objects import BrokerScope

    created: list[object] = []

    class DefaultTransport:
        def __init__(self, *, profile: object) -> None:
            created.append(profile)

        async def request(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            return {}

    monkeypatch.setattr("integrations.tradovate.transport.TradovateTransport", DefaultTransport)
    profile = SimpleNamespace(
        provider_id=ProviderKind.TRADOVATE,
        enabled=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        credential_refs=(SimpleNamespace(field="name"), SimpleNamespace(field="password")),
        provider_settings=(
            ("app_id", "app"),
            ("app_version", "1"),
            ("cid", "client"),
            ("device_id", "device"),
            ("rest_url", "https://example.test"),
            ("ws_url", "wss://example.test"),
        ),
        scope=BrokerScope("tradovate", "42"),
    )

    test_cred = "unit-fixture"
    with pytest.raises(BrokerError, match="no access token"):
        await TradovateNativeClient.connect(
            cast(Any, profile), {"name": "user", "password": test_cred}
        )

    assert created == [profile]


@_run_async_test
async def test_connect_failure_closes_websocket_reader_and_transport() -> None:
    from types import SimpleNamespace

    from live.contract.provider import ProviderKind
    from live.contract.value_objects import BrokerScope

    socket = FakeSocket(['a[{"i":1,"s":401,"d":{"reason":"denied"}}]'])

    class ConnectingTransport(FakeTransport):
        async def request(self, method: str, url: str, **kwargs: Any) -> Any:
            self.calls.append((method, url, kwargs))
            if url.endswith("/auth/accessTokenRequest"):
                return {"accessToken": "fake-token"}
            if url.endswith("/account/list"):
                return [{"id": 42, "userId": 17, "active": True}]
            return {"orderId": 7}

        async def websocket(self, _url: str, _token: str) -> FakeSocket:
            return socket

    transport = ConnectingTransport()
    profile = SimpleNamespace(
        provider_id=ProviderKind.TRADOVATE,
        enabled=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        credential_refs=(SimpleNamespace(field="name"), SimpleNamespace(field="password")),
        provider_settings=(
            ("app_id", "app"),
            ("app_version", "1"),
            ("cid", "client"),
            ("device_id", "device"),
            ("rest_url", "https://example.test"),
            ("ws_url", "wss://example.test"),
        ),
        provider_setting=lambda name: "account" if name == "account_spec" else None,
        instruments=(SimpleNamespace(provider_symbol="NQ", provider_contract_id=9001),),
        scope=BrokerScope("tradovate", "42"),
    )

    test_cred = "unit-fixture"
    with pytest.raises(BrokerError, match="returned an error"):
        await TradovateNativeClient.connect(
            cast(Any, profile),
            {"name": "user", "password": test_cred},
            transport_factory=lambda **_kwargs: transport,
        )

    assert socket.closed
    assert transport.closed


@_run_async_test
async def test_connect_scopes_user_sync_to_verified_account_id() -> None:
    import json
    from types import SimpleNamespace

    from live.contract.provider import ProviderKind
    from live.contract.value_objects import BrokerScope

    class SyncSocket(FakeSocket):
        def __init__(self) -> None:
            super().__init__()
            self.responses: asyncio.Queue[str] = asyncio.Queue()

        async def send(self, frame: str) -> None:
            self.sent.append(frame)
            request_id = int(frame.split("\n", 2)[1])
            await self.responses.put(f'a[{{"i":{request_id},"s":200,"d":{{}}}}]')

        async def recv(self) -> str:
            return await self.responses.get()

    socket = SyncSocket()

    class ConnectingTransport(FakeTransport):
        async def request(self, method: str, url: str, **kwargs: Any) -> Any:
            self.calls.append((method, url, kwargs))
            if url.endswith("/auth/accessTokenRequest"):
                return {"accessToken": "fake-token"}
            if url.endswith("/account/list"):
                return [{"id": 42, "userId": 17, "active": True}]
            raise AssertionError(f"unexpected request {method} {url}")

        async def websocket(self, _url: str, _token: str) -> FakeSocket:
            return socket

    transport = ConnectingTransport()
    profile = SimpleNamespace(
        provider_id=ProviderKind.TRADOVATE,
        enabled=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        credential_refs=(SimpleNamespace(field="name"), SimpleNamespace(field="password")),
        provider_settings=(
            ("app_id", "app"),
            ("app_version", "1"),
            ("cid", "client"),
            ("device_id", "device"),
            ("rest_url", "https://example.test"),
            ("ws_url", "wss://example.test"),
        ),
        provider_setting=lambda name: "account" if name == "account_spec" else None,
        instruments=(SimpleNamespace(provider_symbol="NQ", provider_contract_id=9001),),
        scope=BrokerScope("tradovate", "42"),
    )

    test_cred = "unit-fixture"
    client = await TradovateNativeClient.connect(
        cast(Any, profile),
        {"name": "user", "password": test_cred},
        transport_factory=lambda **_kwargs: transport,
    )

    sync_request = next(frame for frame in socket.sent if frame.startswith("user/syncrequest\n"))
    assert json.loads(sync_request.split("\n", 3)[3]) == {"accounts": [42]}
    assert [(method, url.rsplit("/", 1)[-1]) for method, url, _ in transport.calls] == [
        ("POST", "accessTokenRequest"),
        ("GET", "list"),
    ]
    assert transport.calls[1][2]["headers"]["Authorization"] == "Bearer fake-token"
    await client.close()


@_run_async_test
async def test_account_access_verification_rejects_missing_or_ambiguous_scope() -> None:
    class AccountTransport:
        def __init__(self, rows: object) -> None:
            self.rows = rows

        async def request(self, *_args: object, **_kwargs: object) -> object:
            return self.rows

    for rows in (
        [{"id": 43, "active": True}],
        [{"id": 42, "active": False}],
        [{"id": 42, "active": True}, {"id": 42, "active": True}],
    ):
        with pytest.raises(BrokerError, match="missing, ambiguous, or inactive"):
            await _verify_account_access(
                AccountTransport(rows), "https://example.test", "token", 42
            )


@_run_async_test
async def test_websocket_request_uses_four_fields_and_matches_response_id() -> None:
    client = _stream_client(['a[{"i":1,"s":200,"d":{"ok":true}}]'])
    result = await client._ws_request("authorize", "fake-token")
    assert result == {"ok": True}
    assert client._ws.sent == ["authorize\n1\n\nfake-token"]
    await client.close()


@_run_async_test
async def test_websocket_heartbeat_replies_with_empty_array() -> None:
    client = _stream_client(["h"])
    await client._drain()
    await asyncio.sleep(0)
    assert client._ws.sent == ["[]"]
    await client.close()
