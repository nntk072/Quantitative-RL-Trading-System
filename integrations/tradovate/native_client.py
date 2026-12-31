"""Tradovate REST and WebSocket JSON binding over injected transports."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal, DecimalException
from time import time_ns
from typing import Any, cast
from urllib.parse import urlsplit

from live.contract.broker import BrokerError
from live.contract.provider import BrokerProfile, InstrumentRoute, ProviderKind
from live.contract.reconcile import BrokerSnapshot
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    Execution,
    MarketQuote,
    OrderKind,
    PositionSnapshot,
    Side,
)

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


async def _verify_account_access(
    transport: Any, rest_url: str, token: str, account_id: int
) -> None:
    """Require the authenticated Tradovate user to expose the exact configured account.

    Args:
        transport: Injected network or protocol transport.
        rest_url: Value for ``rest_url`` (str).
        token: Bearer or session authentication token.
        account_id: Configured broker account identifier.
    """
    try:
        rows = await transport.request(
            "GET",
            rest_url.rstrip("/") + "/account/list",
            headers={
                "Authorization": "Bearer " + token,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
    except Exception as exc:
        raise BrokerError("Tradovate account access verification failed") from exc
    if not isinstance(rows, list):
        raise BrokerError("Tradovate account list response is malformed")
    matches = [
        row
        for row in rows
        if isinstance(row, Mapping) and type(row.get("id")) is int and row.get("id") == account_id
    ]
    if len(matches) != 1 or matches[0].get("active") is not True:
        raise BrokerError("Tradovate profile account is missing, ambiguous, or inactive")


class TradovateNativeClient:
    """Use documented REST auth/orders and WebSocket sync frames without owning I/O libs.

    ``transport.request(method, url, json=..., headers=...)`` performs HTTP;
    ``transport.websocket(url, token)`` returns an object with async ``send`` and
    an async ``recv()`` method. A bounded background reader consumes frames; transports are injected so tests cannot reach a broker.
    """

    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    supports_quotes = False
    supports_reconciliation = False
    supports_execution_finality = False

    def __init__(
        self,
        profile: BrokerProfile,
        transport: Any,
        token: str,
        *,
        clock_ns: Callable[[], int] = time_ns,
    ) -> None:
        """Bind an enabled Tradovate profile to its injected transport and token.

        Args:
            profile: Exact enabled profile with numeric account and instrument routes.
            transport: HTTP and WebSocket transport implementation.
            token: Nonempty access token returned by Tradovate authentication.
            clock_ns: Local receive-time clock used for normalized events.
        """
        if profile.provider_id != ProviderKind.TRADOVATE or not profile.enabled:
            raise BrokerError("Tradovate requires an enabled exact profile")
        if (
            profile.scope.venue != ProviderKind.TRADOVATE
            or not profile.scope.account_id.isdecimal()
            or str(int(profile.scope.account_id)) != profile.scope.account_id
        ):
            raise BrokerError("Tradovate profile requires canonical numeric account ID")
        if not profile.provider_setting("account_spec") or not profile.instruments:
            raise BrokerError("Tradovate profile requires exact account_spec and instruments")
        if not isinstance(token, str) or not token.strip():
            raise BrokerError("Tradovate access token is malformed")
        self._profile, self._transport, self._token, self._clock_ns = (
            profile,
            transport,
            token,
            clock_ns,
        )
        self._scope = profile.scope
        self._symbols = {route.provider_symbol: route for route in profile.instruments}
        self._contracts = {
            route.provider_contract_id: route.provider_symbol
            for route in profile.instruments
            if route.provider_contract_id is not None
        }
        self._order_clients: dict[int, str] = {}
        self._ws: Any = None
        self._closed = False
        self._close_called = False
        self._seq = 0
        self._events: dict[str, deque[Any]] = defaultdict(deque)
        self._max_pending = 4096
        self._executions_by_id: dict[str, Execution] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._request_id = 0
        self._pending_requests: dict[int, asyncio.Future[Any]] = {}
        self._stream_error: BrokerError | None = None

    @classmethod
    async def connect(
        cls,
        profile: BrokerProfile,
        credentials: Mapping[str, str],
        *,
        transport_factory: Callable[..., Any] | None = None,
        clock_ns: Callable[[], int] = time_ns,
    ) -> TradovateNativeClient:
        """Authenticate and synchronize an enabled profile over HTTPS and WSS.

        Args:
            profile: Enabled Tradovate profile with verified entitlements and endpoints.
            credentials: Values matching the profile's credential references exactly.
            transport_factory: Optional injected transport constructor for offline use.
            clock_ns: Local receive-time clock used for normalized events.

        Returns:
            An authenticated client after authorization and account sync complete.
        """
        if profile.provider_id != ProviderKind.TRADOVATE or not profile.enabled:
            raise BrokerError("Tradovate connection requires an enabled Tradovate profile")
        scope = getattr(profile, "scope", None)
        if (
            not isinstance(scope, BrokerScope)
            or scope.venue != ProviderKind.TRADOVATE
            or not scope.account_id.isdecimal()
            or str(int(scope.account_id)) != scope.account_id
        ):
            raise BrokerError("Tradovate profile requires a canonical numeric account ID")
        if (
            not profile.market_data_entitlement_verified
            or not profile.order_api_entitlement_verified
        ):
            raise BrokerError(
                "Tradovate profile lacks verified market-data and order-API entitlements"
            )
        creds = dict(credentials)
        refs = {ref.field for ref in profile.credential_refs}
        if not refs or set(creds) != refs or any(not v for v in creds.values()):
            raise BrokerError("Tradovate credentials must exactly match profile references")
        settings = dict(profile.provider_settings)
        required = ("app_id", "app_version", "cid", "device_id", "rest_url", "ws_url")
        if any(not settings.get(k) for k in required) or not {"name", "password"} <= refs:
            raise BrokerError("Tradovate profile lacks required app settings or auth credentials")
        rest_url = urlsplit(settings["rest_url"])
        ws_url = urlsplit(settings["ws_url"])
        if (
            rest_url.scheme != "https"
            or not rest_url.hostname
            or rest_url.username is not None
            or rest_url.password is not None
            or ws_url.scheme != "wss"
            or not ws_url.hostname
            or ws_url.username is not None
            or ws_url.password is not None
        ):
            raise BrokerError("Tradovate profile requires credential-safe HTTPS and WSS endpoints")
        if transport_factory is None:
            from integrations.tradovate.transport import TradovateTransport

            transport = TradovateTransport(profile=profile)
        else:
            transport = transport_factory(profile=profile)
        if hasattr(transport, "__await__"):
            transport = await transport
        client: TradovateNativeClient | None = None
        try:
            body = {
                "name": creds["name"],
                "password": creds["password"],
                "appId": settings["app_id"],
                "appVersion": settings["app_version"],
                "cid": settings["cid"],
                "deviceId": settings["device_id"],
                "sec": creds.get("sec", ""),
            }
            response = await transport.request(
                "POST",
                rest_url.geturl().rstrip("/") + "/auth/accessTokenRequest",
                json=body,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
            if (
                not isinstance(response, Mapping)
                or not isinstance(response.get("accessToken"), str)
                or not response["accessToken"].strip()
            ):
                raise BrokerError("Tradovate auth returned no access token")
            account_id = int(scope.account_id)
            await _verify_account_access(
                transport, rest_url.geturl(), response["accessToken"], account_id
            )
            client = cls(profile, transport, response["accessToken"], clock_ns=clock_ns)
            client._ws = await transport.websocket(ws_url.geturl(), response["accessToken"])
            client._start_reader()
            await client._ws_request("authorize", response["accessToken"])
            await client._ws_request(
                "user/syncrequest",
                json.dumps({"accounts": [account_id]}),
            )
            return client
        except BaseException:
            if client is not None:
                with suppress(Exception):
                    await client.close()
            else:
                close = getattr(transport, "close", None)
                if callable(close):
                    result = close()
                    if hasattr(result, "__await__"):
                        await result
            raise

    async def _post(self, path: str, payload: Mapping[str, object]) -> Any:
        """POST one authenticated JSON request and convert ambiguous failures to BrokerError.

        Args:
            path: Optional terminal executable path.
            payload: Provider message payload.

        Returns:
            Result value (Any).
        """
        if self._closed:
            raise BrokerError("Tradovate connection is closed")
        settings = dict(self._profile.provider_settings)
        try:
            return await self._transport.request(
                "POST",
                settings["rest_url"].rstrip("/") + "/" + path,
                json=dict(payload),
                headers={
                    "Authorization": "Bearer " + self._token,
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
            )
        except Exception as exc:
            raise BrokerError(f"Tradovate {path} failed or is ambiguous") from exc

    async def place_order(self, payload: dict[str, object]) -> Mapping[str, object]:
        """Submit an automated order within the configured account and retain its client ID.

        Args:
            payload: Provider message payload.

        Returns:
            Result value (Mapping[str, object]).
        """
        if (
            payload.get("accountId") != int(self._scope.account_id)
            or payload.get("accountSpec") != self._profile.provider_setting("account_spec")
            or payload.get("isAutomated") is not True
        ):
            raise BrokerError("Tradovate order payload differs from exact automated profile scope")
        result = await self._post("order/placeorder", payload)
        order_id = result.get("orderId") if isinstance(result, Mapping) else None
        if type(order_id) is not int or order_id <= 0:
            raise BrokerError("Tradovate order response is malformed")
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise BrokerError("Tradovate order requires a local client identity in text")
        self._order_clients[order_id] = text
        return cast(Mapping[str, object], result)

    async def cancel_order(self, account_id: int, order_id: int) -> None:
        """Cancel one positive order ID scoped to the configured Tradovate account.

        Args:
            account_id: Configured broker account identifier.
            order_id: Provider order identifier.
        """
        if account_id != int(self._scope.account_id) or type(order_id) is not int or order_id <= 0:
            raise BrokerError("Tradovate cancel identity differs from exact account")
        await self._post("order/cancelorder", {"accountId": account_id, "orderId": order_id})

    def _start_reader(self) -> None:
        """Start the single bounded WebSocket reader after validating its receive interface."""
        if self._reader_task is not None:
            return
        if self._ws is None or not callable(getattr(self._ws, "recv", None)):
            raise BrokerError("Tradovate WebSocket must provide async recv()")
        self._reader_task = asyncio.create_task(self._reader(), name="tradovate-ws-reader")

    async def _ws_request(self, endpoint: str, body: str = "", query: str = "") -> Any:
        """Send one Tradovate sync-protocol request and await its matching response.

        Args:
            endpoint: Value for ``endpoint`` (str).
            body: Value for ``body`` (str).
            query: Value for ``query`` (str).

        Returns:
            Result value (Any).
        """
        self._start_reader()
        self._request_id += 1
        request_id = self._request_id
        future = asyncio.get_running_loop().create_future()
        self._pending_requests[request_id] = future
        try:
            await self._ws.send(f"{endpoint}\n{request_id}\n{query}\n{body}")
            return await asyncio.wait_for(future, timeout=10.0)
        except Exception as exc:
            self._pending_requests.pop(request_id, None)
            if isinstance(exc, BrokerError):
                raise
            raise BrokerError(f"Tradovate WebSocket request {endpoint} failed") from exc

    async def _reader(self) -> None:
        """Read and route WebSocket frames, failing pending requests on stream loss."""
        try:
            while not self._closed:
                raw = await self._ws.recv()
                if not isinstance(raw, str) or not raw:
                    raise BrokerError("Tradovate WebSocket frame is malformed")
                prefix = raw[0]
                if prefix == "o":
                    continue
                if prefix == "h":
                    await self._ws.send("[]")
                    continue
                if prefix == "c":
                    raise BrokerError("Tradovate WebSocket closed by server")
                if prefix != "a":
                    raise BrokerError("Tradovate WebSocket frame prefix is unknown")
                try:
                    items = json.loads(raw[1:])
                except (TypeError, ValueError) as exc:
                    raise BrokerError("Tradovate WebSocket array is malformed") from exc
                if not isinstance(items, list):
                    raise BrokerError("Tradovate WebSocket array is malformed")
                for item in items:
                    if not isinstance(item, Mapping):
                        raise BrokerError("Tradovate WebSocket event is malformed")
                    if item.get("e") == "props":
                        self._normalize_props(item)
                        continue
                    request_id, status = item.get("i"), item.get("s")
                    if type(request_id) is int and request_id in self._pending_requests:
                        future = self._pending_requests.pop(request_id)
                        if status != 200:
                            future.set_exception(
                                BrokerError("Tradovate WebSocket request returned an error")
                            )
                        else:
                            future.set_result(item.get("d"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._stream_error = (
                exc
                if isinstance(exc, BrokerError)
                else BrokerError("Tradovate WebSocket disconnected")
            )
            self._closed = True
            for future in self._pending_requests.values():
                if not future.done():
                    future.set_exception(self._stream_error)
            self._pending_requests.clear()

    async def _drain(self) -> None:
        """Check stream health and allow queued reader events to become visible."""
        if self._closed:
            raise self._stream_error or BrokerError("Tradovate connection is closed")
        self._start_reader()
        await asyncio.sleep(0)
        if self._stream_error is not None:
            raise self._stream_error

    def _enqueue(self, kind: str, value: Any) -> None:
        """Append a normalized event unless the bounded event queue is full.

        Args:
            kind: Value for ``kind`` (str).
            value: Raw input value to validate or normalize.
        """
        if sum(map(len, self._events.values())) >= self._max_pending:
            self._closed = True
            raise BrokerError("Tradovate event queue overflow")
        self._events[kind].append(value)

    def _normalize_props(self, event: Mapping[str, Any]) -> None:
        """Validate supported order props against configured account and routes.

        Args:
            event: Provider callback event payload.
        """
        entity = event.get("d")
        if not isinstance(entity, Mapping):
            raise BrokerError("Tradovate props event lacks entity data")
        name, props = entity.get("entityType"), entity.get("entity")
        if not isinstance(props, Mapping):
            raise BrokerError("Tradovate props event lacks entity data")
        self._seq += 1
        now = self._clock_ns()
        if name == "order":
            if props.get("accountId") != int(self._scope.account_id):
                raise BrokerError("Tradovate order event account differs from configured account")
            oid, contract_id = props.get("id"), props.get("contractId")
            symbol = props.get("symbol")
            mapped_symbol = self._contracts.get(contract_id) if type(contract_id) is int else None
            if symbol is None:
                symbol = mapped_symbol
            elif mapped_symbol is not None and mapped_symbol != symbol:
                raise BrokerError("Tradovate order contract ID and symbol disagree")
            status = props.get("ordStatus")
            client_id = props.get("text")
            if not client_id and type(oid) is int:
                client_id = self._order_clients.get(oid)
            if (
                symbol not in self._symbols
                or type(oid) is not int
                or oid <= 0
                or not isinstance(status, str)
                or not status.strip()
                or not isinstance(client_id, str)
                or not client_id.strip()
            ):
                raise BrokerError(
                    "Tradovate order props are malformed or outside configured routes"
                )
            self._enqueue(
                "report",
                BrokerOrderReport(
                    str(oid),
                    client_id,
                    status.lower(),
                    str(props.get("rejectReason", "")),
                    now,
                    now,
                    self._seq,
                    self._scope,
                ),
            )
        elif name == "fill":
            self._normalize_fill(props, entity.get("eventType"), now)

    def _normalize_fill(
        self, props: Mapping[str, Any], event_type: object, receive_ns: int
    ) -> None:
        """Normalize one exact-route fill from the account-scoped user stream.

        Args:
            props: Provider entity properties mapping.
            event_type: Value for ``event_type`` (object).
            receive_ns: Local receive timestamp in UTC nanoseconds.
        """
        if event_type not in {"Created", "Updated"}:
            raise BrokerError("Tradovate fill changes require reconciliation before resume")
        execution_id, order_id, contract_id = (
            props.get("id"),
            props.get("orderId"),
            props.get("contractId"),
        )
        provider_symbol = self._contracts.get(contract_id) if type(contract_id) is int else None
        route = self._symbols.get(provider_symbol) if provider_symbol is not None else None
        if (
            type(execution_id) is not int
            or execution_id <= 0
            or type(order_id) is not int
            or order_id <= 0
            or route is None
        ):
            raise BrokerError("Tradovate fill identity or contract route is malformed")
        execution = self._execution_from_fill(props, execution_id, order_id, route, receive_ns)
        identifier = str(execution_id)
        prior = self._executions_by_id.get(identifier)
        if prior is not None:
            if prior.economic_identity != execution.economic_identity:
                raise BrokerError("Tradovate sent conflicting economics for one fill ID")
            return
        if len(self._executions_by_id) >= self._max_pending:
            raise BrokerError("Tradovate fill correlation capacity is exhausted")
        self._executions_by_id[identifier] = execution
        self._enqueue("execution", execution)

    def _execution_from_fill(
        self,
        props: Mapping[str, Any],
        execution_id: int,
        order_id: int,
        route: InstrumentRoute,
        receive_ns: int,
    ) -> Execution:
        """Convert one validated fill identity and route to integer runtime units.

        Args:
            props: Provider entity properties mapping.
            execution_id: Unique provider execution identifier.
            order_id: Provider order identifier.
            route: Configured provider instrument route.
            receive_ns: Local receive timestamp in UTC nanoseconds.

        Returns:
            Result value (Execution).
        """
        raw_action = props.get("action")
        side = (
            {"Buy": Side.BUY, "Sell": Side.SELL}.get(raw_action)
            if isinstance(raw_action, str)
            else None
        )
        try:
            quantity = Decimal(str(props.get("qty")))
            price = Decimal(str(props.get("price")))
            lots = quantity / route.provider_quantity_per_lot
            ticks = price / route.price_tick
            source_ns = self._timestamp_ns(props.get("timestamp"))
        except (AttributeError, DecimalException, TypeError, ValueError) as exc:
            raise BrokerError("Tradovate fill units or timestamp are malformed") from exc
        if (
            side is None
            or not quantity.is_finite()
            or quantity <= 0
            or not lots.is_finite()
            or lots != lots.to_integral_value()
            or not price.is_finite()
            or not ticks.is_finite()
            or ticks != ticks.to_integral_value()
        ):
            raise BrokerError("Tradovate fill is not an exact configured lot and tick")
        return Execution(
            str(execution_id),
            str(order_id),
            self._order_clients.get(order_id),
            side,
            int(lots),
            int(ticks),
            source_ns,
            receive_ns,
            self._seq,
            self._scope,
            route.symbol,
        )

    @staticmethod
    def _timestamp_ns(value: object) -> int:
        """Convert one offset-aware Tradovate ISO timestamp to UTC nanoseconds.

        Args:
            value: Raw input value to validate or normalize.

        Returns:
            Result value (int).
        """
        if not isinstance(value, str):
            raise BrokerError("Tradovate fill lacks a source timestamp")
        try:
            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise BrokerError("Tradovate fill timestamp is malformed") from exc
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise BrokerError("Tradovate fill timestamp lacks an explicit UTC offset")
        delta = timestamp.astimezone(UTC) - _EPOCH
        return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000

    async def poll_quotes(self) -> list[MarketQuote]:
        """Drain currently queued quote events; this client does not currently produce quotes.

        Returns:
            Result value (list[MarketQuote]).
        """
        await self._drain()
        rows = list(self._events["quote"])
        self._events["quote"].clear()
        return rows

    async def poll_reports(self) -> list[BrokerOrderReport]:
        """Return and clear normalized order reports received from the sync stream.

        Returns:
            Result value (list[BrokerOrderReport]).
        """
        await self._drain()
        rows = list(self._events["report"])
        self._events["report"].clear()
        return rows

    async def poll_executions(self) -> list[Execution]:
        """Return and clear normalized fill events from the exact-account sync stream.

        Returns:
            Result value (list[Execution]).
        """
        await self._drain()
        rows = list(self._events["execution"])
        self._events["execution"].clear()
        return rows

    async def positions_snapshot(self, account_id: int) -> list[PositionSnapshot]:
        """Reject position snapshots because sync responses do not prove completeness.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        if account_id != int(self._scope.account_id):
            raise BrokerError("Tradovate position account mismatch")
        raise BrokerError("Tradovate sync response does not attest a complete positions snapshot")

    async def account_snapshot(self, account_id: int) -> AccountSnapshot:
        """Reject account snapshots because sync responses do not prove completeness.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (AccountSnapshot).
        """
        if account_id != int(self._scope.account_id):
            raise BrokerError("Tradovate account mismatch")
        raise BrokerError("Tradovate sync response does not attest a complete account snapshot")

    async def reconciliation_snapshot(
        self, account_id: int, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Reject reconciliation because Tradovate does not attest execution finality.

        Args:
            account_id: Configured broker account identifier.
            history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
            as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.

        Returns:
            Result value (BrokerSnapshot).
        """
        del account_id, history_from_ns, as_of_ns
        raise BrokerError("Tradovate API does not attest execution finality for reconciliation")

    async def close(self) -> None:
        """Stop the reader and close the WebSocket and underlying transport once."""
        if self._close_called:
            return
        self._close_called = True
        self._closed = True
        if self._reader_task is not None:
            self._reader_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._reader_task
        if self._ws is not None:
            result = self._ws.close()
            if hasattr(result, "__await__"):
                await result
        result = self._transport.close()
        if hasattr(result, "__await__"):
            await result
