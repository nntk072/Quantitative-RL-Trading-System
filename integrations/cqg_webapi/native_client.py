"""CQG WebAPI request binding over generated protobufs and an injected WSS socket.

CQG publishes generated-code inputs separately from this project. The boundary
keeps those optional dependencies lazy and requires a provider-specific codec
instead of guessing protobuf field names or snapshot-finality semantics.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextlib import suppress
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol, cast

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

_CQG_REPORT_STATUSES = {
    2: "rejected",
    3: "accepted",
    4: "expired",
    6: "canceled",
}
_CQG_FILL_STATUS = 11
_CQG_UNSUPPORTED_FILL_STATUSES = frozenset({13, 14, 15})
_CQG_TRANSIENT_STATUSES = frozenset({1, 5, 8})
_MAX_QUEUED_EVENTS = 8192


class CQGTransport(Protocol):
    """Generated-protobuf-aware transport supplied by deployment integration."""

    async def invoke(self, operation: str, **fields: object) -> object:
        """Run one normalized operation or fail closed when unsupported.

        Args:
            operation: Transport operation name.
            **fields: Keyword fields forwarded to the provider operation.

        Returns:
            Result value (object).
        """
        ...

    async def send_client_message(self, message: Any) -> None:
        """Serialize and send one generated CQG ClientMsg.

        Args:
            message: Protocol message payload.
        """
        ...

    async def receive_server_message(self) -> Any:
        """Return the next decoded ServerMsg or raise on timeout/disconnect.

        Returns:
            Result value (Any).
        """
        ...

    async def close(self) -> None:
        """Close the provider socket and stop message delivery."""
        ...


class CQGWebSocketTransport:
    """Concrete protobuf/WSS session with an exact account order subscription.

    The socket is injectable. Generated CQG modules are loaded by the caller
    through ``CQGNativeClient.from_sdk``; this class only uses their documented
    ClientMsg/ServerMsg protobuf interface.
    """

    def __init__(
        self,
        generated_module: Any,
        socket: Any,
        account_id: int,
        contract_ids: tuple[int, ...],
        *,
        timeout: float = 15.0,
    ) -> None:
        """Bind generated protobuf types, socket, account, and exact contracts.

        Args:
            generated_module: Deployment-provided generated protobuf module.
            socket: Value for ``socket`` (Any).
            account_id: Configured broker account identifier.
            contract_ids: Value for ``contract_ids`` (tuple[int, ...]).
            timeout: Operation timeout in seconds.
        """
        if type(account_id) is not int or account_id <= 0:
            raise ValueError("CQG account ID must be positive")
        if not contract_ids or any(type(value) is not int or value <= 0 for value in contract_ids):
            raise ValueError("CQG requires positive configured contract IDs")
        self._pb = generated_module
        self._socket = socket
        self._account_id = account_id
        self._contract_ids = tuple(dict.fromkeys(contract_ids))
        self.contract_ids = self._contract_ids
        self._timeout = timeout
        self._inbox: asyncio.Queue[Any] = asyncio.Queue(maxsize=4096)
        self._reader: asyncio.Task[None] | None = None
        self._reader_done = asyncio.Event()
        self._closed = False
        self._failure: BaseException | None = None
        self._counter = 0
        self._order_subscription_id: int | None = None
        self._order_subscription_ready = False
        self._order_subscription_interrupted = False

    @classmethod
    async def open(
        cls,
        generated_module: Any,
        account_id: int,
        contract_ids: tuple[int, ...],
        username: str,
        password: str,
        *,
        url: str,
        socket: Any = None,
        client_app_id: str,
        client_version: str,
        protocol_version_major: int = 2,
        protocol_version_minor: int = 255,
        timeout: float = 15.0,
    ) -> CQGWebSocketTransport:
        """Connect WSS, authenticate, and subscribe to the configured scope.

        Args:
            generated_module: CQG generated module exposing ClientMsg and ServerMsg.
            account_id: Exact positive CQG trading account ID.
            contract_ids: Exact positive server contract IDs to subscribe.
            username: CQG login name.
            password: CQG login secret.
            url: Secure CQG WebAPI endpoint.
            socket: Optional injected async WebSocket-compatible object.
            client_app_id: CQG registered client application ID.
            client_version: Client version string sent in Logon.
            protocol_version_major: CQG protocol major version.
            protocol_version_minor: CQG protocol minor version.
            timeout: Socket receive timeout in seconds.

        Returns:
            An authenticated session with the configured account's order subscription.
        """
        if not url.startswith("wss://"):
            raise ValueError("CQG WebAPI requires secure WSS")
        if socket is None:
            try:
                import websockets
            except ImportError as exc:
                raise RuntimeError("install optional websockets dependency for CQG WSS") from exc
            socket = await websockets.connect(url)
        try:
            self = cls(generated_module, socket, account_id, contract_ids, timeout=timeout)
        except BaseException:
            with suppress(Exception):
                await socket.close()
            raise
        try:
            msg = generated_module.ClientMsg()
            msg.logon.user_name = username
            msg.logon.password = password
            msg.logon.client_app_id = client_app_id
            msg.logon.client_version = client_version
            msg.logon.protocol_version_major = protocol_version_major
            msg.logon.protocol_version_minor = protocol_version_minor
            await self._send(msg)
            response = await self._receive()
            result = getattr(response, "logon_result", None)
            if result is None or getattr(result, "result_code", None) != 0:
                raise RuntimeError("CQG WebAPI logon failed")
            trade = generated_module.ClientMsg()
            subscription = trade.trade_subscriptions.add()
            subscription_id = self._next_id()
            subscription.id = subscription_id
            subscription.subscribe = True
            subscription.publication_type = 1  # PUBLICATION_TYPE_ACCOUNTS
            subscription.account_ids.append(account_id)
            subscription.subscription_scopes.append(1)
            await self._send(trade)
            await self._wait_for_order_subscription(subscription_id)
            self._reader = asyncio.create_task(self._read_loop())
            return self
        except BaseException:
            with suppress(Exception):
                await self.close()
            raise

    async def _send(self, message: Any) -> None:
        """Serialize and send one generated client message.

        Args:
            message: Protocol message payload.
        """
        await self._socket.send(message.SerializeToString())

    async def _receive(self) -> Any:
        """Read and parse one CQG ServerMsg from the socket.

        Returns:
            Result value (Any).
        """
        raw = await asyncio.wait_for(self._socket.recv(), self._timeout)
        message = self._pb.ServerMsg()
        message.ParseFromString(raw)
        return message

    async def _wait_for_order_subscription(self, subscription_id: int) -> None:
        """Require CQG to confirm the exact order subscription before returning.

        Args:
            subscription_id: Value for ``subscription_id`` (int).
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout
        pending_messages: list[Any] = []
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError("CQG order subscription confirmation timed out")
            try:
                raw = await asyncio.wait_for(self._socket.recv(), remaining)
            except TimeoutError as exc:
                raise TimeoutError("CQG order subscription confirmation timed out") from exc
            message = self._pb.ServerMsg()
            message.ParseFromString(raw)
            ping = cast(Any, getattr(message, "ping", None))
            if ping is not None and (ping.token or ping.ping_utc_time):
                pong_msg = self._pb.ClientMsg()
                pong = pong_msg.pong
                pong.token = ping.token
                pong.ping_utc_time = ping.ping_utc_time
                pong.pong_utc_time = time.time_ns() // 1000
                await self._send(pong_msg)
                continue
            statuses = getattr(message, "trade_subscription_statuses", ())
            matching = tuple(
                status for status in statuses if getattr(status, "id", None) == subscription_id
            )
            if not matching:
                if len(pending_messages) >= self._inbox.maxsize:
                    raise RuntimeError("CQG bounded event inbox overflow during subscription")
                pending_messages.append(message)
                continue
            status_codes = tuple(getattr(status, "status_code", None) for status in matching)
            if any(type(code) is not int for code in status_codes):
                raise RuntimeError("CQG order subscription status is malformed")
            if all(code == 1 for code in status_codes):
                if len(pending_messages) >= self._inbox.maxsize:
                    raise RuntimeError("CQG bounded event inbox overflow during subscription")
                clear_field = getattr(message, "ClearField", None)
                if callable(clear_field):
                    clear_field("trade_subscription_statuses")
                else:
                    message.trade_subscription_statuses = []
                pending_messages.append(message)
                continue
            if any(code != 0 for code in status_codes):
                raise RuntimeError("CQG order subscription failed")
            if len(pending_messages) >= self._inbox.maxsize:
                raise RuntimeError("CQG bounded event inbox overflow during subscription")
            pending_messages.append(message)
            for pending_message in pending_messages:
                self._inbox.put_nowait(pending_message)
            self._order_subscription_id = subscription_id
            self._order_subscription_ready = True
            return

    @property
    def order_subscription_ready(self) -> bool:
        """Return whether the order subscription remains safe for requests.

        Returns:
            Result value (bool).
        """
        return self._order_subscription_ready

    def _observe_order_subscription_status(self, message: Any) -> None:
        """Latch a lost order subscription until the client reconnects.

        Args:
            message: Protocol message payload.
        """
        if self._order_subscription_id is None:
            return
        statuses = getattr(message, "trade_subscription_statuses", ())
        matching = tuple(
            status
            for status in statuses
            if getattr(status, "id", None) == self._order_subscription_id
        )
        codes = tuple(getattr(status, "status_code", None) for status in matching)
        if not codes:
            return
        if any(type(code) is not int for code in codes):
            raise RuntimeError("CQG order subscription status is malformed")
        if all(code == 1 for code in codes):
            self._order_subscription_ready = False
            self._order_subscription_interrupted = True
            return
        if all(code == 0 for code in codes) and not self._order_subscription_interrupted:
            self._order_subscription_ready = True
            return
        if all(code == 0 for code in codes):
            return
        raise RuntimeError("CQG order subscription failed")

    async def _read_loop(self) -> None:
        """Handle server pings and buffer bounded CQG server messages."""
        try:
            while not self._closed:
                message = await self._receive()
                self._observe_order_subscription_status(message)
                ping = cast(Any, getattr(message, "ping", None))
                if ping is not None and (ping.token or ping.ping_utc_time):
                    pong_msg = self._pb.ClientMsg()
                    pong = pong_msg.pong
                    pong.token = ping.token
                    pong.ping_utc_time = ping.ping_utc_time
                    pong.pong_utc_time = time.time_ns() // 1000
                    await self._send(pong_msg)
                    continue
                if self._inbox.full():
                    raise RuntimeError("CQG bounded event inbox overflow; disconnect and reconcile")
                self._inbox.put_nowait(message)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self._failure = exc
            self._closed = True
            with suppress(Exception):
                await self._socket.close()
        finally:
            self._reader_done.set()

    def _next_id(self) -> int:
        """Return the next session-local request or subscription identifier.

        Returns:
            Result value (int).
        """
        self._counter += 1
        return self._counter

    async def send_client_message(self, message: Any) -> None:
        """Send a generated ClientMsg over the active WebSocket.

        Args:
            message: Protocol message payload.
        """
        await self._send(message)

    async def receive_server_message(self) -> Any:
        """Await the next buffered ServerMsg or report session failure.

        Returns:
            Result value (Any).
        """
        self._raise_reader_failure()
        get_task = asyncio.create_task(self._inbox.get())
        done_task = asyncio.create_task(self._reader_done.wait())
        try:
            done, _ = await asyncio.wait({get_task, done_task}, return_when=asyncio.FIRST_COMPLETED)
            if get_task in done:
                return get_task.result()
            self._raise_reader_failure()
            raise RuntimeError("CQG WebSocket transport is closed")
        finally:
            for task in (get_task, done_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(get_task, done_task, return_exceptions=True)

    def _raise_reader_failure(self) -> None:
        """Raise the terminal reader state before waiting for another message."""
        if self._failure is not None:
            raise RuntimeError(
                "CQG WebSocket reader failed; reconnect and reconcile"
            ) from self._failure
        if self._closed:
            raise RuntimeError("CQG WebSocket transport is closed")

    async def invoke(self, operation: str, **fields: object) -> object:
        """Reject normalized operations absent an explicit CQG provider codec.

        Args:
            operation: Transport operation name.
            **fields: Keyword fields forwarded to the provider operation.

        Returns:
            Result value (object).
        """
        if self._failure is not None:
            raise RuntimeError(
                "CQG WebSocket reader failed; reconnect and reconcile"
            ) from self._failure
        if self._closed:
            raise RuntimeError("CQG WebSocket transport is closed")
        raise RuntimeError(
            f"CQG {operation} normalization is unavailable without an explicit provider codec"
        )

    async def close(self) -> None:
        """Stop the reader and close the WebSocket once."""
        if not self._closed:
            self._closed = True
            if self._reader is not None:
                self._reader.cancel()
                await asyncio.gather(self._reader, return_exceptions=True)
            await self._socket.close()


class CQGNativeClient:
    """Normalize adapter operations over a CQG protobuf/WSS transport.

    ``transport_factory`` must provide WSS logon, generated message encoding,
    decoded server messages, and an account-scoped order subscription. This
    class never imports optional SDK modules until ``from_sdk`` is called.
    """

    supports_quotes = False
    supports_reconciliation = False
    supports_execution_finality = False
    supported_order_kinds = frozenset({OrderKind.MARKET})

    def __init__(
        self,
        transport: CQGTransport,
        account_id: int,
        generated_module: Any = None,
        *,
        instrument_routes: tuple[Any, ...] = (),
    ) -> None:
        """Bind one transport to its canonical numeric CQG account.

        Args:
            transport: Injected network or protocol transport.
            account_id: Configured broker account identifier.
            generated_module: Deployment-provided generated protobuf module.
            instrument_routes: Value for ``instrument_routes`` (tuple[Any, ...]).
        """
        if type(account_id) is not int or account_id <= 0:
            raise ValueError("CQG native client requires a canonical positive account ID")
        if not callable(getattr(transport, "invoke", None)) or not callable(
            getattr(transport, "close", None)
        ):
            raise TypeError("CQG transport must implement async invoke and close")
        self._transport = transport
        self._account_id = account_id
        self._generated = generated_module
        self._contract_ids = frozenset(getattr(transport, "contract_ids", ()))
        self._closed = False
        self._pending_orders: dict[str, tuple[int, asyncio.Future[str]]] = {}
        self._request_orders: dict[int, str] = {}
        self._routes: dict[int, tuple[str, Decimal, Decimal]] = {}
        for route in instrument_routes:
            contract_id = getattr(route, "provider_contract_id", None)
            try:
                price_tick = Decimal(str(route.price_tick))
                quantity_per_lot = Decimal(str(route.provider_quantity_per_lot))
            except (AttributeError, InvalidOperation, ValueError) as exc:
                raise ValueError(
                    "CQG route price and quantity units must be positive decimals"
                ) from exc
            if (
                type(contract_id) is not int
                or contract_id <= 0
                or not isinstance(route.symbol, str)
                or not route.symbol.strip()
                or not price_tick.is_finite()
                or price_tick <= 0
                or not quantity_per_lot.is_finite()
                or quantity_per_lot <= 0
                or contract_id in self._routes
            ):
                raise ValueError("CQG instrument routes must have unique contracts and exact units")
            self._routes[contract_id] = (route.symbol, price_tick, quantity_per_lot)
        self._orders_by_chain: dict[str, tuple[str, int]] = {}
        self._reports: list[BrokerOrderReport] = []
        self._executions: list[Execution] = []
        self._message_reader: asyncio.Task[None] | None = None
        self._message_reader_error: Exception | None = None

    @classmethod
    def from_sdk(
        cls,
        account_id: int,
        *,
        transport_factory: Callable[..., CQGTransport],
        sdk_module: str,
        **transport_options: Any,
    ) -> CQGNativeClient:
        """Load a deployment's generated CQG module lazily and build transport.

        The factory receives the generated module as ``generated_module``.
        No connection is opened here unless the factory chooses to open one.

        Args:
            account_id: Configured broker account identifier.
            transport_factory: Value for ``transport_factory`` (Callable[..., CQGTransport]).
            sdk_module: Value for ``sdk_module`` (str).
            **transport_options: Additional keyword arguments for transport options.

        Returns:
            Result value (CQGNativeClient).
        """
        if not isinstance(sdk_module, str) or not sdk_module.strip():
            raise ValueError("sdk_module must name the installed generated CQG module")
        from importlib import import_module

        try:
            generated_module = import_module(sdk_module)
        except ImportError as exc:
            raise RuntimeError(
                f"CQG generated protobuf module {sdk_module!r} is unavailable; "
                "install/generate CQG WebAPI protobufs before creating the transport"
            ) from exc
        transport = transport_factory(generated_module=generated_module, **transport_options)
        return cls(transport, account_id, generated_module)

    @classmethod
    async def connect_profile(
        cls,
        profile: Any,
        credentials: dict[str, str],
        *,
        sdk_module: str,
        socket: Any = None,
        timeout: float = 15.0,
    ) -> CQGNativeClient:
        """Open a CQG session for one enabled, entitled, exactly mapped profile.

        ``credentials`` must contain exactly the fields named by profile refs;
        nonsecret endpoint/version settings are read from ``provider_settings``.
        A socket may be injected for offline tests.

        Args:
            profile: Validated account and provider profile.
            credentials: Value for ``credentials`` (dict[str, str]).
            sdk_module: Value for ``sdk_module`` (str).
            socket: Value for ``socket`` (Any).
            timeout: Operation timeout in seconds.

        Returns:
            Result value (CQGNativeClient).
        """
        from live.contract.provider import ProviderKind

        if profile.provider_id != ProviderKind.CQG_WEBAPI or not profile.enabled:
            raise ValueError("CQG profile must be enabled and use the CQG WebAPI provider")
        if (
            not profile.market_data_entitlement_verified
            or not profile.order_api_entitlement_verified
        ):
            raise ValueError("CQG profile requires verified market-data and order entitlements")
        account_text = profile.scope.account_id
        try:
            account_id = int(account_text)
        except (TypeError, ValueError) as exc:
            raise ValueError("CQG profile account ID must be numeric") from exc
        if account_id <= 0 or str(account_id) != account_text:
            raise ValueError("CQG profile account ID must be canonical positive integer text")
        refs = {item.field for item in profile.credential_refs}
        if (
            not refs
            or set(credentials) != refs
            or any(not isinstance(value, str) or not value for value in credentials.values())
        ):
            raise ValueError("CQG credentials must exactly satisfy the profile credential refs")
        if not {"username", "password"}.issubset(refs):
            raise ValueError("CQG profile must reference username and password credentials")
        settings = dict(profile.provider_settings)
        if not {"url", "client_app_id", "client_version"}.issubset(settings):
            raise ValueError("CQG profile settings require url, client_app_id, client_version")
        contract_ids = tuple(route.provider_contract_id for route in profile.instruments)
        if not contract_ids or any(type(value) is not int or value <= 0 for value in contract_ids):
            raise ValueError("CQG profile requires exact positive contract IDs")
        from integrations.cqg_webapi.transport import (
            load_generated_module,
            open_websocket_transport,
        )

        generated_module = load_generated_module(sdk_module)
        transport = await open_websocket_transport(
            generated_module=generated_module,
            account_id=account_id,
            contract_ids=contract_ids,
            username=credentials["username"],
            password=credentials["password"],
            url=settings["url"],
            socket=socket,
            client_app_id=settings["client_app_id"],
            client_version=settings["client_version"],
            timeout=timeout,
        )
        client = cls(
            transport,
            account_id,
            generated_module,
            instrument_routes=tuple(profile.instruments),
        )
        client._ensure_message_reader()
        return client

    async def _invoke(self, operation: str, **fields: object) -> object:
        """Validate account scope and call one normalized transport operation.

        Args:
            operation: Transport operation name.
            **fields: Keyword fields forwarded to the provider operation.

        Returns:
            Result value (object).
        """
        if self._closed:
            raise RuntimeError("CQG native client is closed")
        if "account_id" in fields and fields["account_id"] != self._account_id:
            raise ValueError("CQG operation account differs from configured account")
        return await self._transport.invoke(operation, **fields)

    async def submit_order(
        self,
        account_id: int,
        contract_id: int,
        client_order_id: str,
        side: Side,
        quantity: int,
        order_type: OrderKind,
        limit_price: Any,
    ) -> str:
        """Send one provider-coded new-order request and require its chain ID.

        Args:
            account_id: Configured broker account identifier.
            contract_id: Provider numeric contract identifier.
            client_order_id: Client-assigned idempotent order identifier.
            side: Order side.
            quantity: Order or fill quantity.
            order_type: Value for ``order_type`` (OrderKind).
            limit_price: Value for ``limit_price`` (Any).

        Returns:
            Result value (str).
        """
        result: object
        if type(account_id) is not int or account_id != self._account_id:
            raise ValueError("CQG operation account differs from configured account")
        if not isinstance(side, Side):
            raise ValueError("CQG order requires a supported side")
        if type(contract_id) is not int or contract_id <= 0:
            raise ValueError("CQG order requires a positive integer contract ID")
        if type(quantity) is not int or quantity <= 0 or quantity >= 1 << 63:
            raise ValueError("CQG order quantity is outside the positive decimal range")
        if not isinstance(order_type, OrderKind):
            raise ValueError("CQG order requires a supported order kind")
        if self._generated is not None and callable(
            getattr(self._transport, "send_client_message", None)
        ):
            configured_contract_ids = self._contract_ids.union(self._routes)
            if contract_id not in configured_contract_ids:
                raise ValueError("CQG order contract differs from configured contracts")
            if not getattr(self._transport, "order_subscription_ready", False):
                raise RuntimeError("CQG order subscription is not ready; reconnect and reconcile")
            if order_type is OrderKind.LIMIT:
                raise RuntimeError(
                    "CQG limit order requires provider scaled-price metadata; refusing guessed encoding"
                )
            if order_type is not OrderKind.MARKET or limit_price is not None:
                raise ValueError("CQG native market order cannot carry a limit price")
            if not isinstance(client_order_id, str) or not client_order_id.strip():
                raise ValueError("CQG order requires a non-empty client order ID")
            if client_order_id in self._pending_orders:
                raise ValueError("CQG client order ID is already pending")
            self._ensure_message_reader()
            message = self._generated.ClientMsg()
            request = message.order_requests.add()
            request_id = self._next_request_id()
            request.request_id = request_id
            order = request.new_order.order
            order.account_id = account_id
            order.contract_id = contract_id
            order.cl_order_id = client_order_id
            order.order_type = 1  # CQG OrderType.MKT in official Python sample.
            order.duration = 1  # CQG duration enum is required by NewOrder.
            order.side = 1 if side is Side.BUY else 2
            order.qty.significand = quantity
            order.qty.exponent = 0
            order.is_manual = False
            future = asyncio.get_running_loop().create_future()
            self._pending_orders[client_order_id] = (contract_id, future)
            future.add_done_callback(
                lambda completed: self._forget_pending_order(client_order_id, completed)
            )
            self._request_orders[request_id] = client_order_id
            try:
                await self._transport.send_client_message(message)
            except BaseException:
                self._forget_pending_order(client_order_id, future)
                if not future.done():
                    future.cancel()
                raise
            result = await asyncio.shield(future)
        else:
            result = await self._invoke(
                "submit_order",
                account_id=account_id,
                contract_id=contract_id,
                client_order_id=client_order_id,
                side=side,
                quantity=quantity,
                order_type=order_type,
                limit_price=limit_price,
            )
        if not isinstance(result, str) or not result.strip():
            raise RuntimeError("CQG transport did not correlate an OrderStatus chain ID")
        return result

    def _next_request_id(self) -> int:
        """Return a positive uint32 request ID or fail on exhaustion.

        Returns:
            Result value (int).
        """
        self._request_id = getattr(self, "_request_id", 0) + 1
        if self._request_id > 0xFFFFFFFF:
            raise RuntimeError("CQG request ID space exhausted; reconnect required")
        return self._request_id

    def _ensure_message_reader(self) -> None:
        """Start the single reader that routes CQG replies to pending orders."""
        if self._message_reader_error is not None:
            raise RuntimeError(
                "CQG message reader failed; reconnect and reconcile"
            ) from self._message_reader_error
        receiver = getattr(self._transport, "receive_server_message", None)
        if not callable(receiver):
            raise RuntimeError("CQG socket transport lacks receive_server_message")
        if self._message_reader is None:
            self._message_reader = asyncio.create_task(self._read_order_messages(receiver))

    async def _read_order_messages(self, receiver: Callable[[], Any]) -> None:
        """Route one CQG server stream to order requests without per-order readers.

        Args:
            receiver: Value for ``receiver`` (Callable[[], Any]).
        """
        while True:
            try:
                message = await receiver()
                self._dispatch_order_message(message)
                if getattr(self._transport, "order_subscription_ready", True) is False:
                    raise RuntimeError(
                        "CQG order subscription interrupted; reconnect and reconcile"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._message_reader_error = exc
                for _, future in tuple(self._pending_orders.values()):
                    if not future.done():
                        future.set_exception(
                            RuntimeError("CQG message reader failed; reconnect and reconcile")
                        )
                return

    def _dispatch_order_message(self, message: Any) -> None:
        """Resolve every pending request represented by one CQG server message.

        Args:
            message: Protocol message payload.
        """
        for reject in getattr(message, "order_request_rejects", ()):
            request_id = getattr(reject, "request_id", None)
            if type(request_id) is not int:
                continue
            client_order_id = self._request_orders.get(request_id)
            if client_order_id is None:
                continue
            pending = self._pending_orders.get(client_order_id)
            if pending is not None and not pending[1].done():
                pending[1].set_exception(RuntimeError("CQG rejected order"))
        for status in getattr(message, "order_statuses", ()):
            order = getattr(status, "order", None)
            client_order_id = getattr(order, "cl_order_id", "")
            pending = self._pending_orders.get(client_order_id)
            chain_id = getattr(status, "chain_order_id", None)
            if chain_id is None or not str(chain_id).strip():
                if pending is not None and not pending[1].done():
                    pending[1].set_exception(RuntimeError("CQG OrderStatus lacks a chain order ID"))
                continue
            chain_order_id = str(chain_id)
            known_order = self._orders_by_chain.get(chain_order_id)
            if pending is not None:
                expected_contract_id, future = pending
                if (
                    getattr(order, "account_id", None) != self._account_id
                    or getattr(order, "contract_id", None) != expected_contract_id
                ):
                    if not future.done():
                        future.set_exception(
                            RuntimeError("CQG OrderStatus scope differs from submitted order")
                        )
                    continue
                self._orders_by_chain[chain_order_id] = (client_order_id, expected_contract_id)
            elif known_order is None:
                continue
            elif order is not None and (
                getattr(order, "account_id", self._account_id) != self._account_id
                or getattr(order, "contract_id", known_order[1]) != known_order[1]
            ):
                raise RuntimeError("CQG OrderStatus scope differs from configured order")
            client_id, contract_id = self._orders_by_chain[chain_order_id]
            self._normalize_order_status(status, chain_order_id, client_id, contract_id)
            if pending is not None and not pending[1].done():
                pending[1].set_result(chain_order_id)

    def _normalize_order_status(
        self, status: Any, chain_order_id: str, client_order_id: str, contract_id: int
    ) -> None:
        """Normalize known CQG order transactions and fills without inferring gaps.

        Args:
            status: Provider status message or code.
            chain_order_id: Value for ``chain_order_id`` (str).
            client_order_id: Client-assigned idempotent order identifier.
            contract_id: Provider numeric contract identifier.
        """
        account_id = getattr(status, "account_id", self._account_id)
        if account_id != self._account_id:
            raise RuntimeError("CQG OrderStatus account differs from configured account")
        route = self._routes.get(contract_id)
        transactions = getattr(status, "transaction_statuses", ())
        if not transactions:
            return
        if route is None:
            raise RuntimeError("CQG event has no exact configured instrument route")
        symbol, price_tick, quantity_per_lot = route
        reason = getattr(status, "reject_message", "")
        if not isinstance(reason, str):
            reason = ""
        for transaction in transactions:
            transaction_status = getattr(transaction, "status", None)
            sequence = getattr(transaction, "trans_id", None)
            if type(transaction_status) is not int or type(sequence) is not int or sequence < 0:
                raise RuntimeError("CQG transaction status or sequence is malformed")
            if transaction_status in _CQG_UNSUPPORTED_FILL_STATUSES:
                raise RuntimeError(
                    "CQG fill correction, cancel, or bust requires complete reconciliation"
                )
            source_ns = self._timestamp_ns(getattr(transaction, "trans_utc_timestamp", None))
            report_status = _CQG_REPORT_STATUSES.get(transaction_status)
            if report_status is not None:
                self._append_event(
                    self._reports,
                    BrokerOrderReport(
                        broker_order_id=chain_order_id,
                        client_order_id=client_order_id,
                        status=report_status,
                        reason=reason,
                        source_ns=source_ns,
                        receive_ns=time.time_ns(),
                        sequence=sequence,
                        scope=BrokerScope("cqg_webapi", str(self._account_id)),
                    ),
                )
            elif transaction_status == _CQG_FILL_STATUS:
                self._normalize_fills(
                    transaction,
                    chain_order_id,
                    client_order_id,
                    contract_id,
                    symbol,
                    price_tick,
                    quantity_per_lot,
                    sequence,
                )
            elif transaction_status not in _CQG_TRANSIENT_STATUSES:
                raise RuntimeError(
                    f"unsupported CQG transaction status {transaction_status}; reconcile required"
                )

    def _normalize_fills(
        self,
        transaction: Any,
        chain_order_id: str,
        client_order_id: str,
        contract_id: int,
        symbol: str,
        price_tick: Decimal,
        quantity_per_lot: Decimal,
        sequence: int,
    ) -> None:
        """Convert each exact CQG Trade record to integer ticks and local lots.

        Args:
            transaction: Value for ``transaction`` (Any).
            chain_order_id: Value for ``chain_order_id`` (str).
            client_order_id: Client-assigned idempotent order identifier.
            contract_id: Provider numeric contract identifier.
            symbol: Canonical or provider instrument symbol.
            price_tick: Value for ``price_tick`` (Decimal).
            quantity_per_lot: Value for ``quantity_per_lot`` (Decimal).
            sequence: Value for ``sequence`` (int).
        """
        trades = getattr(transaction, "trades", ())
        if not trades:
            raise RuntimeError("CQG FILL transaction contains no exact trade records")
        for trade in trades:
            trade_id = getattr(trade, "trade_id", None)
            trade_contract_id = getattr(trade, "contract_id", None)
            side_value = getattr(trade, "side", None)
            if (
                not isinstance(trade_id, str)
                or not trade_id.strip()
                or trade_contract_id != contract_id
                or type(side_value) is not int
            ):
                raise RuntimeError("CQG trade identity or contract is malformed")
            if side_value not in {1, 2}:
                raise RuntimeError("CQG trade side is unsupported")
            quantity = self._decimal_value(getattr(trade, "qty", None))
            lots_decimal = quantity / quantity_per_lot
            if quantity <= 0 or lots_decimal != lots_decimal.to_integral_value():
                raise RuntimeError("CQG trade quantity is not an exact configured lot multiple")
            try:
                price = Decimal(str(getattr(trade, "price_correct", None)))
            except (InvalidOperation, ValueError) as exc:
                raise RuntimeError("CQG trade price is malformed") from exc
            if not price.is_finite():
                raise RuntimeError("CQG trade price is not finite")
            price_ticks = price / price_tick
            if price_ticks != price_ticks.to_integral_value():
                raise RuntimeError("CQG trade price is not on the configured tick grid")
            self._append_event(
                self._executions,
                Execution(
                    execution_id=trade_id,
                    broker_order_id=chain_order_id,
                    client_order_id=client_order_id,
                    side=Side.BUY if side_value == 1 else Side.SELL,
                    lots=int(lots_decimal),
                    price_ticks=int(price_ticks),
                    source_ns=self._timestamp_ns(getattr(trade, "trade_utc_timestamp", None)),
                    receive_ns=time.time_ns(),
                    sequence=sequence,
                    scope=BrokerScope("cqg_webapi", str(self._account_id)),
                    symbol=symbol,
                    epoch=0,
                ),
            )

    @staticmethod
    def _decimal_value(value: Any) -> Decimal:
        """Decode a CQG decimal after bounding its exponent and integer fields.

        Args:
            value: Raw input value to validate or normalize.

        Returns:
            Result value (Decimal).
        """
        significand = getattr(value, "significand", None)
        exponent = getattr(value, "exponent", None)
        if type(significand) is not int or type(exponent) is not int or abs(exponent) > 18:
            raise RuntimeError("CQG decimal is outside the supported exact range")
        return Decimal(significand).scaleb(exponent)

    @staticmethod
    def _timestamp_ns(value: Any) -> int:
        """Decode an exact protobuf Timestamp into UTC nanoseconds.

        Args:
            value: Raw input value to validate or normalize.

        Returns:
            Result value (int).
        """
        seconds = getattr(value, "seconds", None)
        nanos = getattr(value, "nanos", 0)
        if (
            type(seconds) is not int
            or type(nanos) is not int
            or seconds < 0
            or not 0 <= nanos < 1_000_000_000
        ):
            raise RuntimeError("CQG timestamp is malformed")
        return seconds * 1_000_000_000 + nanos

    @staticmethod
    def _append_event(queue: list[Any], event: Any) -> None:
        """Append one event and fail the stream rather than silently drop it.

        Args:
            queue: Value for ``queue`` (list[Any]).
            event: Provider callback event payload.
        """
        if len(queue) >= _MAX_QUEUED_EVENTS:
            raise RuntimeError("CQG normalized event queue overflow; disconnect and reconcile")
        queue.append(event)

    def _pop_events(self, queue: list[Any], label: str) -> list[Any]:
        """Return queued normalized events after checking for a stream failure.

        Args:
            queue: Value for ``queue`` (list[Any]).
            label: Value for ``label`` (str).

        Returns:
            Result value (list[Any]).
        """
        if getattr(self._transport, "order_subscription_ready", True) is False:
            raise RuntimeError("CQG order subscription is not ready; reconnect and reconcile")
        if self._message_reader_error is not None:
            raise RuntimeError(
                "CQG message reader failed; reconnect and reconcile"
            ) from self._message_reader_error
        if self._closed:
            raise RuntimeError("CQG native client is closed")
        result = list(queue)
        queue.clear()
        return self._rows(label, result, BrokerOrderReport if label == "reports" else Execution)

    def _forget_pending_order(self, client_order_id: str, future: asyncio.Future[str]) -> None:
        """Remove a completed request and consume errors after caller cancellation.

        Args:
            client_order_id: Client-assigned idempotent order identifier.
            future: Value for ``future`` (asyncio.Future[str]).
        """
        pending = self._pending_orders.get(client_order_id)
        if pending is not None and pending[1] is future:
            self._pending_orders.pop(client_order_id, None)
        for request_id, pending_client_id in tuple(self._request_orders.items()):
            if pending_client_id == client_order_id:
                self._request_orders.pop(request_id, None)
        if future.done() and not future.cancelled():
            future.exception()

    async def cancel_order(self, account_id: int, broker_order_id: str) -> None:
        """Send an account-scoped CQG cancel request for one broker order ID.

        Args:
            account_id: Configured broker account identifier.
            broker_order_id: Broker-assigned order identifier.
        """
        if self._closed:
            raise RuntimeError("CQG native client is closed")
        if account_id != self._account_id:
            raise ValueError("CQG operation account differs from configured account")
        if self._generated is not None and callable(
            getattr(self._transport, "send_client_message", None)
        ):
            if not getattr(self._transport, "order_subscription_ready", False):
                raise RuntimeError("CQG order subscription is not ready; reconnect and reconcile")
            message = self._generated.ClientMsg()
            request = message.order_requests.add()
            request.request_id = self._next_request_id()
            request.cancel_order.account_id = account_id
            request.cancel_order.order_id = broker_order_id
            request.cancel_order.cl_order_id = f"cancel-{request.request_id}"
            await self._transport.send_client_message(message)
            return
        await self._invoke("cancel_order", account_id=account_id, broker_order_id=broker_order_id)

    async def poll_quotes(self) -> list[MarketQuote]:
        """Return normalized quote rows when the transport supports them.

        Returns:
            Result value (list[MarketQuote]).
        """
        return self._rows("quotes", await self._invoke("poll_quotes"), MarketQuote)

    async def poll_reports(self) -> list[BrokerOrderReport]:
        """Return normalized order reports when the transport supports them.

        Returns:
            Result value (list[BrokerOrderReport]).
        """
        if self._has_server_message_stream():
            self._ensure_message_reader()
            return cast(list[BrokerOrderReport], self._pop_events(self._reports, "reports"))
        return self._rows("reports", await self._invoke("poll_reports"), BrokerOrderReport)

    async def poll_executions(self) -> list[Execution]:
        """Return normalized execution rows when the transport supports them.

        Returns:
            Result value (list[Execution]).
        """
        if self._has_server_message_stream():
            self._ensure_message_reader()
            return cast(list[Execution], self._pop_events(self._executions, "executions"))
        return self._rows("executions", await self._invoke("poll_executions"), Execution)

    def _has_server_message_stream(self) -> bool:
        """Return whether the generated provider session exposes raw server messages.

        Returns:
            Result value (bool).
        """
        return self._generated is not None and callable(
            getattr(self._transport, "receive_server_message", None)
        )

    async def positions_snapshot(self, account_id: int) -> list[PositionSnapshot]:
        """Return exact-account normalized positions when supported.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        return self._rows(
            "positions",
            await self._invoke("positions_snapshot", account_id=account_id),
            PositionSnapshot,
        )

    async def account_snapshot(self, account_id: int) -> AccountSnapshot:
        """Return a normalized account snapshot for the configured account.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (AccountSnapshot).
        """
        value = await self._invoke("account_snapshot", account_id=account_id)
        if not isinstance(value, AccountSnapshot):
            raise RuntimeError("CQG transport returned an unnormalized account snapshot")
        if value.scope.account_id != str(self._account_id) or value.scope.venue != "cqg_webapi":
            raise ValueError("CQG account snapshot is out of configured account scope")
        return value

    async def reconciliation_snapshot(
        self, account_id: int, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Request a scoped reconciliation snapshot and require finality evidence.

        Args:
            account_id: Configured broker account identifier.
            history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
            as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.

        Returns:
            Result value (BrokerSnapshot).
        """
        value = await self._invoke(
            "reconciliation_snapshot",
            account_id=account_id,
            history_from_ns=history_from_ns,
            as_of_ns=as_of_ns,
        )
        if not isinstance(value, BrokerSnapshot):
            raise RuntimeError("CQG transport returned no normalized reconciliation snapshot")
        if value.scope.venue != "cqg_webapi" or value.scope.account_id != str(self._account_id):
            raise ValueError("CQG reconciliation snapshot is out of configured account scope")
        if (
            value.history_from_ns != history_from_ns
            or value.as_of_ns != as_of_ns
            or value.execution_final_through_ns is None
            or value.execution_final_through_ns < as_of_ns
        ):
            raise RuntimeError(
                "CQG provider finality is unproven through requested as_of_ns; "
                "reconciliation is refused"
            )
        return value

    async def close(self) -> None:
        """Close the CQG client transport once and reject later operations."""
        if not self._closed:
            self._closed = True
            for _, future in tuple(self._pending_orders.values()):
                if not future.done():
                    future.set_exception(
                        RuntimeError("CQG client closed before order status arrived")
                    )
            if self._message_reader is not None:
                self._message_reader.cancel()
                await asyncio.gather(self._message_reader, return_exceptions=True)
            await self._transport.close()

    @staticmethod
    def _rows(label: str, result: object, expected_type: type) -> list[Any]:
        """Validate a normalized CQG row list against its expected value type.

        Args:
            label: Value for ``label`` (str).
            result: Provider order or cancellation response object.
            expected_type: Value for ``expected_type`` (type).

        Returns:
            Result value (list[Any]).
        """
        if not isinstance(result, list) or any(
            not isinstance(row, expected_type) for row in result
        ):
            raise RuntimeError(f"CQG transport returned malformed normalized {label}")
        return result
