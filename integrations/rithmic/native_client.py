"""Lazy binding for the pinned ``async_rithmic`` SDK.

This boundary deliberately refuses to manufacture reconciliation finality: the
SDK's snapshot and replay methods do not provide a watermark proving that all
executions through a requested cutoff have been delivered.
"""

from __future__ import annotations

import importlib
import time
from collections import deque
from collections.abc import Callable, Mapping
from decimal import Decimal, DecimalException
from typing import Any

from live.contract.provider import BrokerProfile, ProviderKind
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

RouteConfig = tuple[str, int] | tuple[str, int, Decimal]


class NativeRithmicClient:
    """Adapt one connected SDK client to the normalized Rithmic client protocol.

    Construct with a connected SDK object (or use :meth:`connect` for lazy SDK
    construction). ``account_id`` is mandatory and checked against every call.
    Instrument routes map exact contract symbols to exchange and lot size.
    """

    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    supports_reconciliation = False
    supports_execution_finality = False
    supports_quotes = False
    supports_order_callbacks = False
    supports_execution_callbacks = False
    supports_quote_callbacks = False

    def __init__(
        self,
        sdk: Any,
        account_id: str,
        routes: Mapping[str, RouteConfig],
        *,
        clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        """Bind one SDK client to an account and exact symbol routes.

        Args:
            sdk: Connected SDK object used for account, order, and notification calls.
            account_id: Explicit account identifier required on every operation.
            routes: Exact symbol mappings to exchange, provider contracts per lot,
                and optional price tick in provider price units.
            clock_ns: Local UTC nanosecond clock used for receive timestamps.

        Raises:
            ValueError: If the account or any route is missing or invalid.
        """
        if not isinstance(account_id, str) or not account_id.strip():
            raise ValueError("Rithmic account id must be explicit")
        normalized_routes: dict[str, tuple[str, int, Decimal | None]] = {}
        for symbol, route in routes.items():
            if len(route) == 2:
                exchange, lots = route
                price_tick = None
            elif len(route) == 3:
                exchange, lots, price_tick = route
            else:
                raise ValueError(
                    "Rithmic route must contain an exchange, lot size, and optional tick"
                )
            if (
                not isinstance(symbol, str)
                or not symbol
                or not isinstance(exchange, str)
                or not exchange
                or type(lots) is not int
                or lots <= 0
                or (
                    price_tick is not None
                    and (
                        not isinstance(price_tick, Decimal)
                        or not price_tick.is_finite()
                        or price_tick <= 0
                    )
                )
            ):
                raise ValueError("Rithmic routes require exact symbols and positive units")
            normalized_routes[symbol] = (exchange, lots, price_tick)
        if not normalized_routes:
            raise ValueError("Rithmic routes must bind at least one exact contract")
        self._sdk = sdk
        self._account = account_id
        self._routes = normalized_routes
        self.supported_order_kinds = (
            frozenset({OrderKind.MARKET, OrderKind.LIMIT})
            if all(route[2] is not None for route in normalized_routes.values())
            else frozenset({OrderKind.MARKET})
        )
        self._clock_ns = clock_ns
        self._closed = False
        self._submitted_order_ids: set[str] = set()
        self._order_listeners: list[Callable[[BrokerOrderReport], None]] = []
        self._execution_listeners: list[Callable[[Execution], None]] = []
        self._quote_listeners: list[Callable[[Any], None]] = []
        self._seen_order_reports: set[tuple[str, str]] = set()
        self._order_report_keys: deque[tuple[str, str]] = deque()
        self._quote_sides: dict[str, tuple[int | None, int | None]] = {}
        self._quote_sequence = 0
        self._tick_event = getattr(sdk, "on_tick", None)
        self._quote_callback = self._on_sdk_tick
        self.supports_quote_callbacks = (
            self._tick_event is not None
            and callable(getattr(sdk, "subscribe_to_market_data", None))
            and all(route[2] is not None for route in self._routes.values())
        )
        self.supports_quotes = self.supports_quote_callbacks
        tick_event = self._tick_event
        if self.supports_quote_callbacks and tick_event is not None:
            tick_event += self._quote_callback
        self._execution_callback = self._on_sdk_notification
        self._event = getattr(sdk, "on_exchange_order_notification", None)
        self._rithmic_event = getattr(sdk, "on_rithmic_order_notification", None)
        self._rithmic_callback = self._on_rithmic_notification
        self.supports_order_callbacks = self._event is not None or self._rithmic_event is not None
        self.supports_execution_callbacks = self._event is not None and all(
            route[2] is not None for route in self._routes.values()
        )
        if self._rithmic_event is not None:
            self._rithmic_event += self._rithmic_callback
        if self.supports_order_callbacks and self._event is not None:
            self._event += self._execution_callback

    @classmethod
    async def connect(
        cls,
        *,
        user: str,
        password: str,
        system_name: str,
        app_name: str,
        app_version: str,
        url: str,
        account_id: str,
        routes: Mapping[str, RouteConfig],
    ) -> NativeRithmicClient:
        """Construct and connect the pinned SDK only when explicitly invoked.

        Args:
            user: Value for ``user`` (str).
            password: Broker terminal authentication password.
            system_name: Value for ``system_name`` (str).
            app_name: Value for ``app_name`` (str).
            app_version: Value for ``app_version`` (str).
            url: Provider endpoint URL.
            account_id: Configured broker account identifier.
            routes: Value for ``routes`` (Mapping[str, RouteConfig]).

        Returns:
            Result value (NativeRithmicClient).
        """
        try:
            rithmic_mod = importlib.import_module("async_rithmic")
            enums_mod = importlib.import_module("async_rithmic.enums")
            RithmicClient = rithmic_mod.RithmicClient
            DataType = enums_mod.DataType
        except ImportError as exc:
            raise RuntimeError("async_rithmic is required to open a Rithmic connection") from exc
        sdk = RithmicClient(
            user=user,
            password=password,
            system_name=system_name,
            app_name=app_name,
            app_version=app_version,
            url=url,
        )
        await sdk.connect()
        if account_id not in {str(_get(a, "account_id")) for a in sdk.accounts}:
            await sdk.disconnect()
            raise ValueError("configured Rithmic account is not available")
        client: NativeRithmicClient | None = None
        try:
            client = cls(sdk, account_id, routes)
            if client.supports_quote_callbacks:
                for symbol, route in client._routes.items():
                    await sdk.subscribe_to_market_data(symbol, route[0], DataType.BBO)
            return client
        except BaseException:
            if client is None:
                await sdk.disconnect()
            else:
                await client.close()
            raise

    @classmethod
    async def connect_profile(
        cls, profile: BrokerProfile, credentials: dict[str, str]
    ) -> NativeRithmicClient:
        """Resolve one enabled Rithmic profile and connect using its exact bindings.

        Credentials must contain exactly the fields named by ``credential_refs``;
        nonsecret SDK settings come only from the profile's ``provider_settings``.

        Args:
            profile: Validated account and provider profile.
            credentials: Value for ``credentials`` (dict[str, str]).

        Returns:
            Result value (NativeRithmicClient).
        """
        if not isinstance(profile, BrokerProfile) or profile.provider_id != ProviderKind.RITHMIC:
            raise ValueError("native Rithmic connection requires a Rithmic broker profile")
        if (
            not profile.enabled
            or not profile.market_data_entitlement_verified
            or not profile.order_api_entitlement_verified
        ):
            raise ValueError("native Rithmic profile and both entitlements must be enabled")
        references = {ref.field for ref in profile.credential_refs}
        if not {"user", "password"}.issubset(references) or set(credentials) != references:
            raise ValueError("Rithmic credentials must exactly match profile credential references")
        if any(not isinstance(value, str) or not value for value in credentials.values()):
            raise ValueError("Rithmic credential values must be nonempty strings")
        settings = dict(profile.provider_settings)
        required = {"system_name", "app_name", "app_version", "url"}
        if not required.issubset(settings) or any(not settings[key].strip() for key in required):
            raise ValueError("Rithmic profile lacks required nonsecret SDK settings")
        routes: dict[str, tuple[str, int, Decimal]] = {}
        for route in profile.instruments:
            quantity = route.provider_quantity_per_lot
            if not route.provider_exchange or quantity != quantity.to_integral_value():
                raise ValueError(
                    "Rithmic profile route lacks an exact exchange or integer contract quantity"
                )
            if route.provider_symbol in routes:
                raise ValueError("Rithmic provider symbols must be unique")
            routes[route.provider_symbol] = (
                route.provider_exchange,
                int(quantity),
                route.price_tick,
            )
        if not routes:
            raise ValueError("Rithmic profile must bind at least one instrument")
        return await cls.connect(
            user=credentials["user"],
            password=credentials["password"],
            system_name=settings["system_name"],
            app_name=settings["app_name"],
            app_version=settings["app_version"],
            url=settings["url"],
            account_id=profile.scope.account_id,
            routes=routes,
        )

    def _account_check(self, account_id: str) -> None:
        """Reject an operation whose account differs from the bound account.

        Args:
            account_id: Account identifier supplied by the caller.

        Raises:
            ValueError: If ``account_id`` is not the configured account.
        """
        if account_id != self._account:
            raise ValueError("Rithmic request account does not match the bound account")

    def _route(self, symbol: str, exchange: str) -> tuple[str, int, Decimal | None]:
        """Return the configured route only for an exact symbol and exchange.

        Args:
            symbol: Provider contract symbol.
            exchange: Provider exchange code.

        Returns:
            The bound exchange, provider contracts per lot, and optional price tick.

        Raises:
            ValueError: If the symbol and exchange do not match a configured route.
        """
        route = self._routes.get(symbol)
        if route is None or route[0] != exchange:
            raise ValueError("Rithmic symbol and exchange do not match a bound contract")
        return route

    async def submit_order(
        self,
        account_id: str,
        client_order_id: str,
        symbol: str,
        exchange: str,
        side: Side,
        quantity: int,
        order_type: OrderKind,
        limit_price: Decimal | None,
    ) -> str:
        """Submit a market or limit order using the exact bound route.

        Args:
            account_id: Bound Rithmic account identifier.
            client_order_id: Caller-assigned order correlation identifier.
            symbol: Configured provider contract symbol.
            exchange: Configured provider exchange code.
            side: Buy or sell direction.
            quantity: Positive provider contract count.
            order_type: Supported market or limit order kind.
            limit_price: Required only for a limit order, in provider price units.

        Returns:
            The accepted Rithmic basket identifier.

        Raises:
            ValueError: If account, route, quantity, or order type is invalid.
            RuntimeError: If the SDK response does not contain a usable basket ID.
        """
        self._account_check(account_id)
        route = self._route(symbol, exchange)
        if (
            not isinstance(client_order_id, str)
            or not client_order_id.strip()
            or type(quantity) is not int
            or quantity <= 0
            or quantity > 2_147_483_647
            or quantity % route[1]
        ):
            raise ValueError("Rithmic order requires a client id and positive contract count")
        if not isinstance(side, Side):
            raise ValueError("Rithmic order side must be a supported side")
        if client_order_id in self._submitted_order_ids:
            raise ValueError("Rithmic client order id is already active")
        if len(self._submitted_order_ids) >= 4096:
            raise RuntimeError("Rithmic active order callback map is full")
        if order_type not in self.supported_order_kinds or (order_type == OrderKind.LIMIT) != (
            limit_price is not None
        ):
            raise ValueError("unsupported or malformed Rithmic order type")
        if order_type == OrderKind.LIMIT:
            if route[2] is None or limit_price is None:
                raise ValueError("Rithmic limit order requires an exact configured price tick")
            _price_ticks(limit_price, route[2])
        enums_mod = importlib.import_module("async_rithmic.enums")
        order_type_enum = enums_mod.OrderType
        tx_type_enum = enums_mod.TransactionType

        price_type = (
            order_type_enum.MARKET if order_type == OrderKind.MARKET else order_type_enum.LIMIT
        )
        tx = tx_type_enum.BUY if side == Side.BUY else tx_type_enum.SELL
        self._submitted_order_ids.add(client_order_id)
        result = await self._sdk.submit_order(
            client_order_id,
            symbol,
            exchange,
            qty=quantity,
            transaction_type=tx,
            order_type=price_type,
            account_id=account_id,
            **({"price": float(limit_price)} if limit_price is not None else {}),
        )
        basket = _get(result, "basket_id", result)
        if basket is None or not str(basket):
            raise RuntimeError("Rithmic accepted order without a usable basket id")
        return str(basket)

    async def cancel_order(self, account_id: str, broker_order_id: str) -> None:
        """Cancel one Rithmic basket in the bound account.

        Args:
            account_id: Bound Rithmic account identifier.
            broker_order_id: Rithmic basket identifier returned by submission.

        Raises:
            ValueError: If the account differs or the basket identifier is empty.
        """
        self._account_check(account_id)
        if not broker_order_id:
            raise ValueError("Rithmic basket id is required")
        await self._sdk.cancel_order(basket_id=broker_order_id, account_id=account_id)

    async def positions_snapshot(self, account_id: str) -> list[PositionSnapshot]:
        """Read account positions and convert exact provider quantities to lots.

        Args:
            account_id: Bound Rithmic account identifier.

        Returns:
            Position snapshots in configured symbol routes, with signed lot counts.

        Raises:
            ValueError: If a row is outside the account or route scope, or its
                quantity is not an exact multiple of the configured lot unit.
        """
        self._account_check(account_id)
        receive_ns = self._clock_ns()
        rows = await self._sdk.list_positions(account_id=account_id)
        output = []
        for row in rows:
            symbol = str(_get(row, "symbol", ""))
            if symbol not in self._routes or str(_get(row, "account_id", account_id)) != account_id:
                raise ValueError("Rithmic position is outside the bound account or contract set")
            quantity = int(
                _get(row, "net_quantity", _get(row, "position", _get(row, "net_position", 0)))
            )
            lots_per_contract = self._routes[symbol][1]
            if quantity % lots_per_contract:
                raise ValueError(
                    "Rithmic position is not an exact multiple of configured contract units"
                )
            output.append(
                PositionSnapshot(
                    symbol,
                    quantity // lots_per_contract,
                    _source_ns(row, receive_ns),
                    receive_ns,
                    BrokerScope("rithmic", account_id),
                )
            )
        return output

    async def account_snapshot(self, account_id: str) -> AccountSnapshot:
        """Read one account summary and convert balance and equity to cents.

        Args:
            account_id: Bound Rithmic account identifier.

        Returns:
            The scoped account balance and equity snapshot in integer cents.

        Raises:
            ValueError: If the SDK returns a missing or ambiguous account row, or
                a monetary value cannot be represented in cents.
        """
        self._account_check(account_id)
        rows = await self._sdk.list_account_summary(account_id=account_id)
        if len(rows) != 1 or str(_get(rows[0], "account_id", "")) != account_id:
            raise ValueError("Rithmic account snapshot is missing or ambiguous")
        row, receive_ns = rows[0], self._clock_ns()
        balance = _money_cents(_get(row, "balance", _get(row, "account_balance", None)))
        equity = _money_cents(
            _get(row, "equity", _get(row, "mtm_account", _get(row, "net_liquidating_value", None)))
        )
        return AccountSnapshot(
            balance,
            equity,
            _source_ns(row, receive_ns),
            receive_ns,
            BrokerScope("rithmic", account_id),
        )

    async def reconciliation_snapshot(
        self, account_id: str, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Refuse reconciliation because the SDK exposes no proven as-of watermark.

        Args:
            account_id: Bound Rithmic account identifier.
            history_from_ns: Requested inclusive execution-history start in UTC ns.
            as_of_ns: Requested reconciliation cutoff in UTC ns.

        Returns:
            Result value (BrokerSnapshot).

        Raises:
            ValueError: If ``account_id`` differs from the configured account.
            RuntimeError: Always, because complete execution history through the
                requested cutoff cannot be proven by this SDK contract.
        """
        self._account_check(account_id)
        raise RuntimeError(
            "async_rithmic does not prove complete execution history through an as-of watermark"
        )

    def add_execution_listener(self, listener: Any) -> None:
        """Register a consumer for exact, account-scoped normalized SDK fills.

        Args:
            listener: Callback invoked for normalized provider events.
        """
        if not self.supports_execution_callbacks or self._closed or not callable(listener):
            raise NotImplementedError("fill callbacks require exact profile tick mappings")
        self._execution_listeners.append(listener)

    def add_order_listener(self, listener: Any) -> None:
        """Register a consumer for exact, account-scoped Rithmic order reports.

        Args:
            listener: Callback invoked for normalized provider events.
        """
        if not self.supports_order_callbacks or self._closed or not callable(listener):
            raise NotImplementedError("order callbacks require a Rithmic order event stream")
        self._order_listeners.append(listener)

    def add_quote_listener(self, listener: Any) -> None:
        """Register a consumer for exact, account-routed Rithmic BBO updates.

        Args:
            listener: Callback invoked for normalized provider events.
        """
        if not self.supports_quote_callbacks or self._closed or not callable(listener):
            raise NotImplementedError(
                "quote callbacks require BBO subscription and exact tick mappings"
            )
        self._quote_listeners.append(listener)

    async def _on_sdk_tick(self, row: Any) -> None:
        """Normalize one exact Rithmic BBO update and retain partial side state.

        Args:
            row: Pinned SDK callback mapping with provider symbol, exchange,
                BBO presence flags, price fields, and source timestamp.
        """
        if self._closed or getattr(_get(row, "data_type"), "name", None) != "BBO":
            return
        symbol = str(_get(row, "symbol", ""))
        exchange = str(_get(row, "exchange", ""))
        route = self._routes.get(symbol)
        if route is None or exchange != route[0] or route[2] is None:
            raise ValueError("Rithmic BBO update is outside the configured contract map")
        presence = _get(row, "presence_bits", 0)
        clear = _get(row, "clear_bits", 0)
        if type(presence) is not int or presence < 0 or type(clear) is not int or clear < 0:
            raise ValueError("Rithmic BBO presence flags are malformed")
        bid, ask = self._quote_sides.get(symbol, (None, None))
        if bool(_get(row, "is_snapshot", False)):
            bid, ask = None, None
        if clear & 1:
            bid = None
        if clear & 2:
            ask = None
        raw_bid, raw_ask = _get(row, "bid_price"), _get(row, "ask_price")
        if presence & 1:
            bid = _price_ticks(_get(row, "bid_price", 0), route[2])
        if presence & 2:
            ask = _price_ticks(_get(row, "ask_price", 0), route[2])
        if presence == 0 and raw_bid is not None and raw_ask is not None:
            bid = _price_ticks(raw_bid, route[2])
            ask = _price_ticks(raw_ask, route[2])
        self._quote_sides[symbol] = (bid, ask)
        if bid is None or ask is None:
            return
        if bid > ask:
            raise ValueError("Rithmic BBO bid exceeds its ask")
        receive_ns = self._clock_ns()
        self._quote_sequence += 1
        quote = MarketQuote(
            symbol,
            bid,
            ask,
            _source_ns(row, receive_ns),
            receive_ns,
            self._quote_sequence,
        )
        for listener in tuple(self._quote_listeners):
            listener(quote)

    async def _on_sdk_notification(self, row: Any) -> None:
        """Normalize exact exchange fills and explicit exchange rejections.

        Args:
            row: Value for ``row`` (Any).
        """
        if self._closed:
            return
        notify_type = _get(row, "notify_type", 0)
        if type(notify_type) is not int:
            raise ValueError("Rithmic exchange order notification type is malformed")
        if notify_type == 6:
            report = self._order_report(row, "rejected")
            if report is not None:
                self._emit_order_report(report)
            return
        if notify_type != 5:
            return
        if not self.supports_execution_callbacks:
            return
        account = str(_get(row, "account_id", ""))
        symbol = str(_get(row, "symbol", ""))
        exchange = str(_get(row, "exchange", ""))
        route = self._routes.get(symbol)
        if account != self._account or route is None or route[0] != exchange:
            raise ValueError("Rithmic fill callback is outside the bound account or contract")
        tick = route[2]
        fill_id, basket_id = str(_get(row, "fill_id", "")), str(_get(row, "basket_id", ""))
        size, price = _get(row, "fill_size", 0), _get(row, "fill_price", None)
        if (
            tick is None
            or not fill_id
            or not basket_id
            or type(size) is not int
            or size <= 0
            or price is None
        ):
            raise ValueError("Rithmic fill callback lacks exact identity or economics")
        if size % route[1]:
            raise ValueError("Rithmic fill size is not an exact contract multiple")
        price_ticks = Decimal(str(price)) / tick
        if not price_ticks.is_finite() or price_ticks != price_ticks.to_integral_value():
            raise ValueError("Rithmic fill price is not exactly representable in configured ticks")
        transaction = int(_get(row, "transaction_type", 0))
        if transaction not in (1, 2):
            raise ValueError("Rithmic fill direction is unsupported")
        receive_ns = self._clock_ns()
        source_ns = _event_source_ns(row, receive_ns)
        execution = Execution(
            fill_id,
            basket_id,
            _optional_text(_get(row, "user_tag", "")),
            Side.BUY if transaction == 1 else Side.SELL,
            size // route[1],
            int(price_ticks),
            source_ns,
            receive_ns,
            _sequence_number(_get(row, "sequence_number", "0")),
            BrokerScope("rithmic", account),
            symbol,
        )
        for listener in tuple(self._execution_listeners):
            listener(execution)

    async def _on_rithmic_notification(self, row: Any) -> None:
        """Normalize Rithmic open and completed order lifecycle notifications.

        Args:
            row: Value for ``row`` (Any).
        """
        if self._closed:
            return
        notify_type = _get(row, "notify_type", 0)
        if type(notify_type) is not int:
            raise ValueError("Rithmic order notification type is malformed")
        if notify_type in (13, 14, 18):
            report = self._order_report(row, "accepted")
        elif notify_type == 15:
            completion = _get(row, "completion_reason", "")
            if completion == "F":
                report = self._order_report(row, "filled")
                if report is not None:
                    self._submitted_order_ids.discard(report.client_order_id)
                return
            if completion == "C":
                report = self._order_report(row, "canceled")
            else:
                raise ValueError("Rithmic completion reason is unsupported")
        else:
            return
        if report is not None:
            self._emit_order_report(report)

    def _order_report(self, row: Any, status: str) -> BrokerOrderReport | None:
        """Build one report only for a fully correlated account order.

        Args:
            row: Value for ``row`` (Any).
            status: Provider status message or code.

        Returns:
            Result value (BrokerOrderReport | None).
        """
        account = str(_get(row, "account_id", ""))
        symbol = str(_get(row, "symbol", ""))
        exchange = str(_get(row, "exchange", ""))
        route = self._routes.get(symbol)
        client_order_id = _optional_text(_get(row, "user_tag", ""))
        basket_id = _optional_text(_get(row, "basket_id", ""))
        if not client_order_id or client_order_id not in self._submitted_order_ids:
            return None
        if account != self._account or route is None or route[0] != exchange:
            raise ValueError("Rithmic order callback is outside the bound account or contract")
        if not basket_id:
            raise ValueError("Rithmic order callback lacks a basket identifier")
        raw_filled = _get(row, "total_fill_size", None)
        filled_lots: int | None = None
        if raw_filled is not None:
            if type(raw_filled) is not int or raw_filled < 0 or raw_filled % route[1]:
                raise ValueError("Rithmic filled size is not an exact contract multiple")
            filled_lots = raw_filled // route[1]
        if status == "rejected" and filled_lots not in (None, 0):
            raise ValueError("Rithmic rejection contradicts a reported filled size")
        receive_ns = self._clock_ns()
        reason = next(
            (
                value
                for key in ("text", "report_text")
                if (value := _optional_text(_get(row, key, ""))) is not None
            ),
            "",
        )
        return BrokerOrderReport(
            basket_id,
            client_order_id,
            status,
            reason,
            _event_source_ns(row, receive_ns),
            receive_ns,
            _sequence_number(_get(row, "sequence_number", "0")),
            BrokerScope("rithmic", account),
            filled_lots=filled_lots,
        )

    def _emit_order_report(self, report: BrokerOrderReport) -> None:
        """Deliver one account/order status once across provider notification streams.

        Args:
            report: Value for ``report`` (BrokerOrderReport).
        """
        key = (report.broker_order_id, report.status)
        if key in self._seen_order_reports:
            return
        self._seen_order_reports.add(key)
        self._order_report_keys.append(key)
        if len(self._order_report_keys) > 4096:
            self._seen_order_reports.remove(self._order_report_keys.popleft())
        if report.status in {"canceled", "filled", "rejected", "expired"}:
            self._submitted_order_ids.discard(report.client_order_id)
        for listener in tuple(self._order_listeners):
            listener(report)

    async def close(self) -> None:
        """Unregister the fill callback and disconnect the SDK once."""
        if self._closed:
            return
        self._closed = True
        self._order_listeners.clear()
        self._execution_listeners.clear()
        self._quote_listeners.clear()
        self._quote_sides.clear()
        if self._tick_event is not None and self.supports_quote_callbacks:
            self._tick_event -= self._quote_callback
        if self._event is not None and self.supports_order_callbacks:
            self._event -= self._execution_callback
        if self._rithmic_event is not None:
            self._rithmic_event -= self._rithmic_callback
        await self._sdk.disconnect()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from an SDK mapping or attribute object.

    Args:
        obj: Value for ``obj`` (Any).
        key: Value for ``key`` (str).
        default: Value for ``default`` (Any).

    Returns:
        Result value (Any).
    """
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _money_cents(value: Any) -> int:
    """Convert a provider monetary amount to exact integer cents.

    Args:
        value: Decimal-compatible amount in provider currency units.

    Returns:
        The amount in cents.

    Raises:
        ValueError: If the amount is missing or has fractional cents.
    """
    if value is None:
        raise ValueError("Rithmic account snapshot lacks a required money field")
    amount = Decimal(str(value)) * 100
    if not amount.is_finite() or amount != amount.to_integral_value():
        raise ValueError("Rithmic money field cannot be represented in cents")
    return int(amount)


def _price_ticks(value: Any, tick: Decimal) -> int:
    """Convert one finite provider price to exact integer ticks.

    Args:
        value: Provider price in its declared decimal unit.
        tick: Exact positive price tick from the validated instrument route.

    Returns:
        Price as an exact integer tick count.
    """
    try:
        price = Decimal(str(value))
    except (DecimalException, TypeError, ValueError) as exc:
        raise ValueError("Rithmic BBO price is malformed") from exc
    ticks = price / tick
    if not ticks.is_finite() or ticks != ticks.to_integral_value():
        raise ValueError("Rithmic BBO price is not exactly representable in configured ticks")
    return int(ticks)


def _source_ns(row: Any, receive_ns: int) -> int:
    """Convert SDK PnL ``ssboe``/``usecs`` fields to UTC nanoseconds.

    Snapshot protobufs always define these fields, but default zero values do
    not prove a valid provider timestamp, so use receipt time in that case.
    Exchange order notifications additionally expose source_ssboe,
    source_usecs, and source_nsecs for callback consumers.

    Args:
        row: Value for ``row`` (Any).
        receive_ns: Local receive timestamp in UTC nanoseconds.

    Returns:
        Result value (int).
    """
    seconds = _get(row, "ssboe", 0)
    micros = _get(row, "usecs", 0)
    if (
        type(seconds) is not int
        or type(micros) is not int
        or seconds <= 0
        or not 0 <= micros < 1_000_000
    ):
        return receive_ns
    return seconds * 1_000_000_000 + micros * 1_000


def _event_source_ns(row: Any, receive_ns: int) -> int:
    """Use exact notification source fields, falling back to snapshot time rules.

    Args:
        row: SDK notification with optional seconds, microseconds, and nanoseconds.
        receive_ns: Local UTC nanoseconds used when source fields are invalid.

    Returns:
        Provider event time in UTC nanoseconds, or the validated fallback time.
    """
    seconds, micros, nanos = (
        _get(row, "source_ssboe", 0),
        _get(row, "source_usecs", 0),
        _get(row, "source_nsecs", 0),
    )
    if (
        type(seconds) is int
        and seconds > 0
        and type(micros) is int
        and 0 <= micros < 1_000_000
        and type(nanos) is int
        and 0 <= nanos < 1_000
    ):
        return seconds * 1_000_000_000 + micros * 1_000 + nanos
    return _source_ns(row, receive_ns)


def _sequence_number(value: Any) -> int:
    """Parse a provider sequence value, mapping invalid or negative values to zero.

    Args:
        value: Raw input value to validate or normalize.

    Returns:
        Result value (int).
    """
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _optional_text(value: Any) -> str | None:
    """Return nonempty string identifiers and map other values to ``None``.

    Args:
        value: Raw input value to validate or normalize.

    Returns:
        Result value (str | None).
    """
    return value if isinstance(value, str) and value else None
