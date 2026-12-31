"""Pinned ib_async binding for an exact IBKR profile and account."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal, DecimalException
from importlib import import_module
from time import time_ns
from typing import Any

from integrations.ibkr.adapter import IbkrAdapter
from live.contract.broker import BrokerError
from live.contract.provider import BrokerProfile, ProviderKind
from live.contract.reconcile import BrokerSnapshot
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

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_ACTIVE_STATUSES = frozenset({"ApiPending", "PendingSubmit", "PreSubmitted", "Submitted"})


class IbAsyncNativeClient:
    """Normalize ib_async callbacks and methods for the shared IBKR adapter.

    The instance owns the IB client and must be created and called on its event
    loop. It refuses reconciliation because IBKR's API response completion does
    not attest that execution history is final through a requested watermark.
    """

    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    supports_quotes = True
    supports_reconciliation = False
    supports_execution_finality = False
    supports_reduce_only = False
    supports_protection = False
    supports_partial_fill_protection = False

    def __init__(
        self,
        ib: Any,
        profile: BrokerProfile,
        sdk_module: Any,
        *,
        clock_ns: Callable[[], int],
    ) -> None:
        """Bind an already connected client after its exact managed account was checked.

        Args:
            ib: Value for ``ib`` (Any).
            profile: Validated account and provider profile.
            sdk_module: Value for ``sdk_module`` (Any).
            clock_ns: Callable returning current UTC time in nanoseconds.
        """
        self._ib = ib
        self._profile = profile
        self._sdk = sdk_module
        self._clock_ns = clock_ns
        self._settings = dict(profile.provider_settings)
        self._currency = self._settings["account_currency"]
        self._mappings = {item.symbol: item for item in IbkrAdapter.mappings_from_profile(profile)}
        self._by_contract_id = {item.provider_contract_id: item for item in self._mappings.values()}
        self._contracts: dict[str, Any] = {}
        self._trades: dict[str, Any] = {}
        self._handlers: dict[str, Callable[..., None]] = {}
        self._sequence = 0
        self._epoch = 0
        self._closed = False
        for mapping in self._mappings.values():
            if mapping.provider_contract_id is None or mapping.provider_exchange is None:
                raise BrokerError("IBKR native routes require an exact contract ID and exchange")
            contract = sdk_module.Contract(
                conId=mapping.provider_contract_id,
                exchange=mapping.provider_exchange,
                symbol=mapping.symbol,
            )
            self._contracts[mapping.symbol] = contract
            self._ib.reqMktData(contract)
        self._ib.pendingTickersEvent += self._on_pending_tickers
        self._ib.orderStatusEvent += self._on_order_status
        self._ib.execDetailsEvent += self._on_execution
        self._ib.disconnectedEvent += self._on_disconnect

    @classmethod
    async def connect(
        cls,
        profile: BrokerProfile,
        *,
        ib_factory: Callable[[], Any] | None = None,
        sdk_module: Any | None = None,
        clock_ns: Callable[[], int] = time_ns,
    ) -> IbAsyncNativeClient:
        """Connect through the pinned SDK and verify the configured account exactly.

        Args:
            profile: Enabled IBKR profile with verified entitlement evidence.
            ib_factory: Test seam for an SDK IB constructor.
            sdk_module: Test seam for SDK value constructors and startup options.
            clock_ns: Injected UTC nanosecond clock.

        Returns:
            A connected client scoped to the profile account and contracts.

        Raises:
            BrokerError: If the SDK, connection, account, or provider route is unavailable.
        """
        if profile.provider_id != ProviderKind.IBKR or not profile.enabled:
            raise BrokerError("IBKR native connection requires an enabled IBKR profile")
        if (
            not profile.market_data_entitlement_verified
            or not profile.order_api_entitlement_verified
        ):
            raise BrokerError("IBKR profile lacks verified account entitlements")
        settings = dict(profile.provider_settings)
        try:
            host = settings["host"]
            port = int(settings["port"])
            client_id = int(settings["client_id"])
            currency = settings["account_currency"]
        except (KeyError, TypeError, ValueError) as exc:
            raise BrokerError("IBKR profile connection settings are incomplete") from exc
        if (
            not host.strip()
            or not 1 <= port <= 65535
            or client_id <= 0
            or len(currency) != 3
            or not currency.isascii()
            or not currency.isalpha()
            or not currency.isupper()
            or not profile.instruments
        ):
            raise BrokerError("IBKR profile connection settings are invalid")
        sdk = sdk_module
        if sdk is None:
            try:
                sdk = import_module("ib_async")
            except ImportError:
                raise BrokerError("pinned ib_async package is unavailable") from None
        ib = (ib_factory or sdk.IB)()
        try:
            await ib.connectAsync(
                host,
                port,
                clientId=client_id,
                timeout=10.0,
                readonly=False,
                account=profile.scope.account_id,
                raiseSyncErrors=True,
                fetchFields=sdk.StartupFetchNONE,
            )
            accounts = tuple(ib.managedAccounts())
            if not ib.isConnected() or profile.scope.account_id not in accounts:
                raise BrokerError("IBKR did not expose the exact configured account")
            return cls(ib, profile, sdk, clock_ns=clock_ns)
        except BaseException as exc:
            with suppress(Exception):
                ib.disconnect()
            if isinstance(exc, BrokerError):
                raise
            if not isinstance(exc, Exception):
                raise
            raise BrokerError("IBKR connection or account verification failed") from exc

    def set_event_handlers(
        self,
        *,
        on_quote: Callable[[MarketQuote], None],
        on_report: Callable[[BrokerOrderReport], None],
        on_execution: Callable[[Execution], None],
        on_disconnect: Callable[[], None],
    ) -> None:
        """Set normalized callback targets owned by the synchronous adapter.

        Args:
            on_quote: Value for ``on_quote`` (Callable[[MarketQuote], None]).
            on_report: Value for ``on_report`` (Callable[[BrokerOrderReport], None]).
            on_execution: Value for ``on_execution`` (Callable[[Execution], None]).
            on_disconnect: Value for ``on_disconnect`` (Callable[[], None]).
        """
        self._handlers = {
            "quote": on_quote,
            "report": on_report,
            "execution": on_execution,
            "disconnect": on_disconnect,
        }

    async def submit_intent(self, intent: OrderIntent) -> str:
        """Submit one exact-account market or limit order and return its IB order ID.

        Args:
            intent: Normalized order submission intent.

        Returns:
            Result value (str).
        """
        self._require_open()
        if intent.scope != self._profile.scope:
            raise BrokerError("intent scope differs from configured IBKR account")
        mapping = self._mappings.get(intent.symbol)
        if mapping is None:
            raise BrokerError("intent symbol is not in the exact IBKR contract map")
        if (
            not isinstance(intent.client_order_id, str)
            or not intent.client_order_id.strip()
            or not isinstance(intent.side, Side)
            or not isinstance(intent.kind, OrderKind)
            or type(intent.lots) is not int
            or intent.lots <= 0
        ):
            raise BrokerError("IBKR order intent is malformed")
        if intent.protective or intent.reduce_only:
            raise BrokerError("IBKR binding does not support protection or reduce-only orders")
        quantity = Decimal(intent.lots * mapping.lot_size)
        if mapping.provider_min_quantity is not None and quantity < mapping.provider_min_quantity:
            raise BrokerError("IBKR order quantity is below the configured provider minimum")
        if (
            mapping.provider_quantity_step is not None
            and quantity % mapping.provider_quantity_step != 0
        ):
            raise BrokerError("IBKR order quantity is off the configured provider step")
        order = self._sdk.Order()
        order.action = "BUY" if intent.side is Side.BUY else "SELL"
        order.totalQuantity = quantity
        order.account = self._profile.scope.account_id
        order.orderRef = intent.client_order_id
        if intent.kind is OrderKind.MARKET:
            if intent.limit_ticks is not None:
                raise BrokerError("IBKR market order cannot carry a limit price")
            order.orderType = "MKT"
        elif intent.kind is OrderKind.LIMIT:
            if type(intent.limit_ticks) is not int or intent.limit_ticks <= 0:
                raise BrokerError("IBKR limit order requires positive integer price ticks")
            order.orderType = "LMT"
            order.lmtPrice = Decimal(intent.limit_ticks) * Decimal(str(mapping.price_tick))
        else:
            raise BrokerError("IBKR order kind is unsupported")
        try:
            trade = self._ib.placeOrder(self._contracts[intent.symbol], order)
            order_id = trade.order.orderId
            if type(order_id) is not int or order_id <= 0:
                raise BrokerError("IBKR returned no valid broker order identifier")
            result = str(order_id)
            self._trades[result] = trade
            return result
        except Exception as exc:
            self._fail_closed()
            if isinstance(exc, BrokerError):
                raise
            raise BrokerError("IBKR order submission failed or is ambiguous") from exc

    async def cancel_order(self, broker_order_id: str) -> None:
        """Request cancellation of an order returned by this exact client.

        Args:
            broker_order_id: Broker-assigned order identifier.
        """
        self._require_open()
        trade = self._trades.get(broker_order_id)
        if trade is None:
            raise BrokerError("IBKR order identifier is not owned by this connection")
        try:
            self._ib.cancelOrder(trade.order)
        except Exception as exc:
            self._fail_closed()
            raise BrokerError("IBKR cancel request failed or is ambiguous") from exc

    async def positions_snapshot(self) -> list[PositionSnapshot]:
        """Read exact-account positions and fail on unknown active contracts.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        self._require_open()
        try:
            rows = await self._ib.reqPositionsAsync()
            received = self._clock_ns()
            result = []
            for row in rows:
                if row.account != self._profile.scope.account_id:
                    continue
                mapping = self._by_contract_id.get(row.contract.conId)
                if mapping is None or row.position is None:
                    if row.position not in (None, Decimal(0), 0):
                        raise BrokerError("IBKR position has no configured contract route")
                    continue
                quantity = Decimal(str(row.position))
                lots = mapping.quantity_to_lots(abs(quantity)) if quantity else 0
                result.append(
                    PositionSnapshot(
                        mapping.symbol,
                        lots if quantity >= 0 else -lots,
                        received,
                        received,
                        self._profile.scope,
                    )
                )
            return result
        except Exception as exc:
            self._fail_closed()
            if isinstance(exc, BrokerError):
                raise
            raise BrokerError("IBKR positions request failed") from exc

    async def account_snapshot(self) -> AccountSnapshot:
        """Read exact-account cash and net liquidation in the configured currency.

        Returns:
            Result value (AccountSnapshot).
        """
        self._require_open()
        try:
            rows = await self._ib.accountSummaryAsync(self._profile.scope.account_id)
            cash = self._account_value(rows, "TotalCashValue")
            equity = self._account_value(rows, "NetLiquidation")
            received = self._clock_ns()
            return AccountSnapshot(
                self._money_cents(cash),
                self._money_cents(equity),
                received,
                received,
                self._profile.scope,
            )
        except Exception as exc:
            self._fail_closed()
            if isinstance(exc, BrokerError):
                raise
            raise BrokerError("IBKR account summary request failed") from exc

    async def reconciliation_snapshot(
        self, scope: BrokerScope, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Refuse to invent an execution-finality watermark IBKR does not attest.

        Args:
            scope: Bound venue and account scope.
            history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
            as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.

        Returns:
            Result value (BrokerSnapshot).
        """
        del scope, history_from_ns, as_of_ns
        raise BrokerError("IBKR API response completion cannot prove execution finality")

    async def close(self) -> None:
        """Stop data delivery and disconnect the owned TWS/Gateway client."""
        if self._closed:
            return
        self._closed = True
        for event_name, handler in (
            ("pendingTickersEvent", self._on_pending_tickers),
            ("orderStatusEvent", self._on_order_status),
            ("execDetailsEvent", self._on_execution),
            ("disconnectedEvent", self._on_disconnect),
        ):
            with suppress(Exception):
                event = getattr(self._ib, event_name)
                event -= handler
        for contract in self._contracts.values():
            with suppress(Exception):
                self._ib.cancelMktData(contract)
        with suppress(Exception):
            self._ib.disconnect()

    def _on_pending_tickers(self, tickers: Iterable[Any]) -> None:
        """Normalize complete bid/ask updates for the configured IBKR contracts.

        Any malformed mapped ticker fails the native client closed so stale market
        data cannot continue to authorize the runtime.

        Args:
            tickers: Value for ``tickers`` (Iterable[Any]).
        """
        for ticker in tickers:
            try:
                mapping = self._by_contract_id.get(ticker.contract.conId)
                if (
                    mapping is None
                    or ticker.bid is None
                    or ticker.ask is None
                    or ticker.time is None
                ):
                    continue
                source_ns = self._datetime_ns(ticker.time)
                self._emit(
                    "quote",
                    MarketQuote(
                        mapping.symbol,
                        mapping.price_to_ticks(ticker.bid),
                        mapping.price_to_ticks(ticker.ask),
                        source_ns,
                        self._clock_ns(),
                        self._next_sequence(),
                    ),
                )
            except (AttributeError, BrokerError, DecimalException, TypeError, ValueError):
                self._fail_closed()

    def _on_order_status(self, trade: Any) -> None:
        """Map one order-status callback to an account-scoped report.

        Unknown provider states are ignored; malformed identity, route, or fill
        quantity triggers the disconnect handler.

        Args:
            trade: Value for ``trade`` (Any).
        """
        try:
            order = trade.order
            if order.account != self._profile.scope.account_id:
                raise BrokerError("IBKR order callback account differs from configured account")
            mapping = self._by_contract_id.get(trade.contract.conId)
            if mapping is None or not order.orderRef:
                raise BrokerError("IBKR order callback has no exact route or client identity")
            if type(order.orderId) is not int or order.orderId <= 0:
                raise BrokerError("IBKR order callback has no valid broker identifier")
            raw_status = trade.orderStatus.status
            statuses = {
                "ApiCancelled": "canceled",
                "Cancelled": "canceled",
                "Filled": "filled",
                "Inactive": "rejected",
            }
            status = statuses.get(raw_status)
            filled_value = trade.orderStatus.filled
            filled_lots = None
            if filled_value is not None and Decimal(str(filled_value)) > 0:
                filled_lots = mapping.quantity_to_lots(Decimal(str(filled_value)))
                if raw_status in _ACTIVE_STATUSES:
                    requested = mapping.quantity_to_lots(Decimal(str(order.totalQuantity)))
                    status = "filled" if filled_lots >= requested else "partially_filled"
            elif raw_status in _ACTIVE_STATUSES:
                status = "accepted"
            if status is None:
                return
            if status == "filled" and filled_lots is None:
                raise BrokerError("IBKR filled status lacks a complete quantity")
            now = self._clock_ns()
            self._emit(
                "report",
                BrokerOrderReport(
                    str(order.orderId),
                    order.orderRef,
                    status,
                    str(getattr(trade, "advancedError", "")),
                    now,
                    now,
                    self._next_sequence(),
                    self._profile.scope,
                    self._epoch,
                    filled_lots,
                ),
            )
        except (AttributeError, BrokerError, DecimalException, TypeError, ValueError):
            self._fail_closed()

    def _on_execution(self, trade: Any, fill: Any) -> None:
        """Normalize one exact-account execution callback into local units.

        The callback requires a configured contract, stable execution/order IDs,
        a recognized side, whole lots, integer ticks, and source time.

        Args:
            trade: Value for ``trade`` (Any).
            fill: Provider fill or trade execution record.
        """
        try:
            details = fill.execution
            if details.acctNumber != self._profile.scope.account_id:
                raise BrokerError("IBKR execution callback account differs from configured account")
            mapping = self._by_contract_id.get(fill.contract.conId)
            if mapping is None:
                raise BrokerError("IBKR execution has no exact configured contract route")
            if (
                not isinstance(details.execId, str)
                or not details.execId
                or type(details.orderId) is not int
                or details.orderId <= 0
            ):
                raise BrokerError("IBKR execution lacks valid broker identifiers")
            client_order_id = details.orderRef or trade.order.orderRef
            side = {"BOT": Side.BUY, "BUY": Side.BUY, "SLD": Side.SELL, "SELL": Side.SELL}.get(
                details.side
            )
            if not client_order_id or side is None:
                raise BrokerError("IBKR execution lacks an exact client order or side")
            received = self._clock_ns()
            self._emit(
                "execution",
                Execution(
                    str(details.execId),
                    str(details.orderId),
                    client_order_id,
                    side,
                    mapping.quantity_to_lots(Decimal(str(details.shares))),
                    mapping.price_to_ticks(details.price),
                    self._datetime_ns(fill.time),
                    received,
                    self._next_sequence(),
                    self._profile.scope,
                    mapping.symbol,
                    self._epoch,
                ),
            )
        except (AttributeError, BrokerError, DecimalException, TypeError, ValueError):
            self._fail_closed()

    def _on_disconnect(self) -> None:
        """Notify the adapter that IBKR disconnected and entries must halt."""
        self._fail_closed()

    def _emit(self, handler: str, event: Any) -> None:
        """Deliver a normalized event and treat consumer failure as a disconnect.

        Args:
            handler: Value for ``handler`` (str).
            event: Provider callback event payload.
        """
        target = self._handlers.get(handler)
        if target is not None:
            try:
                target(event)
            except Exception:
                self._fail_closed()

    def _fail_closed(self) -> None:
        """Signal the adapter's disconnect callback when present."""
        target = self._handlers.get("disconnect")
        if target is not None:
            target()

    def _next_sequence(self) -> int:
        """Advance and return the session-local event sequence.

        Returns:
            Result value (int).
        """
        self._sequence += 1
        return self._sequence

    def _require_open(self) -> None:
        """Reject operations after local close or loss of the IBKR connection."""
        if self._closed or not self._ib.isConnected():
            raise BrokerError("IBKR native connection is unavailable")

    def _account_value(self, rows: Iterable[Any], tag: str) -> Decimal:
        """Select one account, currency, and non-model summary value by exact tag.

        Args:
            rows: IBKR account-summary rows returned by the client.
            tag: Summary field required by the caller, such as ``NetLiquidation``.

        Returns:
            The unique finite decimal value for the exact configured account.

        Raises:
            BrokerError: If the provider returned zero, multiple, or invalid matches.
        """
        values = [
            Decimal(str(row.value))
            for row in rows
            if row.account == self._profile.scope.account_id
            and row.tag == tag
            and row.currency == self._currency
            and not getattr(row, "modelCode", "")
        ]
        if len(values) != 1 or not values[0].is_finite():
            raise BrokerError(f"IBKR account summary lacks one valid {tag} value")
        return values[0]

    @staticmethod
    def _money_cents(value: Decimal) -> int:
        """Convert a finite currency value to cents without rounding.

        Args:
            value: Provider currency value in major units.

        Returns:
            Exact integer cents.

        Raises:
            BrokerError: If the value is nonfinite or has fractional cents.
        """
        cents = value * 100
        if not cents.is_finite() or cents != cents.to_integral_value():
            raise BrokerError("IBKR account value is not an exact cent amount")
        return int(cents)

    @staticmethod
    def _datetime_ns(value: Any) -> int:
        """Convert one timezone-aware provider timestamp to UTC epoch nanoseconds.

        Args:
            value: Python datetime supplied by IBKR with an explicit timezone.

        Returns:
            Integer nanoseconds since the Unix epoch.

        Raises:
            BrokerError: If the timestamp is absent or timezone-naive.
        """
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise BrokerError("IBKR event lacks a timezone-aware source timestamp")
        delta = value.astimezone(UTC) - _EPOCH
        return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000
