"""Tradovate REST/WebSocket bridge for the broker-neutral live contract."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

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


class TradovateClient(Protocol):
    """Injected async REST/WebSocket client with normalized stream and snapshot reads."""

    async def place_order(self, payload: dict[str, object]) -> Mapping[str, object]:
        """Call ``/order/placeorder`` with an already validated provider request.

        Args:
            payload: Provider message payload.

        Returns:
            Result value (Mapping[str, object]).
        """
        ...

    async def cancel_order(self, account_id: int, order_id: int) -> None:
        """Call ``/order/cancelorder`` for one exact account and order identity.

        Args:
            account_id: Configured broker account identifier.
            order_id: Provider order identifier.
        """
        ...

    async def poll_quotes(self) -> list[MarketQuote]:
        """Return normalized quote events from the subscribed WebSocket stream.

        Returns:
            Result value (list[MarketQuote]).
        """
        ...

    async def poll_reports(self) -> list[BrokerOrderReport]:
        """Return normalized order property events from the subscribed stream.

        Returns:
            Result value (list[BrokerOrderReport]).
        """
        ...

    async def poll_executions(self) -> list[Execution]:
        """Return normalized execution reports from the subscribed stream.

        Returns:
            Result value (list[Execution]).
        """
        ...

    async def positions_snapshot(self, account_id: int) -> list[PositionSnapshot]:
        """Return current normalized positions for one integer account entity ID.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        ...

    async def account_snapshot(self, account_id: int) -> AccountSnapshot:
        """Return current normalized cash and equity for one integer account ID.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (AccountSnapshot).
        """
        ...

    async def reconciliation_snapshot(
        self, account_id: int, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Return explicitly complete orders, fills, positions, and account evidence.

        Args:
            account_id: Configured broker account identifier.
            history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
            as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.

        Returns:
            Result value (BrokerSnapshot).
        """
        ...

    async def close(self) -> None:
        """Close REST and WebSocket resources and stop event delivery."""
        ...


@dataclass(frozen=True, slots=True)
class TradovateInstrument:
    """Bind one Tradovate contract to exact project price and lot units."""

    symbol: str
    price_tick: Decimal
    quantity_per_lot: Decimal
    provider_contract_id: int | None = None

    def __post_init__(self) -> None:
        """Reject noncanonical symbols and nonpositive unit mappings."""
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("Tradovate instrument requires a nonempty symbol")
        if self.provider_contract_id is not None and (
            type(self.provider_contract_id) is not int or self.provider_contract_id <= 0
        ):
            raise ValueError("Tradovate provider contract ID must be a positive integer")
        for field in ("price_tick", "quantity_per_lot"):
            try:
                value = Decimal(str(getattr(self, field)))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError(f"Tradovate {field} must be a positive decimal") from exc
            if not value.is_finite() or value <= 0:
                raise ValueError(f"Tradovate {field} must be a positive decimal")
            object.__setattr__(self, field, value)


class TradovateAdapter:
    """Enforce Tradovate account semantics over an injected async API client.

    The adapter constructs the documented automated-order payload and accepts
    orders only after exact-window reconciliation. The REST/WebSocket client
    owns authentication, stream subscription, provider JSON decoding, and I/O.
    """

    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    supports_quotes = True
    supports_reconciliation = True
    supports_execution_finality = True
    supports_reduce_only = False
    supports_protection = False
    supports_partial_fill_protection = False

    def __init__(
        self,
        client: TradovateClient,
        loop: asyncio.AbstractEventLoop,
        scope: BrokerScope,
        account_spec: str,
        instruments: tuple[TradovateInstrument, ...],
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> None:
        """Bind the API client to one canonical Tradovate account and contracts.

        Args:
            client: Async API client whose operations run on ``loop``.
            loop: Running loop that owns REST and WebSocket client state.
            scope: Exact Tradovate account identity from the broker profile.
            account_spec: Exact account owner name required by ``placeorder``.
            instruments: Provider contract symbols and exact project unit mapping.
            timeout: Maximum seconds to wait for each async API operation.
            clock_ns: Injected UTC nanosecond clock.
            max_pending: Maximum recent execution IDs retained for deduplication.

        Raises:
            ValueError: If account identity, contracts, timeout, or dedupe size is invalid.
        """
        if not isinstance(scope, BrokerScope) or scope.venue != "tradovate":
            raise ValueError("Tradovate adapter requires an exact Tradovate account scope")
        try:
            account_id = int(scope.account_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("Tradovate account scope must use its numeric entity ID") from exc
        if account_id <= 0 or str(account_id) != scope.account_id:
            raise ValueError("Tradovate account ID must use canonical positive integer text")
        if not isinstance(account_spec, str) or not account_spec.strip():
            raise ValueError("Tradovate accountSpec must be a nonempty configured identity")
        if (
            not isinstance(instruments, tuple)
            or not instruments
            or any(not isinstance(item, TradovateInstrument) for item in instruments)
        ):
            raise ValueError("Tradovate adapter requires configured instrument mappings")
        if len({item.symbol for item in instruments}) != len(instruments):
            raise ValueError("Tradovate provider symbols must be unique")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("Tradovate timeout must be positive")
        if type(max_pending) is not int or max_pending <= 0:
            raise ValueError("Tradovate max_pending must be a positive integer")
        self._client = client
        self.supports_quotes = bool(getattr(client, "supports_quotes", False))
        self.supported_order_kinds = frozenset(getattr(client, "supported_order_kinds", ()))
        self.supports_reconciliation = bool(getattr(client, "supports_reconciliation", False))
        self.supports_execution_finality = bool(
            getattr(client, "supports_execution_finality", False)
        )
        self._loop = loop
        self._scope = scope
        self._account_id = account_id
        self._account_spec = account_spec
        self._instruments = {item.symbol: item for item in instruments}
        self._timeout = float(timeout)
        self._clock_ns = clock_ns
        self._max_pending = max_pending
        self._lock = threading.Lock()
        self._connected = True
        self._reconciled = False
        self._closing = False
        self._closed = False
        self._heartbeat = 0
        self._seen_executions: set[str] = set()
        self._execution_order: deque[str] = deque()

    @classmethod
    def from_profile(
        cls,
        client: TradovateClient,
        loop: asyncio.AbstractEventLoop,
        profile: BrokerProfile,
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> TradovateAdapter:
        """Bind a client to the exact account spec and instruments in a profile.

        Args:
            client: Underlying provider transport or SDK client.
            loop: Asyncio event loop driving provider I/O.
            profile: Validated account and provider profile.
            timeout: Operation timeout in seconds.
            clock_ns: Callable returning current UTC time in nanoseconds.
            max_pending: Maximum number of buffered pending events.

        Returns:
            Result value (TradovateAdapter).
        """
        return cls(
            client,
            loop,
            profile.scope,
            cls.account_spec_from_profile(profile),
            cls.instruments_from_profile(profile),
            timeout=timeout,
            clock_ns=clock_ns,
            max_pending=max_pending,
        )

    @staticmethod
    def account_spec_from_profile(profile: BrokerProfile) -> str:
        """Require the exact Tradovate account owner name from provider settings.

        Args:
            profile: Validated account and provider profile.

        Returns:
            Result value (str).
        """
        if profile.provider_id != ProviderKind.TRADOVATE:
            raise ValueError("Tradovate adapter requires a Tradovate broker profile")
        account_spec = profile.provider_setting("account_spec")
        if account_spec is None:
            raise ValueError("Tradovate profile requires an exact account_spec setting")
        return account_spec

    @staticmethod
    def instruments_from_profile(profile: BrokerProfile) -> tuple[TradovateInstrument, ...]:
        """Build exact Tradovate symbols and units from a validated profile.

        Args:
            profile: Validated account and provider profile.

        Returns:
            Result value (tuple[TradovateInstrument, ...]).
        """
        if profile.provider_id != ProviderKind.TRADOVATE:
            raise ValueError("Tradovate adapter requires a Tradovate broker profile")
        return tuple(
            TradovateInstrument(
                route.provider_symbol,
                route.price_tick,
                route.provider_quantity_per_lot,
                route.provider_contract_id,
            )
            for route in profile.instruments
        )

    def _call(self, method_name: str, *args: object, allow_closing: bool = False) -> Any:
        """Run one provider coroutine on the owning loop and fail closed on timeout.

        Args:
            method_name: Client coroutine method name to invoke.
            *args: Positional arguments forwarded to the underlying call.
            allow_closing: Whether the call is permitted while the adapter is closing.

        Returns:
            Result value (Any).
        """
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._loop:
            raise BrokerError("synchronous Tradovate adapter call from its event-loop thread")
        if (
            self._closed
            or (self._closing and not allow_closing)
            or (not self._connected and not allow_closing)
        ):
            raise BrokerError("Tradovate connection unavailable; outcome may be ambiguous")
        method = getattr(self._client, method_name, None)
        if not callable(method):
            raise BrokerError(f"Tradovate client does not support {method_name}")
        try:
            future = asyncio.run_coroutine_threadsafe(method(*args), self._loop)
            result = future.result(self._timeout)
        except concurrent.futures.TimeoutError as exc:
            with self._lock:
                self._connected = False
                self._reconciled = False
            raise BrokerError("Tradovate request timed out; reconcile before reuse") from exc
        except Exception as exc:
            raise BrokerError(f"Tradovate {method_name} failed: {exc}") from exc
        self._heartbeat = self._clock_ns()
        return result

    def submit(self, intent: OrderIntent) -> str:
        """Build and send one supported automated Tradovate futures order.

        Args:
            intent: Exact account and provider-symbol order intent.

        Returns:
            Canonical string form of the positive Tradovate order entity ID.

        Raises:
            BrokerError: If scope, units, semantics, response, or transport is invalid.
        """
        if intent.scope != self._scope:
            raise BrokerError("Tradovate intent account scope does not match configured account")
        instrument = self._instruments.get(intent.symbol)
        if instrument is None:
            raise BrokerError("Tradovate intent symbol is not configured")
        if intent.kind not in (OrderKind.MARKET, OrderKind.LIMIT):
            raise BrokerError("Tradovate adapter only supports market and limit orders")
        if intent.protective or intent.reduce_only:
            raise BrokerError(
                "Tradovate adapter does not provide protective or reduce-only semantics"
            )
        if type(intent.lots) is not int or intent.lots <= 0:
            raise BrokerError("Tradovate order quantity must be a positive integer lot count")
        quantity = Decimal(intent.lots) * instrument.quantity_per_lot
        if not quantity.is_finite() or quantity <= 0 or quantity != quantity.to_integral_value():
            raise BrokerError("Tradovate order quantity is not an integer provider contract count")
        if intent.kind is OrderKind.MARKET:
            if intent.limit_ticks is not None:
                raise BrokerError("Tradovate market order must not include a limit price")
            order_type = "Market"
            price: float | None = None
        else:
            if type(intent.limit_ticks) is not int:
                raise BrokerError("Tradovate limit order requires an integral price tick")
            exact_price = instrument.price_tick * intent.limit_ticks
            price = float(exact_price)
            if not exact_price.is_finite() or Decimal(str(price)) != exact_price:
                raise BrokerError(
                    "Tradovate limit price cannot be represented safely in its JSON API"
                )
            order_type = "Limit"
        payload: dict[str, object] = {
            "accountSpec": self._account_spec,
            "accountId": self._account_id,
            "action": "Buy" if intent.side is Side.BUY else "Sell",
            "symbol": instrument.symbol,
            "orderQty": int(quantity),
            "orderType": order_type,
            "isAutomated": True,
            "text": intent.client_order_id,
        }
        if price is not None:
            payload["price"] = price
        with self._lock:
            if not self._reconciled:
                raise BrokerError("Tradovate account must be reconciled before order submission")
        try:
            response = self._call("place_order", payload)
        except BrokerError:
            with self._lock:
                self._reconciled = False
            raise
        if not isinstance(response, Mapping):
            self.on_disconnect()
            raise BrokerError("Tradovate placeorder returned a malformed response")
        error_text = response.get("errorText")
        order_id = response.get("orderId")
        if error_text is not None or type(order_id) is not int or order_id <= 0:
            self.on_disconnect()
            raise BrokerError("Tradovate did not acknowledge a positive order ID")
        return str(order_id)

    def cancel(self, broker_order_id: str) -> None:
        """Cancel one exact numeric Tradovate order ID under the configured account.

        Args:
            broker_order_id: Broker-assigned order identifier.
        """
        if not isinstance(broker_order_id, str):
            raise BrokerError("Tradovate cancel requires canonical numeric order ID text")
        try:
            order_id = int(broker_order_id)
        except ValueError as exc:
            raise BrokerError("Tradovate cancel requires canonical numeric order ID text") from exc
        if order_id <= 0 or str(order_id) != broker_order_id:
            raise BrokerError("Tradovate cancel requires canonical numeric order ID text")
        self._call("cancel_order", self._account_id, order_id)

    def on_disconnect(self) -> None:
        """Require a full reconciliation before entry after disconnect."""
        with self._lock:
            self._connected = False
            self._reconciled = False

    def on_reconnect(self) -> None:
        """Restore transport availability while keeping entry disabled pending reconciliation."""
        with self._lock:
            if not self._closing and not self._closed:
                self._connected = True
                self._reconciled = False

    def _validate_rows(
        self,
        rows: object,
        row_type: type[Any],
        *,
        symbol_field: bool,
        account_scoped: bool = True,
    ) -> list[Any]:
        """Check that provider events stay inside the selected account and contract set.

        Args:
            rows: Raw provider records to validate.
            row_type: Expected normalized record class.
            symbol_field: Attribute name holding the instrument symbol.
            account_scoped: Whether each record must match the configured account scope.

        Returns:
            Result value (list[Any]).
        """
        if not isinstance(rows, list) or any(not isinstance(row, row_type) for row in rows):
            raise BrokerError("Tradovate client returned malformed normalized event rows")
        for row in rows:
            if account_scoped and getattr(row, "scope", None) != self._scope:
                self.on_disconnect()
                raise BrokerError("Tradovate event account scope does not match configured account")
            if symbol_field and getattr(row, "symbol", None) not in self._instruments:
                self.on_disconnect()
                raise BrokerError("Tradovate event symbol is not configured")
            if isinstance(row, MarketQuote) and (
                type(row.bid_ticks) is not int
                or type(row.ask_ticks) is not int
                or row.bid_ticks > row.ask_ticks
                or type(row.source_ns) is not int
                or row.source_ns < 0
                or type(row.receive_ns) is not int
                or row.receive_ns < 0
                or type(row.sequence) is not int
                or row.sequence < 0
            ):
                self.on_disconnect()
                raise BrokerError("Tradovate quote is malformed")
            if isinstance(row, BrokerOrderReport) and (
                not isinstance(row.broker_order_id, str)
                or not row.broker_order_id.strip()
                or not isinstance(row.client_order_id, str)
                or not row.client_order_id.strip()
                or not isinstance(row.status, str)
                or not row.status.strip()
                or type(row.source_ns) is not int
                or row.source_ns < 0
                or type(row.receive_ns) is not int
                or row.receive_ns < 0
            ):
                self.on_disconnect()
                raise BrokerError("Tradovate order report is malformed")
            if isinstance(row, Execution) and (
                not isinstance(row.execution_id, str)
                or not row.execution_id.strip()
                or not isinstance(row.broker_order_id, str)
                or not row.broker_order_id.strip()
                or not isinstance(row.side, Side)
                or type(row.lots) is not int
                or row.lots <= 0
                or type(row.price_ticks) is not int
                or type(row.source_ns) is not int
                or row.source_ns < 0
                or type(row.receive_ns) is not int
                or row.receive_ns < 0
            ):
                self.on_disconnect()
                raise BrokerError("Tradovate execution is malformed")
            if isinstance(row, PositionSnapshot) and (
                type(row.net_lots) is not int
                or type(row.source_ns) is not int
                or row.source_ns < 0
                or type(row.receive_ns) is not int
                or row.receive_ns < 0
            ):
                self.on_disconnect()
                raise BrokerError("Tradovate position row is malformed")
        return rows

    def poll_quotes(self) -> list[MarketQuote]:
        """Return account-independent quotes only for configured Tradovate symbols.

        Returns:
            Result value (list[MarketQuote]).
        """
        return self._validate_rows(
            self._call("poll_quotes"), MarketQuote, symbol_field=True, account_scoped=False
        )

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Return order events after exact-account validation.

        Returns:
            Result value (list[BrokerOrderReport]).
        """
        return self._validate_rows(
            self._call("poll_reports"), BrokerOrderReport, symbol_field=False
        )

    def poll_executions(self) -> list[Execution]:
        """Return account-scoped execution events after bounded duplicate suppression.

        Returns:
            Result value (list[Execution]).
        """
        rows = self._validate_rows(self._call("poll_executions"), Execution, symbol_field=True)
        unique: list[Execution] = []
        with self._lock:
            for row in rows:
                if row.execution_id in self._seen_executions:
                    continue
                unique.append(row)
                self._seen_executions.add(row.execution_id)
                self._execution_order.append(row.execution_id)
                if len(self._execution_order) > self._max_pending:
                    self._seen_executions.remove(self._execution_order.popleft())
        return unique

    def positions(self) -> list[PositionSnapshot]:
        """Return exact-account positions with no duplicate contract rows.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        rows = self._validate_rows(
            self._call("positions_snapshot", self._account_id), PositionSnapshot, symbol_field=True
        )
        if len({row.symbol for row in rows}) != len(rows):
            raise BrokerError("Tradovate position snapshot contains duplicate contracts")
        return rows

    def account(self) -> AccountSnapshot:
        """Return account values for the exact numeric Tradovate entity ID.

        Returns:
            Result value (AccountSnapshot).
        """
        row = self._call("account_snapshot", self._account_id)
        if (
            not isinstance(row, AccountSnapshot)
            or row.scope != self._scope
            or type(row.balance_cents) is not int
            or type(row.equity_cents) is not int
            or type(row.source_ns) is not int
            or row.source_ns < 0
            or type(row.receive_ns) is not int
            or row.receive_ns < 0
        ):
            raise BrokerError("Tradovate account snapshot is malformed or out of scope")
        return row

    def reconciliation_snapshot(self, history_from_ns: int, as_of_ns: int) -> BrokerSnapshot:
        """Return complete exact-window evidence and enable entry only after verification.

        Args:
            history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
            as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.

        Returns:
            Result value (BrokerSnapshot).
        """
        if (
            type(history_from_ns) is not int
            or type(as_of_ns) is not int
            or history_from_ns < 0
            or as_of_ns < history_from_ns
        ):
            raise BrokerError("Tradovate reconciliation window is invalid")
        with self._lock:
            self._reconciled = False
        snapshot = self._call(
            "reconciliation_snapshot", self._account_id, history_from_ns, as_of_ns
        )
        if not isinstance(snapshot, BrokerSnapshot):
            raise BrokerError("Tradovate client returned a malformed reconciliation snapshot")
        errors = snapshot.coverage_errors(self._scope, history_from_ns)
        if (
            snapshot.history_from_ns != history_from_ns
            or snapshot.as_of_ns != as_of_ns
            or snapshot.execution_final_through_ns is None
            or snapshot.execution_final_through_ns < as_of_ns
            or errors
            or any(row.symbol not in self._instruments for row in snapshot.positions)
            or any(row.symbol not in self._instruments for row in snapshot.executions)
        ):
            raise BrokerError(
                "Tradovate snapshot is incomplete or differs from requested scope/window"
            )
        with self._lock:
            self._reconciled = True
        return snapshot

    def heartbeat_ns(self) -> int:
        """Return the local time of the most recently received Tradovate response/event.

        Returns:
            Result value (int).
        """
        return self._heartbeat

    def close(self) -> None:
        """Close the API client and reject all further broker operations."""
        with self._lock:
            if self._closed:
                return
            self._closing = True
            self._reconciled = False
        try:
            self._call("close", allow_closing=True)
        finally:
            with self._lock:
                self._connected = False
                self._closing = False
                self._closed = True


__all__ = ["TradovateAdapter", "TradovateClient", "TradovateInstrument"]
