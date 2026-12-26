"""CQG WebAPI protobuf/WebSocket bridge for the broker-neutral live contract."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from collections import deque
from collections.abc import Callable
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


class CQGWebAPIClient(Protocol):
    """Injected protobuf/WebSocket binding with account-scoped normalized events."""

    async def submit_order(
        self,
        account_id: int,
        contract_id: int,
        client_order_id: str,
        side: Side,
        quantity: int,
        order_type: OrderKind,
        limit_price: Decimal | None,
    ) -> str:
        """Send one subscribed CQG OrderRequest and resolve its OrderStatus identity.

        Args:
            account_id: Exact authorized CQG trading account ID.
            contract_id: CQG server contract ID from the configured instrument map.
            client_order_id: Stable local identity bound to the CQG client order ID.
            side: Buy or sell direction.
            quantity: Positive provider contract count.
            order_type: Market or limit order type.
            limit_price: Exact decimal limit price, or ``None`` for market.

        Returns:
            CQG chain order identity after matching the request to a provider response.
        """
        ...

    async def cancel_order(self, account_id: int, broker_order_id: str) -> None:
        """Send one CQG CancelOrder request for the specified account and chain order.

        Args:
            account_id: Configured broker account identifier.
            broker_order_id: Broker-assigned order identifier.
        """
        ...

    async def poll_quotes(self) -> list[MarketQuote]:
        """Return normalized quote events from the CQG market-data subscription.

        Returns:
            Result value (list[MarketQuote]).
        """
        ...

    async def poll_reports(self) -> list[BrokerOrderReport]:
        """Return normalized CQG order status events from TradeSubscription.

        Returns:
            Result value (list[BrokerOrderReport]).
        """
        ...

    async def poll_executions(self) -> list[Execution]:
        """Return normalized CQG trade records from order status updates.

        Returns:
            Result value (list[Execution]).
        """
        ...

    async def positions_snapshot(self, account_id: int) -> list[PositionSnapshot]:
        """Return current CQG positions for one exact account ID.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        ...

    async def account_snapshot(self, account_id: int) -> AccountSnapshot:
        """Return current CQG account summary for one exact account ID.

        Args:
            account_id: Configured broker account identifier.

        Returns:
            Result value (AccountSnapshot).
        """
        ...

    async def reconciliation_snapshot(
        self, account_id: int, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Return explicitly complete CQG orders, trades, positions, and account evidence.

        Args:
            account_id: Configured broker account identifier.
            history_from_ns: Inclusive execution-history start timestamp in UTC nanoseconds.
            as_of_ns: Reconciliation cutoff timestamp in UTC nanoseconds.

        Returns:
            Result value (BrokerSnapshot).
        """
        ...

    async def close(self) -> None:
        """Close the WebSocket and stop CQG stream delivery."""
        ...


@dataclass(frozen=True, slots=True)
class CQGInstrument:
    """Bind one CQG contract ID to project symbol, price tick, and lot units."""

    symbol: str
    contract_id: int
    price_tick: Decimal
    contracts_per_lot: int

    def __post_init__(self) -> None:
        """Reject noncanonical contract IDs and invalid unit mappings."""
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("CQG instrument requires a nonempty symbol")
        if type(self.contract_id) is not int or self.contract_id <= 0:
            raise ValueError("CQG contract ID must be a positive integer")
        if type(self.contracts_per_lot) is not int or self.contracts_per_lot <= 0:
            raise ValueError("CQG contracts_per_lot must be a positive integer")
        try:
            tick = Decimal(str(self.price_tick))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError("CQG price tick must be a positive decimal") from exc
        if not tick.is_finite() or tick <= 0:
            raise ValueError("CQG price tick must be a positive decimal")
        object.__setattr__(self, "price_tick", tick)


class CQGWebAPIAdapter:
    """Enforce CQG account and instrument identity over an injected WebAPI client.

    The injected binding owns protobuf encoding, WebSocket authentication,
    TradeSubscription setup, and provider-message normalization. The adapter
    refuses entry until complete final reconciliation succeeds.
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
        client: CQGWebAPIClient,
        loop: asyncio.AbstractEventLoop,
        scope: BrokerScope,
        instruments: tuple[CQGInstrument, ...],
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> None:
        """Bind a CQG client to one canonical numeric account and contract set.

        Args:
            client: Underlying provider transport or SDK client.
            loop: Asyncio event loop driving provider I/O.
            scope: Bound venue and account scope.
            instruments: Mapping of canonical symbols to provider instrument specs.
            timeout: Operation timeout in seconds.
            clock_ns: Callable returning current UTC time in nanoseconds.
            max_pending: Maximum number of buffered pending events.
        """
        if not isinstance(scope, BrokerScope) or scope.venue != "cqg_webapi":
            raise ValueError("CQG adapter requires an exact CQG WebAPI account scope")
        try:
            account_id = int(scope.account_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("CQG account scope must use its numeric entity ID") from exc
        if account_id <= 0 or str(account_id) != scope.account_id:
            raise ValueError("CQG account ID must use canonical positive integer text")
        if (
            not isinstance(instruments, tuple)
            or not instruments
            or any(not isinstance(item, CQGInstrument) for item in instruments)
        ):
            raise ValueError("CQG adapter requires configured contract mappings")
        if len({item.symbol for item in instruments}) != len(instruments) or len(
            {item.contract_id for item in instruments}
        ) != len(instruments):
            raise ValueError("CQG contract symbols and IDs must be unique")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("CQG timeout must be positive")
        if type(max_pending) is not int or max_pending <= 0:
            raise ValueError("CQG max_pending must be a positive integer")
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
        client: CQGWebAPIClient,
        loop: asyncio.AbstractEventLoop,
        profile: BrokerProfile,
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> CQGWebAPIAdapter:
        """Bind a CQG client to the exact account and contract IDs in a profile.

        Args:
            client: Underlying provider transport or SDK client.
            loop: Asyncio event loop driving provider I/O.
            profile: Validated account and provider profile.
            timeout: Operation timeout in seconds.
            clock_ns: Callable returning current UTC time in nanoseconds.
            max_pending: Maximum number of buffered pending events.

        Returns:
            Result value (CQGWebAPIAdapter).
        """
        return cls(
            client,
            loop,
            profile.scope,
            cls.instruments_from_profile(profile),
            timeout=timeout,
            clock_ns=clock_ns,
            max_pending=max_pending,
        )

    @staticmethod
    def instruments_from_profile(profile: BrokerProfile) -> tuple[CQGInstrument, ...]:
        """Build exact CQG contract IDs and units from a validated profile.

        Args:
            profile: Validated account and provider profile.

        Returns:
            Result value (tuple[CQGInstrument, ...]).
        """
        if profile.provider_id != ProviderKind.CQG_WEBAPI:
            raise ValueError("CQG adapter requires a CQG WebAPI broker profile")
        instruments: list[CQGInstrument] = []
        for route in profile.instruments:
            quantity = route.provider_quantity_per_lot
            if route.provider_contract_id is None or quantity != quantity.to_integral_value():
                raise ValueError("CQG profile route lacks a contract ID or integer contract units")
            instruments.append(
                CQGInstrument(
                    route.provider_symbol,
                    route.provider_contract_id,
                    route.price_tick,
                    int(quantity),
                )
            )
        return tuple(instruments)

    def _call(self, method_name: str, *args: object, allow_closing: bool = False) -> Any:
        """Run one provider coroutine on its owning loop and fail closed on timeout.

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
            raise BrokerError("synchronous CQG adapter call from its event-loop thread")
        if (
            self._closed
            or (self._closing and not allow_closing)
            or (not self._connected and not allow_closing)
        ):
            raise BrokerError("CQG connection unavailable; outcome may be ambiguous")
        method = getattr(self._client, method_name, None)
        if not callable(method):
            raise BrokerError(f"CQG client does not support {method_name}")
        try:
            future = asyncio.run_coroutine_threadsafe(method(*args), self._loop)
            result = future.result(self._timeout)
        except concurrent.futures.TimeoutError as exc:
            with self._lock:
                self._connected = False
                self._reconciled = False
            raise BrokerError("CQG request timed out; reconcile before reuse") from exc
        except Exception as exc:
            raise BrokerError(f"CQG {method_name} failed: {exc}") from exc
        self._heartbeat = self._clock_ns()
        return result

    def submit(self, intent: OrderIntent) -> str:
        """Submit one exact-account market or limit order after reconciliation.

        Args:
            intent: Normalized order submission intent.

        Returns:
            Result value (str).
        """
        if intent.scope != self._scope:
            raise BrokerError("CQG intent account scope does not match configured account")
        instrument = self._instruments.get(intent.symbol)
        if instrument is None:
            raise BrokerError("CQG intent symbol is not configured")
        if intent.kind not in (OrderKind.MARKET, OrderKind.LIMIT):
            raise BrokerError("CQG adapter only supports market and limit orders")
        if intent.protective or intent.reduce_only:
            raise BrokerError("CQG adapter does not provide protective or reduce-only semantics")
        if type(intent.lots) is not int or intent.lots <= 0:
            raise BrokerError("CQG quantity must be a positive integer lot count")
        if intent.kind is OrderKind.MARKET and intent.limit_ticks is not None:
            raise BrokerError("CQG market order must not include a limit price")
        if intent.kind is OrderKind.LIMIT and type(intent.limit_ticks) is not int:
            raise BrokerError("CQG limit order requires an integral price tick")
        with self._lock:
            if not self._reconciled:
                raise BrokerError("CQG account must be reconciled before order submission")
        price = None if intent.limit_ticks is None else instrument.price_tick * intent.limit_ticks
        try:
            order_id = self._call(
                "submit_order",
                self._account_id,
                instrument.contract_id,
                intent.client_order_id,
                intent.side,
                intent.lots * instrument.contracts_per_lot,
                intent.kind,
                price,
            )
        except BrokerError:
            with self._lock:
                self._reconciled = False
            raise
        if not isinstance(order_id, str) or not order_id.strip():
            self.on_disconnect()
            raise BrokerError("CQG did not resolve an order identity for the request")
        return order_id

    def cancel(self, broker_order_id: str) -> None:
        """Cancel one exact account-scoped CQG order identity.

        Args:
            broker_order_id: Broker-assigned order identifier.
        """
        if not isinstance(broker_order_id, str) or not broker_order_id.strip():
            raise BrokerError("CQG cancel requires a nonempty provider order ID")
        self._call("cancel_order", self._account_id, broker_order_id)

    def on_disconnect(self) -> None:
        """Require a complete reconciliation after WebSocket loss."""
        with self._lock:
            self._connected = False
            self._reconciled = False

    def on_reconnect(self) -> None:
        """Restore transport availability but keep entry disabled until snapshot completion."""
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
        """Check that normalized events belong to the configured CQG account and contracts.

        Args:
            rows: Raw provider records to validate.
            row_type: Expected normalized record class.
            symbol_field: Attribute name holding the instrument symbol.
            account_scoped: Whether each record must match the configured account scope.

        Returns:
            Result value (list[Any]).
        """
        if not isinstance(rows, list) or any(not isinstance(row, row_type) for row in rows):
            raise BrokerError("CQG client returned malformed normalized event rows")
        for row in rows:
            if account_scoped and getattr(row, "scope", None) != self._scope:
                self.on_disconnect()
                raise BrokerError("CQG event account scope does not match configured account")
            if symbol_field and getattr(row, "symbol", None) not in self._instruments:
                self.on_disconnect()
                raise BrokerError("CQG event symbol is not configured")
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
                raise BrokerError("CQG quote is malformed")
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
                raise BrokerError("CQG order report is malformed")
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
                raise BrokerError("CQG execution is malformed")
            if isinstance(row, PositionSnapshot) and (
                type(row.net_lots) is not int
                or type(row.source_ns) is not int
                or row.source_ns < 0
                or type(row.receive_ns) is not int
                or row.receive_ns < 0
            ):
                self.on_disconnect()
                raise BrokerError("CQG position row is malformed")
        return rows

    def poll_quotes(self) -> list[MarketQuote]:
        """Return normalized market data for configured CQG contracts.

        Returns:
            Result value (list[MarketQuote]).
        """
        return self._validate_rows(
            self._call("poll_quotes"), MarketQuote, symbol_field=True, account_scoped=False
        )

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Return CQG order reports after exact-account validation.

        Returns:
            Result value (list[BrokerOrderReport]).
        """
        return self._validate_rows(
            self._call("poll_reports"), BrokerOrderReport, symbol_field=False
        )

    def poll_executions(self) -> list[Execution]:
        """Return account-scoped CQG fills after bounded duplicate suppression.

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
        """Return CQG position rows with exact account and symbol identity.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        rows = self._validate_rows(
            self._call("positions_snapshot", self._account_id), PositionSnapshot, symbol_field=True
        )
        if len({row.symbol for row in rows}) != len(rows):
            raise BrokerError("CQG position snapshot contains duplicate contracts")
        return rows

    def account(self) -> AccountSnapshot:
        """Return current account values for the exact CQG account ID.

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
            raise BrokerError("CQG account snapshot is malformed or out of scope")
        return row

    def reconciliation_snapshot(self, history_from_ns: int, as_of_ns: int) -> BrokerSnapshot:
        """Accept only complete order, execution, account, and position evidence.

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
            raise BrokerError("CQG reconciliation window is invalid")
        with self._lock:
            self._reconciled = False
        snapshot = self._call(
            "reconciliation_snapshot", self._account_id, history_from_ns, as_of_ns
        )
        if not isinstance(snapshot, BrokerSnapshot):
            raise BrokerError("CQG client returned a malformed reconciliation snapshot")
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
            raise BrokerError("CQG snapshot is incomplete or differs from requested scope/window")
        with self._lock:
            self._reconciled = True
        return snapshot

    def heartbeat_ns(self) -> int:
        """Return the local receive time of the latest CQG client message.

        Returns:
            Result value (int).
        """
        return self._heartbeat

    def close(self) -> None:
        """Close the CQG WebSocket client and permanently reject further operations."""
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


__all__ = ["CQGInstrument", "CQGWebAPIAdapter", "CQGWebAPIClient"]
