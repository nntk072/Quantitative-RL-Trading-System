"""Rithmic order-plant bridge for the broker-neutral live contract.

The provider client owns Rithmic login, plant subscriptions, protobuf decoding,
and callback registration. This module owns the synchronous runtime boundary,
account and contract checks, exact unit conversion, and reconnect fail-closed
behavior. Provider credentials and network connections are never created here.
"""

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


class RithmicClient(Protocol):
    """Normalized async binding for the Rithmic Order, PnL, and market-data plants."""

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
        """Submit one exact Rithmic account order and return its basket identifier.

        Args:
            account_id: Explicit account selected by the broker profile.
            client_order_id: Stable local idempotency key sent as Rithmic ``user_tag``.
            symbol: Exact Rithmic contract symbol.
            exchange: Explicit exchange used to resolve the Rithmic trade route.
            side: Buy or sell direction.
            quantity: Positive provider contract count.
            order_type: Supported market or limit order type.
            limit_price: Exact decimal price for a limit order, otherwise ``None``.

        Returns:
            Rithmic basket identifier. It is an acknowledgement, not evidence of a fill.
        """
        ...

    async def cancel_order(self, account_id: str, broker_order_id: str) -> None:
        """Request cancellation of one Rithmic basket.

        Args:
            account_id: Explicit account selected by the broker profile.
            broker_order_id: Rithmic basket identifier previously returned by submit.
        """
        ...

    async def positions_snapshot(self, account_id: str) -> list[PositionSnapshot]:
        """Return normalized positions for the exact account.

        Args:
            account_id: Explicit account selected by the broker profile.

        Returns:
            Current positions from the Rithmic PnL plant.
        """
        ...

    async def account_snapshot(self, account_id: str) -> AccountSnapshot:
        """Return normalized account values for the exact account.

        Args:
            account_id: Explicit account selected by the broker profile.

        Returns:
            Current balance and equity values.
        """
        ...

    async def reconciliation_snapshot(
        self, account_id: str, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Return provider-confirmed orders, executions, positions, and account coverage.

        Args:
            account_id: Explicit account selected by the broker profile.
            history_from_ns: Inclusive start of the required execution history.
            as_of_ns: Requested snapshot cutoff.

        Returns:
            Complete normalized evidence for the exact requested interval.
        """
        ...

    async def close(self) -> None:
        """Close provider plant sessions and stop callback delivery."""
        ...


@dataclass(frozen=True, slots=True)
class RithmicInstrument:
    """Bind one exact Rithmic contract to project tick and lot units."""

    symbol: str
    exchange: str
    price_tick: Decimal
    contracts_per_lot: int

    def __post_init__(self) -> None:
        """Reject ambiguous symbols, invalid ticks, and non-integral lot mappings."""
        if (
            not isinstance(self.symbol, str)
            or not self.symbol.strip()
            or not isinstance(self.exchange, str)
            or not self.exchange.strip()
        ):
            raise ValueError("Rithmic instrument requires an exact symbol and exchange")
        try:
            tick = Decimal(str(self.price_tick))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError("Rithmic instrument price tick must be a positive decimal") from exc
        if not tick.is_finite() or tick <= 0:
            raise ValueError("Rithmic instrument price tick must be a positive decimal")
        if type(self.contracts_per_lot) is not int or self.contracts_per_lot <= 0:
            raise ValueError("Rithmic contracts_per_lot must be a positive integer")
        object.__setattr__(self, "price_tick", tick)


class RithmicAdapter:
    """Implement the synchronous live broker contract over an injected Rithmic client.

    Entry submission remains disabled until a complete account snapshot has
    been accepted. Disconnects and ambiguous requests clear that readiness;
    callers must reconcile again before sending another order.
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
        client: RithmicClient,
        loop: asyncio.AbstractEventLoop,
        scope: BrokerScope,
        instruments: tuple[RithmicInstrument, ...],
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> None:
        """Bind an injected plant client to one account and exact contract set.

        Args:
            client: Provider-specific async binding with callbacks normalized to local types.
            loop: Running event loop that owns the provider client.
            scope: Exact account scope the adapter may represent.
            instruments: Immutable provider contracts with explicit unit conversions.
            timeout: Maximum seconds to wait for an async client operation.
            clock_ns: Local UTC nanosecond clock used for heartbeat receipt time.
            max_pending: Bounded queue and recent execution-dedupe size.

        Raises:
            ValueError: If account, instruments, timeout, or queue capacity are invalid.
        """
        if (
            not isinstance(scope, BrokerScope)
            or not isinstance(instruments, tuple)
            or not instruments
        ):
            raise ValueError("Rithmic adapter requires an account and configured instruments")
        if any(not isinstance(item, RithmicInstrument) for item in instruments):
            raise ValueError("Rithmic adapter instruments are malformed")
        if len({item.symbol for item in instruments}) != len(instruments):
            raise ValueError("Rithmic adapter symbols must be unique")
        if type(max_pending) is not int or max_pending <= 0:
            raise ValueError("Rithmic max_pending must be a positive integer")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("Rithmic timeout must be positive")
        self._client = client
        self.supports_quotes = bool(getattr(client, "supports_quotes", False))
        self.supported_order_kinds = frozenset(getattr(client, "supported_order_kinds", ()))
        self.supports_reconciliation = bool(getattr(client, "supports_reconciliation", False))
        self.supports_execution_finality = bool(
            getattr(client, "supports_execution_finality", False)
        )
        self._loop = loop
        self._scope = scope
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
        self._reports: deque[BrokerOrderReport] = deque()
        self._executions: deque[Execution] = deque()
        self._quotes: deque[MarketQuote] = deque()
        self._seen_executions: set[str] = set()
        self._execution_order: deque[str] = deque()
        order_listener = getattr(client, "add_order_listener", None)
        if bool(getattr(client, "supports_order_callbacks", False)) and callable(order_listener):
            order_listener(self.on_report)
        quote_listener = getattr(client, "add_quote_listener", None)
        if self.supports_quotes and callable(quote_listener):
            quote_listener(self.on_quote)
        execution_listener = getattr(client, "add_execution_listener", None)
        if bool(getattr(client, "supports_execution_callbacks", False)) and callable(
            execution_listener
        ):
            execution_listener(self.on_execution)

    @classmethod
    def from_profile(
        cls,
        client: RithmicClient,
        loop: asyncio.AbstractEventLoop,
        profile: BrokerProfile,
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> RithmicAdapter:
        """Bind a Rithmic client to the exact account and exchange routes in a profile.

        Args:
            client: Underlying provider transport or SDK client.
            loop: Asyncio event loop driving provider I/O.
            profile: Validated account and provider profile.
            timeout: Operation timeout in seconds.
            clock_ns: Callable returning current UTC time in nanoseconds.
            max_pending: Maximum number of buffered pending events.

        Returns:
            Result value (RithmicAdapter).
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
    def instruments_from_profile(profile: BrokerProfile) -> tuple[RithmicInstrument, ...]:
        """Build exact Rithmic units and exchange routes from a validated profile.

        Args:
            profile: Validated account and provider profile.

        Returns:
            Result value (tuple[RithmicInstrument, ...]).
        """
        if profile.provider_id != ProviderKind.RITHMIC:
            raise ValueError("Rithmic adapter requires a Rithmic broker profile")
        instruments: list[RithmicInstrument] = []
        for route in profile.instruments:
            quantity = route.provider_quantity_per_lot
            if route.provider_exchange is None or quantity != quantity.to_integral_value():
                raise ValueError("Rithmic profile route lacks exchange or integer contract units")
            instruments.append(
                RithmicInstrument(
                    route.provider_symbol,
                    route.provider_exchange,
                    route.price_tick,
                    int(quantity),
                )
            )
        return tuple(instruments)

    def _call(self, method_name: str, *args: object, allow_closing: bool = False) -> Any:
        """Run one provider coroutine on its owning loop and fail closed on ambiguity.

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
            raise BrokerError("synchronous Rithmic adapter call from its event-loop thread")
        if (
            self._closed
            or (self._closing and not allow_closing)
            or (not self._connected and not allow_closing)
        ):
            raise BrokerError("Rithmic connection unavailable; outcome may be ambiguous")
        method = getattr(self._client, method_name, None)
        if not callable(method):
            raise BrokerError(f"Rithmic client does not support {method_name}")
        try:
            future = asyncio.run_coroutine_threadsafe(method(*args), self._loop)
            result = future.result(self._timeout)
        except concurrent.futures.TimeoutError as exc:
            with self._lock:
                self._connected = False
                self._reconciled = False
            raise BrokerError("Rithmic request timed out; reconcile before reuse") from exc
        except Exception as exc:
            raise BrokerError(f"Rithmic {method_name} failed: {exc}") from exc
        self._heartbeat = self._clock_ns()
        return result

    def submit(self, intent: OrderIntent) -> str:
        """Submit one mapped market or limit order after complete reconciliation.

        Args:
            intent: Account-scoped runtime intent whose symbol is a provider contract.

        Returns:
            Rithmic basket identifier; acknowledgement does not prove a fill.

        Raises:
            BrokerError: If scope, instrument, order semantics, or transport is invalid.
        """
        if intent.scope != self._scope:
            raise BrokerError("Rithmic intent account scope does not match configured account")
        instrument = self._instruments.get(intent.symbol)
        if instrument is None:
            raise BrokerError("Rithmic intent symbol is not configured")
        if intent.kind not in (OrderKind.MARKET, OrderKind.LIMIT):
            raise BrokerError("Rithmic adapter only supports market and limit orders")
        if intent.kind is OrderKind.MARKET and intent.limit_ticks is not None:
            raise BrokerError("Rithmic market order must not include a limit price")
        if intent.kind is OrderKind.LIMIT and type(intent.limit_ticks) is not int:
            raise BrokerError("Rithmic limit order requires an integral price tick")
        if type(intent.lots) is not int or intent.lots <= 0:
            raise BrokerError("Rithmic order quantity must be a positive integer lot count")
        if intent.protective or intent.reduce_only:
            raise BrokerError(
                "Rithmic adapter does not provide protective or reduce-only semantics"
            )
        with self._lock:
            if not self._reconciled:
                raise BrokerError("Rithmic account must be reconciled before order submission")
        limit_price = (
            None if intent.limit_ticks is None else instrument.price_tick * intent.limit_ticks
        )
        try:
            broker_order_id = self._call(
                "submit_order",
                self._scope.account_id,
                intent.client_order_id,
                instrument.symbol,
                instrument.exchange,
                intent.side,
                intent.lots * instrument.contracts_per_lot,
                intent.kind,
                limit_price,
            )
        except BrokerError:
            with self._lock:
                self._reconciled = False
            raise
        if not isinstance(broker_order_id, str) or not broker_order_id.strip():
            with self._lock:
                self._connected = False
                self._reconciled = False
            raise BrokerError("Rithmic did not acknowledge a basket identifier")
        return broker_order_id

    def cancel(self, broker_order_id: str) -> None:
        """Request cancellation by exact Rithmic basket identifier.

        Args:
            broker_order_id: Nonempty broker identifier previously returned by submit.

        Raises:
            BrokerError: If the identifier is empty or the provider outcome is ambiguous.
        """
        if not isinstance(broker_order_id, str) or not broker_order_id.strip():
            raise BrokerError("Rithmic cancel requires a nonempty basket identifier")
        self._call("cancel_order", self._scope.account_id, broker_order_id)

    def on_disconnect(self) -> None:
        """Require full reconciliation after a Rithmic plant disconnect."""
        with self._lock:
            self._connected = False
            self._reconciled = False

    def on_reconnect(self) -> None:
        """Restore transport availability while keeping order entry disabled."""
        with self._lock:
            if not self._closing and not self._closed:
                self._connected = True
                self._reconciled = False

    def _enqueue(self, queue: deque[Any], record: Any) -> None:
        """Queue one validated callback and latch reconciliation on overflow.

        Args:
            queue: Value for ``queue`` (deque[Any]).
            record: Value for ``record`` (Any).
        """
        if len(queue) >= self._max_pending:
            self._connected = False
            self._reconciled = False
            raise BrokerError("Rithmic callback queue overflow; reconcile before reuse")
        queue.append(record)

    def on_report(self, report: BrokerOrderReport) -> None:
        """Queue one account-scoped normalized Rithmic order update.

        Args:
            report: Value for ``report`` (BrokerOrderReport).
        """
        if (
            not isinstance(report, BrokerOrderReport)
            or report.scope != self._scope
            or not isinstance(report.status, str)
            or not report.status.strip()
            or not isinstance(report.broker_order_id, str)
            or not report.broker_order_id.strip()
            or not isinstance(report.client_order_id, str)
            or not report.client_order_id.strip()
            or type(report.source_ns) is not int
            or report.source_ns < 0
            or type(report.receive_ns) is not int
            or report.receive_ns < 0
            or type(report.sequence) is not int
            or report.sequence < 0
            or type(report.epoch) is not int
            or report.epoch < 0
            or (
                report.filled_lots is not None
                and (type(report.filled_lots) is not int or report.filled_lots < 0)
            )
        ):
            self.on_disconnect()
            raise BrokerError("Rithmic order report is malformed or out of scope")
        with self._lock:
            self._heartbeat = report.receive_ns
            self._enqueue(self._reports, report)

    def on_execution(self, execution: Execution) -> None:
        """Queue a validated execution once by account-scoped Rithmic execution ID.

        Args:
            execution: Value for ``execution`` (Execution).
        """
        if (
            not isinstance(execution, Execution)
            or execution.scope != self._scope
            or execution.symbol not in self._instruments
            or not isinstance(execution.side, Side)
            or not isinstance(execution.broker_order_id, str)
            or not execution.broker_order_id.strip()
            or not isinstance(execution.execution_id, str)
            or not execution.execution_id.strip()
            or type(execution.lots) is not int
            or execution.lots <= 0
            or type(execution.price_ticks) is not int
            or type(execution.source_ns) is not int
            or execution.source_ns < 0
            or type(execution.receive_ns) is not int
            or execution.receive_ns < 0
            or type(execution.sequence) is not int
            or execution.sequence < 0
            or type(execution.epoch) is not int
            or execution.epoch < 0
        ):
            self.on_disconnect()
            raise BrokerError("Rithmic execution is malformed or out of scope")
        with self._lock:
            self._heartbeat = execution.receive_ns
            if execution.execution_id not in self._seen_executions:
                self._enqueue(self._executions, execution)
                self._seen_executions.add(execution.execution_id)
                self._execution_order.append(execution.execution_id)
                if len(self._execution_order) > self._max_pending:
                    self._seen_executions.remove(self._execution_order.popleft())

    def on_quote(self, quote: MarketQuote) -> None:
        """Queue a validated quote for one configured Rithmic contract.

        Args:
            quote: Value for ``quote`` (MarketQuote).
        """
        if (
            not isinstance(quote, MarketQuote)
            or quote.symbol not in self._instruments
            or type(quote.bid_ticks) is not int
            or type(quote.ask_ticks) is not int
            or quote.bid_ticks > quote.ask_ticks
            or type(quote.source_ns) is not int
            or quote.source_ns < 0
            or type(quote.receive_ns) is not int
            or quote.receive_ns < 0
            or type(quote.sequence) is not int
            or quote.sequence < 0
        ):
            self.on_disconnect()
            raise BrokerError("Rithmic quote is malformed or outside configured instruments")
        with self._lock:
            self._heartbeat = quote.receive_ns
            self._enqueue(self._quotes, quote)

    def _drain(self, queue: deque[Any]) -> list[Any]:
        """Return queued callbacks in receive order.

        Args:
            queue: Value for ``queue`` (deque[Any]).

        Returns:
            Result value (list[Any]).
        """
        with self._lock:
            rows = list(queue)
            queue.clear()
            return rows

    def poll_quotes(self) -> list[MarketQuote]:
        """Return and clear quotes received since the last poll.

        Returns:
            Result value (list[MarketQuote]).
        """
        return self._drain(self._quotes)

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Return and clear order reports received since the last poll.

        Returns:
            Result value (list[BrokerOrderReport]).
        """
        return self._drain(self._reports)

    def poll_executions(self) -> list[Execution]:
        """Return and clear deduplicated fills received since the last poll.

        Returns:
            Result value (list[Execution]).
        """
        return self._drain(self._executions)

    def positions(self) -> list[PositionSnapshot]:
        """Return a validated complete position snapshot for the configured account.

        Returns:
            Result value (list[PositionSnapshot]).
        """
        rows = self._call("positions_snapshot", self._scope.account_id)
        if not isinstance(rows, list) or any(
            not isinstance(row, PositionSnapshot)
            or row.scope != self._scope
            or row.symbol not in self._instruments
            or type(row.net_lots) is not int
            or type(row.source_ns) is not int
            or row.source_ns < 0
            or type(row.receive_ns) is not int
            or row.receive_ns < 0
            for row in rows
        ):
            raise BrokerError("Rithmic position snapshot is malformed or out of scope")
        if len({row.symbol for row in rows}) != len(rows):
            raise BrokerError("Rithmic position snapshot contains duplicate contracts")
        return rows

    def account(self) -> AccountSnapshot:
        """Return validated account values for the configured Rithmic account.

        Returns:
            Result value (AccountSnapshot).
        """
        row = self._call("account_snapshot", self._scope.account_id)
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
            raise BrokerError("Rithmic account snapshot is malformed or out of scope")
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
            raise BrokerError("Rithmic reconciliation window is invalid")
        with self._lock:
            self._reconciled = False
        snapshot = self._call(
            "reconciliation_snapshot", self._scope.account_id, history_from_ns, as_of_ns
        )
        if not isinstance(snapshot, BrokerSnapshot):
            raise BrokerError("Rithmic client returned a malformed reconciliation snapshot")
        errors = snapshot.coverage_errors(self._scope, history_from_ns)
        if (
            snapshot.history_from_ns != history_from_ns
            or snapshot.as_of_ns != as_of_ns
            or snapshot.execution_final_through_ns is None
            or snapshot.execution_final_through_ns < as_of_ns
            or errors
        ):
            raise BrokerError(
                "Rithmic snapshot is incomplete or differs from requested scope/window"
            )
        if any(row.symbol not in self._instruments for row in snapshot.positions) or any(
            row.symbol not in self._instruments for row in snapshot.executions
        ):
            raise BrokerError("Rithmic snapshot contains an unconfigured contract")
        with self._lock:
            self._reconciled = True
        return snapshot

    def heartbeat_ns(self) -> int:
        """Return the local receive time of the most recent Rithmic message.

        Returns:
            Result value (int).
        """
        with self._lock:
            return self._heartbeat

    def close(self) -> None:
        """Close the provider client and permanently reject further operations."""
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


__all__ = ["RithmicAdapter", "RithmicClient", "RithmicInstrument"]
