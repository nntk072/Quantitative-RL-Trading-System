"""Broker contract adapter around an injected, loop-owned IBKR client.

The upstream ``ib_async`` API is deliberately isolated behind ``IbkrClient``:
this module never imports it or constructs a connection. A concrete binding
must translate verified vendor callbacks into the normalized event methods.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation
from typing import Any, Protocol, cast

from live.contract.broker import BrokerError
from live.contract.provider import BrokerProfile, ProviderKind
from live.contract.reconcile import BrokerSnapshot, SnapshotPart
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    Execution,
    MarketQuote,
    OrderIntent,
    OrderKind,
    PositionSnapshot,
)


class IbkrClient(Protocol):
    """Minimal normalized client API; methods execute on its event loop."""

    async def submit_intent(self, intent: OrderIntent) -> str:
        """Submit an intent and return its broker order identifier.

        Args:
            intent: Broker-neutral order intent to submit.

        Returns:
            Broker-assigned order identifier; this acknowledgement is not a fill.
        """
        ...

    async def cancel_order(self, broker_order_id: str) -> None:
        """Request cancellation of a broker order.

        Args:
            broker_order_id: Broker-assigned identifier of the order to cancel.
        """
        ...

    async def positions_snapshot(self) -> list[PositionSnapshot]:
        """Return the client's current normalized positions.

        Returns:
            Current positions as normalized snapshots.
        """
        ...

    async def account_snapshot(self) -> AccountSnapshot:
        """Return the client's current normalized account snapshot.

        Returns:
            Current account values as a normalized snapshot.
        """
        ...

    async def reconciliation_snapshot(
        self, scope: BrokerScope, history_from_ns: int, as_of_ns: int
    ) -> BrokerSnapshot:
        """Return one normalized, explicitly complete reconciliation snapshot.

        Implementations must obtain and normalize the requested evidence from the
        provider. They must not fill missing components with cached or inferred rows.

        Args:
            scope: Exact broker and account scope for the snapshot.
            history_from_ns: Inclusive start of the requested history window in UTC nanoseconds.
            as_of_ns: Snapshot cutoff time in UTC nanoseconds.

        Returns:
            Complete normalized account, position, order, and execution evidence for the scope.
        """
        ...

    async def close(self) -> None:
        """Close the client transport and release its resources."""
        ...


@dataclass(frozen=True, slots=True)
class IbkrMapping:
    """Explicit integer conversion parameters for one contract/account."""

    scope: BrokerScope
    price_tick: float | Decimal
    symbol: str
    lot_size: int = 1
    provider_contract_id: int | None = None
    provider_exchange: str | None = None
    provider_quantity_step: Decimal | None = None
    provider_min_quantity: Decimal | None = None

    def __post_init__(self) -> None:
        """Reject mappings without a usable instrument symbol."""
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("IBKR mapping requires a nonempty configured symbol")
        if (self.provider_contract_id is None) != (self.provider_exchange is None):
            raise ValueError("IBKR mapping requires both exact contract ID and exchange")
        if self.provider_contract_id is not None and (
            type(self.provider_contract_id) is not int or self.provider_contract_id <= 0
        ):
            raise ValueError("IBKR mapping contract ID must be a positive integer")
        if self.provider_exchange is not None and (
            not self.provider_exchange.strip()
            or self.provider_exchange != self.provider_exchange.strip()
        ):
            raise ValueError("IBKR mapping exchange must be canonical nonempty text")
        for field in ("provider_quantity_step", "provider_min_quantity"):
            raw_value = getattr(self, field)
            if raw_value is None:
                continue
            try:
                value = Decimal(str(raw_value))
            except (DecimalException, TypeError, ValueError) as err:
                raise ValueError(f"IBKR mapping {field} must be a positive decimal") from err
            if not value.is_finite() or value <= 0:
                raise ValueError(f"IBKR mapping {field} must be a positive decimal")
            object.__setattr__(self, field, value)

    def price_to_ticks(self, price: float | Decimal) -> int:
        """Convert a positive price to exact configured ticks.

        Args:
            price: Price in the instrument's quote currency.

        Returns:
            Integer count of ``price_tick`` units.

        Raises:
            BrokerError: If the price or tick is invalid, nonpositive, or not integral in ticks.
        """
        try:
            tick, value = Decimal(str(self.price_tick)), Decimal(str(price))
            if not tick.is_finite() or tick <= 0 or not value.is_finite() or value <= 0:
                raise InvalidOperation
            ticks = value / tick
            integral = ticks.to_integral_value()
            if ticks != integral or abs(integral) > sys.maxsize:
                raise InvalidOperation
            return int(integral)
        except (DecimalException, TypeError, ValueError, OverflowError) as err:
            raise BrokerError("IBKR price is invalid or not an integral configured tick") from err

    def quantity_to_lots(self, quantity: float | Decimal) -> int:
        """Convert a positive contract quantity to exact configured lots.

        Args:
            quantity: Quantity in underlying contracts.

        Returns:
            Integer count of ``lot_size`` units.

        Raises:
            BrokerError: If the lot size or quantity is invalid or not an integral number of lots.
        """
        if (
            isinstance(self.lot_size, bool)
            or not isinstance(self.lot_size, int)
            or self.lot_size <= 0
        ):
            raise BrokerError("configured IBKR lot size must be a positive integer")
        try:
            value = Decimal(str(quantity))
            if not value.is_finite() or value <= 0:
                raise InvalidOperation
            lots = value / self.lot_size
            integral = lots.to_integral_value()
            if lots != integral or abs(integral) > sys.maxsize:
                raise InvalidOperation
            return int(integral)
        except (DecimalException, TypeError, ValueError, OverflowError) as err:
            raise BrokerError("IBKR quantity is invalid or not an integral configured lot") from err


class IbkrAdapter:
    """Synchronous BrokerAdapter facade for a client owned by a running loop.

    Calls from application threads are submitted to the loop and awaited there;
    callback handlers only enqueue immutable normalized records and never wait.
    Entry submission remains disabled until exact complete reconciliation succeeds.
    Disconnect and ambiguous requests clear that readiness.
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
        client: IbkrClient,
        loop: asyncio.AbstractEventLoop,
        mapping: IbkrMapping | tuple[IbkrMapping, ...],
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> None:
        """Bind a synchronous facade to a client owned by an active event loop.

        Args:
            client: Normalized async client whose methods run on ``loop``.
            loop: Running event loop that owns the client.
            mapping: One mapping or an immutable set of mappings for one account.
            timeout: Maximum seconds to wait for a client operation.
            clock_ns: Injected nanosecond clock callable.
            max_pending: Maximum records retained in each callback queue and dedupe window.

        Raises:
            ValueError: If ``max_pending`` is not positive.
        """
        mappings = (mapping,) if isinstance(mapping, IbkrMapping) else mapping
        if (
            not isinstance(mappings, tuple)
            or not mappings
            or any(not isinstance(item, IbkrMapping) for item in mappings)
        ):
            raise ValueError("IBKR adapter requires one or more validated instrument mappings")
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        scope = mappings[0].scope
        if any(item.scope != scope for item in mappings):
            raise ValueError("IBKR instrument mappings must belong to one account scope")
        if len({item.symbol for item in mappings}) != len(mappings):
            raise ValueError("IBKR instrument symbols must be unique")
        self._client, self._loop, self.mapping = client, loop, mappings[0]
        self._mappings = {item.symbol: item for item in mappings}
        self._timeout, self._clock_ns = timeout, clock_ns
        self._max_pending = max_pending
        self._lock = threading.Lock()
        self._connected = True
        self._reconciled = False
        self._closed = False
        self._closing = False
        self._heartbeat = 0
        self._reports: deque[BrokerOrderReport] = deque()
        self._executions: deque[Execution] = deque()
        self._quotes: deque[MarketQuote] = deque()
        self._seen_exec: set[tuple[str, str, str]] = set()
        self._exec_order: deque[tuple[str, str, str]] = deque()
        for capability in (
            "supports_quotes",
            "supports_reconciliation",
            "supports_execution_finality",
            "supports_reduce_only",
            "supports_protection",
            "supports_partial_fill_protection",
        ):
            value = getattr(client, capability, False)
            setattr(self, capability, value if type(value) is bool else False)
        bind_events = getattr(client, "set_event_handlers", None)
        if callable(bind_events):
            bind_events(
                on_quote=self.on_quote,
                on_report=self.on_report,
                on_execution=self.on_execution,
                on_disconnect=self.on_disconnect,
            )

    @classmethod
    def from_profile(
        cls,
        client: IbkrClient,
        loop: asyncio.AbstractEventLoop,
        profile: BrokerProfile,
        *,
        timeout: float = 10.0,
        clock_ns: Callable[[], int] = time.time_ns,
        max_pending: int = 4096,
    ) -> IbkrAdapter:
        """Bind an IBKR client to every exact account route in a profile.

        Args:
            client: Underlying provider transport or SDK client.
            loop: Asyncio event loop driving provider I/O.
            profile: Validated account and provider profile.
            timeout: Operation timeout in seconds.
            clock_ns: Callable returning current UTC time in nanoseconds.
            max_pending: Maximum number of buffered pending events.

        Returns:
            Result value (IbkrAdapter).
        """
        return cls(
            client,
            loop,
            cls.mappings_from_profile(profile),
            timeout=timeout,
            clock_ns=clock_ns,
            max_pending=max_pending,
        )

    @staticmethod
    def mappings_from_profile(profile: BrokerProfile) -> tuple[IbkrMapping, ...]:
        """Build exact provider-symbol and unit mappings from a validated profile.

        Args:
            profile: Validated IBKR account and instrument profile.

        Returns:
            Immutable account-scoped mapping for every configured instrument.

        Raises:
            ValueError: If the provider or lot conversion is incompatible.
        """
        if profile.provider_id != ProviderKind.IBKR:
            raise ValueError("IBKR adapter requires an IBKR broker profile")
        mappings: list[IbkrMapping] = []
        for route in profile.instruments:
            quantity = route.provider_quantity_per_lot
            if quantity != quantity.to_integral_value():
                raise ValueError("IBKR profile route requires an integer provider quantity per lot")
            if route.provider_contract_id is None or route.provider_exchange is None:
                raise ValueError("IBKR profile route requires an exact exchange and contract ID")
            mappings.append(
                IbkrMapping(
                    profile.scope,
                    route.price_tick,
                    route.provider_symbol,
                    int(quantity),
                    route.provider_contract_id,
                    route.provider_exchange,
                    route.provider_quantity_step,
                    route.provider_min_quantity,
                )
            )
        return tuple(mappings)

    def _call(self, awaitable: Any, *, allow_closing: bool = False) -> Any:
        """Run one client coroutine on its owning loop and wait up to the timeout.

        Args:
            awaitable: Client coroutine to submit to the loop.
            allow_closing: Permit the close operation while shutdown is latched.

        Returns:
            The coroutine's result.

        Raises:
            BrokerError: If called on the loop thread, transport is unavailable, or outcome is
                failed or ambiguous, including timeout.
        """
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._loop:
            awaitable.close()
            raise BrokerError("synchronous adapter call from IBKR event-loop thread")
        if (
            self._closed
            or (self._closing and not allow_closing)
            or (not self._connected and not allow_closing)
        ):
            awaitable.close()
            raise BrokerError("IBKR connection unavailable; outcome may be ambiguous")
        try:
            return asyncio.run_coroutine_threadsafe(awaitable, self._loop).result(self._timeout)
        except (concurrent.futures.TimeoutError, Exception) as exc:
            raise BrokerError(f"IBKR operation failed or is ambiguous: {exc}") from exc

    def submit(self, intent: OrderIntent) -> str:
        """Submit an intent after enforcing its configured account and instrument.

        Args:
            intent: Broker-neutral order intent.

        Returns:
            Broker-assigned order identifier; this acknowledgement does not imply a fill.

        Raises:
            BrokerError: If scope or symbol differs, transport fails, or no identifier is returned.
        """
        if intent.scope != self.mapping.scope:
            raise BrokerError("intent broker scope does not match configured IBKR account")
        if intent.symbol not in self._mappings:
            raise BrokerError("intent symbol does not match a configured IBKR instrument")
        with self._lock:
            if not self._reconciled:
                raise BrokerError("IBKR account must be reconciled before order submission")
        try:
            order_id = self._call(self._client.submit_intent(intent))
        except BrokerError:
            with self._lock:
                self._reconciled = False
            raise
        if not isinstance(order_id, str) or not order_id.strip():
            with self._lock:
                self._connected = False
                self._reconciled = False
            raise BrokerError("IBKR did not acknowledge a valid order identifier")
        return order_id  # acknowledgement is not evidence of a fill

    def cancel(self, broker_order_id: str) -> None:
        """Request cancellation of a broker order.

        Args:
            broker_order_id: Broker-assigned order identifier.

        Raises:
            BrokerError: If the client operation fails or its outcome is ambiguous.
        """
        self._call(self._client.cancel_order(broker_order_id))

    def on_disconnect(self) -> None:
        """Latch the adapter disconnected so transport operations fail closed."""
        with self._lock:
            self._connected = False
            self._reconciled = False

    def on_reconnect(self) -> None:
        """Restore connectivity unless shutdown has already started."""
        with self._lock:
            if not self._closing and not self._closed:
                self._connected = True
                self._reconciled = False

    def _enqueue(self, queue: deque[Any], item: Any) -> None:
        """Append a callback record or fail closed when its queue is full.

        Args:
            queue: Bounded-by-policy callback queue to receive the record.
            item: Normalized immutable record supplied by the callback binding.

        Raises:
            BrokerError: If the queue is at capacity; reconciliation is then required.
        """
        if len(queue) >= self._max_pending:
            self._connected = False
            self._reconciled = False
            raise BrokerError("IBKR callback queue overflow; reconciliation required")
        queue.append(item)

    def on_report(self, report: BrokerOrderReport) -> None:
        """Record an order report callback after validating its account scope.

        Args:
            report: Normalized broker report with its local receive timestamp.

        Raises:
            BrokerError: If scope mismatches or the report queue overflows.
        """
        with self._lock:
            if report.scope != self.mapping.scope:
                self._connected = False
                self._reconciled = False
                raise BrokerError("IBKR report scope does not match configured account")
            self._heartbeat = report.receive_ns
            self._enqueue(self._reports, report)

    def on_execution(self, execution: Execution) -> None:
        """Record a scoped execution once within the bounded recent dedupe window.

        Args:
            execution: Normalized execution callback, including its local receive timestamp.

        Raises:
            BrokerError: If account or symbol attribution is unsafe, or the queue overflows.
        """
        key = (execution.scope.venue, execution.scope.account_id, execution.execution_id)
        with self._lock:
            if execution.scope != self.mapping.scope:
                self._connected = False
                self._reconciled = False
                raise BrokerError("IBKR execution scope does not match configured account")
            if execution.symbol is None:
                self._connected = False
                self._reconciled = False
                raise BrokerError("IBKR execution has no symbol for safe contract attribution")
            if execution.symbol not in self._mappings:
                self._connected = False
                self._reconciled = False
                raise BrokerError("IBKR execution symbol does not match configured instruments")
            self._heartbeat = execution.receive_ns
            if key not in self._seen_exec:
                self._enqueue(self._executions, execution)
                self._seen_exec.add(key)
                self._exec_order.append(key)
                if len(self._exec_order) > self._max_pending:
                    self._seen_exec.remove(self._exec_order.popleft())

    def on_quote(self, quote: MarketQuote) -> None:
        """Record a quote callback after checking its configured instrument.

        Args:
            quote: Normalized quote with its local receive timestamp.

        Raises:
            BrokerError: If the symbol mismatches or the quote queue overflows.
        """
        with self._lock:
            if quote.symbol not in self._mappings:
                self._connected = False
                self._reconciled = False
                raise BrokerError("IBKR quote symbol does not match configured instruments")
            self._heartbeat = quote.receive_ns
            self._enqueue(self._quotes, quote)

    def _drain(self, queue: deque[Any]) -> list[Any]:
        """Atomically remove and return all currently queued callback records.

        Args:
            queue: Callback queue to drain.

        Returns:
            Records in callback arrival order.
        """
        with self._lock:
            items = list(queue)
            queue.clear()
            return items

    def poll_quotes(self) -> list[MarketQuote]:
        """Drain quotes received since the previous poll in arrival order.

        Returns:
            Queued normalized quotes, oldest callback first.
        """
        return self._drain(self._quotes)

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Drain order reports received since the previous poll in arrival order.

        Returns:
            Queued normalized reports, oldest callback first.
        """
        return self._drain(self._reports)

    def poll_executions(self) -> list[Execution]:
        """Drain deduplicated executions received since the previous poll.

        Returns:
            Queued normalized executions in callback arrival order.
        """
        return self._drain(self._executions)

    def positions(self) -> list[PositionSnapshot]:
        """Fetch positions and verify every result belongs to the configured account.

        Returns:
            Current normalized position snapshots.

        Raises:
            BrokerError: If transport fails or any position has a mismatched scope.
        """
        result = cast(list[PositionSnapshot], self._call(self._client.positions_snapshot()))
        if any(position.scope != self.mapping.scope for position in result):
            self.on_disconnect()
            raise BrokerError("IBKR position scope does not match configured account")
        return result

    def account(self) -> AccountSnapshot:
        """Fetch the account snapshot and verify its configured account scope.

        Returns:
            Current normalized account snapshot.

        Raises:
            BrokerError: If transport fails or the snapshot has a mismatched scope.
        """
        result = cast(AccountSnapshot, self._call(self._client.account_snapshot()))
        if result.scope != self.mapping.scope:
            self.on_disconnect()
            raise BrokerError("IBKR account scope does not match configured account")
        return result

    def reconciliation_snapshot(self, history_from_ns: int, as_of_ns: int) -> BrokerSnapshot:
        """Request and validate one complete snapshot for the configured account.

        The injected client must explicitly implement ``reconciliation_snapshot``.
        This method validates its normalized response with the shared reconciliation
        coverage contract and requires execution history final through ``as_of_ns``.

        Args:
            history_from_ns: Inclusive beginning of the required execution history.
            as_of_ns: Requested snapshot time and inclusive history end.

        Returns:
            Validated account-scoped broker snapshot.

        Raises:
            BrokerError: If the client lacks the capability or returns incomplete,
                mismatched, malformed, or non-final evidence.
        """
        if (
            type(history_from_ns) is not int
            or type(as_of_ns) is not int
            or history_from_ns < 0
            or as_of_ns < history_from_ns
        ):
            raise BrokerError("IBKR snapshot window is invalid")
        with self._lock:
            self._reconciled = False
        request = getattr(self._client, "reconciliation_snapshot", None)
        if not callable(request):
            raise BrokerError("IBKR client does not support reconciliation snapshots")
        try:
            awaitable = request(self.mapping.scope, history_from_ns, as_of_ns)
        except Exception as exc:
            raise BrokerError("IBKR client could not request a reconciliation snapshot") from exc
        snapshot = self._call(awaitable)
        if not isinstance(snapshot, BrokerSnapshot):
            raise BrokerError("IBKR client returned a malformed reconciliation snapshot")
        if (
            type(snapshot.history_from_ns) is not int
            or type(snapshot.as_of_ns) is not int
            or snapshot.scope != self.mapping.scope
            or snapshot.history_from_ns != history_from_ns
            or snapshot.as_of_ns != as_of_ns
        ):
            raise BrokerError("IBKR snapshot scope or requested window does not match")
        if not isinstance(snapshot.request_id, str) or not snapshot.request_id.strip():
            raise BrokerError("IBKR snapshot request identifier is invalid")
        if not isinstance(snapshot.complete, frozenset) or any(
            not isinstance(part, SnapshotPart) for part in snapshot.complete
        ):
            raise BrokerError("IBKR snapshot completion markers are malformed")
        if (
            type(snapshot.execution_final_through_ns) is not int
            or snapshot.execution_final_through_ns < as_of_ns
        ):
            raise BrokerError("IBKR snapshot execution history is not final through as-of time")
        if (
            not isinstance(snapshot.positions, tuple)
            or not isinstance(snapshot.open_orders, tuple)
            or not isinstance(snapshot.completed_orders, tuple)
            or not isinstance(snapshot.executions, tuple)
            or not isinstance(snapshot.account, AccountSnapshot)
            or any(not isinstance(row, PositionSnapshot) for row in snapshot.positions)
            or any(not isinstance(row, BrokerOrderReport) for row in snapshot.open_orders)
            or any(not isinstance(row, BrokerOrderReport) for row in snapshot.completed_orders)
            or any(not isinstance(row, Execution) for row in snapshot.executions)
        ):
            raise BrokerError("IBKR snapshot contains malformed row types")
        try:
            coverage_errors = snapshot.coverage_errors(self.mapping.scope, history_from_ns)
        except Exception as exc:
            raise BrokerError("IBKR snapshot rows are malformed") from exc
        if coverage_errors:
            raise BrokerError(
                "IBKR snapshot is incomplete or invalid: " + ",".join(coverage_errors)
            )
        if any(position.symbol not in self._mappings for position in snapshot.positions) or any(
            execution.symbol not in self._mappings for execution in snapshot.executions
        ):
            raise BrokerError("IBKR snapshot contains an unconfigured instrument")
        with self._lock:
            self._reconciled = True
        return snapshot

    def heartbeat_ns(self) -> int:
        """Return the receive timestamp of the most recent accepted callback.

        Returns:
            Nanoseconds from the callback record's local receive clock, or zero before callbacks.
        """
        with self._lock:
            return self._heartbeat

    def close(self) -> None:
        """Latch shutdown and close the injected client on its owning event loop.

        Repeated calls after closing starts are no-ops. A timeout or client failure is surfaced as
        ``BrokerError`` while the adapter remains closed to further transport operations.

        Raises:
            BrokerError: If the client close operation fails or does not complete before timeout.
        """
        with self._lock:
            if self._closed or self._closing:
                return
            self._closing = True
            self._connected = False
        try:
            self._call(self._client.close(), allow_closing=True)
        finally:
            with self._lock:
                self._closed = True
