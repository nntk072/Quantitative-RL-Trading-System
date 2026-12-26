"""Injected MetaTrader terminal adapter for the broker-neutral live contract.

Vendor objects stay inside this module; tests supply a fake API and never load
or initialize the MetaTrader5 package.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from live.contract.broker import BrokerError
from live.contract.provider import BrokerProfile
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
    Side,
)


class TerminalApi(Protocol):
    """Minimal injected subset of the MetaTrader5 Python API."""

    def account_info(self) -> Any:
        """Read terminal account identity and balances.

        Returns:
            Provider account object, or its API error value.
        """
        ...

    def symbol_info(self, symbol: str) -> Any:
        """Read exact terminal metadata for one provider symbol.

        Args:
            symbol: Provider-side instrument identifier.

        Returns:
            Provider symbol metadata, or its API error value.
        """
        ...

    def symbol_info_tick(self, symbol: str) -> Any:
        """Read the latest terminal quote for one provider symbol.

        Args:
            symbol: Provider-side instrument identifier.

        Returns:
            Provider quote object, or its API error value.
        """
        ...

    def positions_get(self, **kwargs: Any) -> Any:
        """Read current positions.

        Args:
            **kwargs: Provider filters supported by the injected terminal client.

        Returns:
            Current provider position rows, or its API error value.
        """
        ...

    def orders_get(self, **kwargs: Any) -> Any:
        """Read current active orders.

        Args:
            **kwargs: Provider filters supported by the injected terminal client.

        Returns:
            Active provider order rows, or its API error value.
        """
        ...

    def history_orders_get(self, start: Any, end: Any) -> Any:
        """Read order history in a provider time range.

        Args:
            start: Inclusive or provider-defined start timestamp.
            end: Provider-defined end timestamp.

        Returns:
            Historical order rows, or its API error value.
        """
        ...

    def history_deals_get(self, start: Any, end: Any) -> Any:
        """Read execution history in a provider time range.

        Args:
            start: Inclusive or provider-defined start timestamp.
            end: Provider-defined end timestamp.

        Returns:
            Historical deal rows, or its API error value.
        """
        ...

    def order_send(self, request: dict[str, Any]) -> Any:
        """Send one trade request.

        Args:
            request: Provider-native request fields assembled by the adapter.

        Returns:
            Provider result including a retcode and, when accepted, ticket identity.
        """
        ...

    def order_check(self, request: dict[str, Any]) -> Any:
        """Check one request against current terminal constraints.

        Args:
            request: Provider-native order request to validate.

        Returns:
            Provider validation result.
        """
        ...

    def shutdown(self) -> Any:
        """Disconnect the terminal API session.

        Returns:
            Provider result from the shutdown operation.
        """
        ...


@dataclass(frozen=True, slots=True)
class InstrumentMapping:
    """Explicit broker symbol and price/volume units for one neutral symbol."""

    symbol: str
    tick_size: Decimal
    quantity_per_lot: Decimal
    volume_step: Decimal
    min_volume: Decimal

    def __post_init__(self) -> None:
        """Normalize each configured unit and reject nonpositive values."""
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("invalid MT5 instrument mapping")
        for field in ("tick_size", "quantity_per_lot", "volume_step", "min_volume"):
            try:
                value = Decimal(str(getattr(self, field)))
            except (InvalidOperation, ValueError) as exc:
                raise ValueError("invalid MT5 instrument mapping") from exc
            if not value.is_finite() or value <= 0:
                raise ValueError("invalid MT5 instrument mapping")
            object.__setattr__(self, field, value)


class Mt5BrokerAdapter:
    """Implement BrokerAdapter using only the injected terminal API."""

    venue = "mt5_terminal"
    supported_order_kinds = frozenset({OrderKind.MARKET, OrderKind.LIMIT})
    supports_quotes = True
    supports_reconciliation = False
    supports_execution_finality = False
    supports_reduce_only = False
    supports_protection = False
    supports_partial_fill_protection = False

    def __init__(
        self,
        api: TerminalApi,
        *,
        account_id: str,
        server: str,
        mappings: dict[str, InstrumentMapping],
        timeout_seconds: float = 5.0,
    ) -> None:
        """Bind an injected terminal API to an exact account and symbol map.

        Args:
            api: Terminal client implementation; no vendor package is imported here.
            account_id: Expected terminal login identifier.
            server: Expected terminal server name.
            mappings: Provider symbol and exact price/volume units by runtime symbol.
            timeout_seconds: Positive configured timeout bound for the client integration.

        Raises:
            ValueError: If account, server, or timeout configuration is invalid.
        """
        if not account_id.strip() or not server.strip() or timeout_seconds <= 0:
            raise ValueError("MT5 account, server and timeout are required")
        self._api = api
        self._account_id = account_id
        self._server = server
        self._mappings = dict(mappings)
        self._timeout_seconds = timeout_seconds
        self._scope = BrokerScope(self.venue, account_id)
        self._clients: dict[str, str] = {}
        self._tickets: dict[str, str] = {}
        self._last_heartbeat = 0
        self._sequence = 0
        self._connected = True
        self._execution_buffer: list[Execution] = []
        self._executions_by_id: dict[str, Execution] = {}
        self._filled_by_order: dict[str, int] = {}

    @classmethod
    def from_profile(
        cls, api: TerminalApi, profile: BrokerProfile, *, timeout_seconds: float = 5.0
    ) -> Mt5BrokerAdapter:
        """Build mappings directly from an existing broker profile's routes.

        Args:
            api: Injected terminal API implementation.
            profile: Validated provider profile selected by the caller.
            timeout_seconds: Positive configured timeout bound for the client integration.

        Returns:
            Adapter bound to the profile's account, server, and instrument routes.

        Raises:
            ValueError: If the provider identity or profile route is incompatible.
        """
        if profile.provider_id != cls.venue:
            raise ValueError("broker profile provider does not match MT5 terminal")
        mappings = {}
        for route in profile.instruments:
            if route.provider_quantity_step is None or route.provider_min_quantity is None:
                raise ValueError("MT5 profile requires explicit quantity step and minimum")
            mappings[route.symbol] = InstrumentMapping(
                route.provider_symbol,
                route.price_tick,
                route.provider_quantity_per_lot,
                route.provider_quantity_step,
                route.provider_min_quantity,
            )
        return cls(
            api,
            account_id=profile.scope.account_id,
            server=profile.routing_realm,
            mappings=mappings,
            timeout_seconds=timeout_seconds,
        )

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Call one injected terminal method and convert failures to broker errors.

        Args:
            name: Terminal API method name.
            *args: Positional arguments passed to that method.
            **kwargs: Keyword arguments passed to that method.

        Returns:
            Nonempty provider response.
        """
        if not self._connected:
            raise BrokerError("MT5 adapter is disconnected")
        try:
            value = getattr(self._api, name)(*args, **kwargs)
        except Exception as exc:
            raise BrokerError(f"MT5 {name} failed") from exc
        if value is None or value is False:
            raise BrokerError(f"MT5 {name} returned no data")
        self._last_heartbeat = time.time_ns()
        return value

    def _mapping(self, symbol: str) -> InstrumentMapping:
        """Return the configured provider route for one neutral symbol.

        Args:
            symbol: Canonical runtime instrument name.

        Returns:
            Exact provider symbol and unit mapping.
        """
        try:
            return self._mappings[symbol]
        except KeyError as exc:
            raise BrokerError("unmapped MT5 instrument") from exc

    @staticmethod
    def _ns(value: Any) -> int:
        """Convert a nonnegative provider timestamp in seconds to nanoseconds.

        Args:
            value: Provider timestamp as an integer or floating-point seconds value.

        Returns:
            Timestamp converted to integer nanoseconds.
        """
        if type(value) not in (int, float) or value < 0:
            raise BrokerError("invalid MT5 timestamp")
        return int(value * 1_000_000_000)

    def _scope_check(self) -> Any:
        """Verify the terminal login and server match the immutable adapter scope.

        Returns:
            Provider account object verified against the configured scope.
        """
        account = self._call("account_info")
        if (
            str(getattr(account, "login", "")) != self._account_id
            or getattr(account, "server", None) != self._server
        ):
            raise BrokerError("MT5 account or server mismatch")
        return account

    def submit(self, intent: OrderIntent) -> str:
        """Submit one scoped order after account, symbol, and volume checks.

        Args:
            intent: Runtime order intent admitted by shared risk controls.

        Returns:
            Terminal order ticket as a string.

        Raises:
            BrokerError: If account identity, mapping, request validation, or acknowledgement fails.
        """
        if intent.scope != self._scope or intent.protective or intent.reduce_only:
            raise BrokerError("MT5 scope or unsupported order semantics")
        existing = self._clients.get(intent.client_order_id)
        if existing is not None:
            return existing
        mapping = self._mapping(intent.symbol)
        self._scope_check()
        info = self._call("symbol_info", mapping.symbol)
        tick_size, volume_step = self._metadata(info, mapping)
        volume = Decimal(intent.lots) * mapping.quantity_per_lot
        if volume < mapping.min_volume or (volume / volume_step) % 1 != 0:
            raise BrokerError("MT5 volume is outside the configured step")
        if intent.kind not in (OrderKind.MARKET, OrderKind.LIMIT):
            raise BrokerError("unsupported MT5 order kind")
        price = (
            Decimal(0)
            if intent.kind is OrderKind.MARKET
            else Decimal(intent.limit_ticks or 0) * tick_size
        )
        request = {
            "action": 1,
            "symbol": mapping.symbol,
            "volume": float(volume),
            "type": (0 if intent.side is Side.BUY else 1)
            if intent.kind is OrderKind.MARKET
            else (2 if intent.side is Side.BUY else 3),
            "type_time": 0,
            "price": float(price),
            "comment": intent.client_order_id,
            "deviation": 0,
            "filling_mode": getattr(info, "filling_mode", 0),
        }
        check = self._call("order_check", request)
        if getattr(check, "retcode", None) not in (0, 10009):
            raise BrokerError("MT5 order check rejected")
        result = self._call("order_send", request)
        if getattr(result, "retcode", None) not in (10009, 10008, 10010):
            raise BrokerError("MT5 order send rejected")
        ticket = str(getattr(result, "order", ""))
        if not ticket:
            raise BrokerError("MT5 order response omitted ticket")
        self._clients[intent.client_order_id] = ticket
        self._tickets[ticket] = intent.client_order_id
        return ticket

    @staticmethod
    def _metadata(info: Any, mapping: InstrumentMapping) -> tuple[Decimal, Decimal]:
        """Require live tick and volume constraints to match the configured route.

        Args:
            info: Provider symbol metadata response.
            mapping: Configured exact instrument units.

        Returns:
            Validated price tick and terminal volume step.
        """
        try:
            tick = Decimal(str(info.trade_tick_size))
            step = Decimal(str(info.volume_step))
            minimum = Decimal(str(info.volume_min))
        except (AttributeError, InvalidOperation, ValueError) as exc:
            raise BrokerError("MT5 symbol metadata is incomplete") from exc
        if tick != mapping.tick_size or step != mapping.volume_step or minimum > mapping.min_volume:
            raise BrokerError("MT5 symbol metadata differs from configured mapping")
        return tick, step

    @staticmethod
    def _ticks(price: Any, tick_size: Decimal) -> int:
        """Convert one provider price to integral configured ticks.

        Args:
            price: Provider price in quote currency units.
            tick_size: Positive exact price increment.

        Returns:
            Integral number of configured ticks.
        """
        try:
            ticks = Decimal(str(price)) / tick_size
        except (InvalidOperation, ValueError) as exc:
            raise BrokerError("invalid MT5 price") from exc
        if not ticks.is_finite() or ticks != ticks.to_integral_value():
            raise BrokerError("MT5 price is not aligned to configured tick")
        return int(ticks)

    @staticmethod
    def _exact_lots(volume: Any, quantity_per_lot: Decimal) -> int:
        """Convert one provider volume to an exact integer number of runtime lots.

        Args:
            volume: Provider-native quantity.
            quantity_per_lot: Provider quantity represented by one runtime lot.

        Returns:
            Integral runtime lot count.
        """
        try:
            units = Decimal(str(volume)) / quantity_per_lot
        except (InvalidOperation, ValueError) as exc:
            raise BrokerError("invalid MT5 volume") from exc
        if not units.is_finite() or units != units.to_integral_value():
            raise BrokerError("MT5 volume is not aligned to configured lot units")
        return int(units)

    def cancel(self, broker_order_id: str) -> None:
        """Request cancellation of one terminal order ticket.

        Args:
            broker_order_id: Provider order ticket returned by ``submit``.

        Raises:
            BrokerError: If the ticket is malformed or the terminal call fails.
        """
        try:
            ticket = int(broker_order_id)
        except ValueError as exc:
            raise BrokerError("invalid MT5 order ticket") from exc
        result = self._call("order_send", {"action": 8, "order": ticket})
        if getattr(result, "retcode", None) != 10009:
            raise BrokerError("MT5 cancellation rejected")

    def poll_quotes(self) -> list[MarketQuote]:
        """Return latest mapped quotes with local receive timestamps and sequences.

        Returns:
            Current quotes for each configured symbol.

        Raises:
            BrokerError: If terminal data or configured symbol metadata is malformed.
        """
        result = []
        for symbol, mapping in self._mappings.items():
            tick = self._call("symbol_info_tick", mapping.symbol)
            info = self._call("symbol_info", mapping.symbol)
            tick_size, _ = self._metadata(info, mapping)
            self._sequence += 1
            result.append(
                MarketQuote(
                    symbol,
                    self._ticks(tick.bid, tick_size),
                    self._ticks(tick.ask, tick_size),
                    self._ns(tick.time),
                    time.time_ns(),
                    self._sequence,
                )
            )
        return result

    def account(self) -> AccountSnapshot:
        """Return balances for the exact configured terminal account.

        Returns:
            Current account snapshot in integer cents.

        Raises:
            BrokerError: If the connected terminal identity or balance data is invalid.
        """
        row = self._scope_check()
        return AccountSnapshot(
            self._cents(row.balance),
            self._cents(row.equity),
            time.time_ns(),
            time.time_ns(),
            self._scope,
        )

    @staticmethod
    def _cents(value: Any) -> int:
        """Convert an account-currency value to cents without truncation.

        Args:
            value: Provider account amount in major currency units.

        Returns:
            Exact integer cents.
        """
        try:
            scaled = Decimal(str(value)) * 100
        except (InvalidOperation, ValueError) as exc:
            raise BrokerError("invalid MT5 account balance") from exc
        if not scaled.is_finite() or scaled != scaled.to_integral_value():
            raise BrokerError("MT5 account balance is not representable in integer cents")
        return int(scaled)

    def positions(self) -> list[PositionSnapshot]:
        """Return mapped signed positions for the configured account.

        Returns:
            Current signed positions in integer lot units.

        Raises:
            BrokerError: If an account, symbol, or provider quantity cannot be verified.
        """
        self._scope_check()
        rows = self._call("positions_get")
        result = []
        for row in rows:
            neutral = next(
                (key for key, mapping in self._mappings.items() if mapping.symbol == row.symbol),
                None,
            )
            if neutral is None:
                raise BrokerError("unmapped MT5 position")
            mapping = self._mappings[neutral]
            volume = Decimal(str(row.volume))
            units = volume / mapping.quantity_per_lot
            steps = volume / mapping.volume_step
            if steps != steps.to_integral_value():
                raise BrokerError("MT5 position volume is not aligned to terminal volume step")
            if units != units.to_integral_value():
                raise BrokerError("MT5 position volume is not aligned to configured lot units")
            lots = int(units)
            signed = lots if row.type == 0 else -lots
            result.append(
                PositionSnapshot(neutral, signed, self._ns(row.time), time.time_ns(), self._scope)
            )
        return result

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Return active orders currently visible in the terminal.

        Returns:
            Active order reports for the configured account.

        Raises:
            BrokerError: If terminal account or order state is invalid.
        """
        self._scope_check()
        rows = self._call("orders_get")
        return [
            BrokerOrderReport(
                str(row.ticket),
                str(row.comment),
                self._order_status(getattr(row, "state", None)),
                "",
                self._ns(row.time_setup),
                time.time_ns(),
                index + 1,
                self._scope,
                filled_lots=self._filled_by_order.get(str(row.ticket), 0),
            )
            for index, row in enumerate(rows)
        ]

    @staticmethod
    def _order_status(state: Any) -> str:
        """Map a terminal state code to a broker-neutral status.

        Args:
            state: Provider order state code.

        Returns:
            Normalized lifecycle status string.
        """
        statuses = {
            0: "accepted",
            1: "accepted",
            2: "canceled",
            3: "partially_filled",
            4: "filled",
            5: "rejected",
            6: "expired",
            7: "accepted",
        }
        try:
            return statuses[int(state)]
        except (KeyError, TypeError, ValueError) as exc:
            raise BrokerError("unknown MT5 order state") from exc

    def poll_executions(self) -> list[Execution]:
        """Drain executions accumulated by the most recent history snapshot.

        Returns:
            Execution rows buffered since the previous call.
        """
        result, self._execution_buffer = self._execution_buffer, []
        return result

    def snapshot(self, *, request_id: str, history_from_ns: int, as_of_ns: int) -> BrokerSnapshot:
        """Collect one local terminal snapshot for the supplied history interval.

        Args:
            request_id: Stable identity for this snapshot request.
            history_from_ns: Inclusive beginning of the history interval in UTC nanoseconds.
            as_of_ns: Requested snapshot cutoff in UTC nanoseconds.

        Returns:
            Account, position, order, and execution evidence from the terminal.

        Raises:
            BrokerError: If the terminal response or mapped history is incomplete or malformed.
        """
        if (
            not isinstance(request_id, str)
            or not request_id.strip()
            or type(history_from_ns) is not int
            or type(as_of_ns) is not int
            or history_from_ns < 0
            or as_of_ns < history_from_ns
        ):
            raise BrokerError("invalid MT5 snapshot request")
        self._scope_check()
        start = history_from_ns // 1_000_000_000
        end = as_of_ns // 1_000_000_000
        active_orders = self._call("orders_get")
        history_orders = self._call("history_orders_get", start, end)
        deals = self._call("history_deals_get", start, end)
        active_tickets = {str(row.ticket) for row in active_orders}
        completed_orders = []
        for row in active_orders:
            if self._order_status(getattr(row, "state", None)) not in {
                "accepted",
                "partially_filled",
            }:
                raise BrokerError("MT5 active-order response contains a terminal order")
        for row in history_orders:
            if str(row.ticket) in active_tickets:
                continue
            status = self._order_status(getattr(row, "state", None))
            if status not in {"canceled", "filled", "rejected", "expired"}:
                raise BrokerError(
                    "MT5 historical order is not terminal and absent from active orders"
                )
            completed_orders.append(row)
        executions: dict[str, Execution] = {}
        new_executions: list[Execution] = []
        for row in deals:
            identifier = str(getattr(row, "ticket", ""))
            mapping = next(
                (value for value in self._mappings.values() if value.symbol == row.symbol), None
            )
            if not identifier or mapping is None:
                raise BrokerError("MT5 deal history contains incomplete identity")
            volume = Decimal(str(row.volume))
            if volume / mapping.volume_step != (volume / mapping.volume_step).to_integral_value():
                raise BrokerError("MT5 deal volume is not aligned to terminal volume step")
            side = Side.BUY if row.type == 0 else Side.SELL
            symbol = next(key for key, value in self._mappings.items() if value == mapping)
            execution = Execution(
                identifier,
                str(row.order),
                self._tickets.get(str(row.order)),
                side,
                self._exact_lots(row.volume, mapping.quantity_per_lot),
                self._ticks(row.price, mapping.tick_size),
                self._ns(row.time),
                time.time_ns(),
                len(executions) + 1,
                self._scope,
                symbol,
            )
            prior = self._executions_by_id.get(identifier)
            if prior is not None and prior.economic_identity != execution.economic_identity:
                raise BrokerError("conflicting duplicate MT5 deal")
            if prior is not None:
                executions[identifier] = prior
                continue
            self._executions_by_id[identifier] = execution
            executions[identifier] = execution
            self._filled_by_order[execution.broker_order_id] = (
                self._filled_by_order.get(execution.broker_order_id, 0) + execution.lots
            )
            new_executions.append(execution)
        self._execution_buffer.extend(new_executions)
        account = self.account()
        positions = tuple(self.positions())
        open_reports = tuple(
            BrokerOrderReport(
                str(row.ticket),
                self._tickets.get(str(row.ticket), str(row.comment)),
                self._order_status(getattr(row, "state", None)),
                "",
                self._ns(row.time_setup),
                time.time_ns(),
                index + 1,
                self._scope,
                filled_lots=self._filled_by_order.get(str(row.ticket), 0),
            )
            for index, row in enumerate(active_orders)
        )
        closed_reports = tuple(
            BrokerOrderReport(
                str(row.ticket),
                self._tickets.get(str(row.ticket), str(row.comment)),
                self._order_status(getattr(row, "state", None)),
                "",
                self._ns(getattr(row, "time_done", row.time_setup)),
                time.time_ns(),
                index + 1,
                self._scope,
                filled_lots=self._filled_by_order.get(str(row.ticket), 0),
            )
            for index, row in enumerate(completed_orders)
        )
        return BrokerSnapshot(
            request_id,
            self._scope,
            history_from_ns,
            as_of_ns,
            frozenset(SnapshotPart),
            account,
            positions,
            open_orders=open_reports,
            completed_orders=closed_reports,
            executions=tuple(executions.values()),
            execution_final_through_ns=None,
        )

    def heartbeat_ns(self) -> int:
        """Return the local receive timestamp of the most recent successful terminal call.

        Returns:
            Local monotonic-independent receive timestamp in UTC nanoseconds.
        """
        if not self._connected:
            raise BrokerError("MT5 adapter is disconnected")
        return self._last_heartbeat

    def close(self) -> None:
        """Disconnect the injected terminal client once."""
        if self._connected:
            try:
                self._api.shutdown()
            except Exception as exc:
                raise BrokerError("MT5 shutdown failed") from exc
            self._connected = False
