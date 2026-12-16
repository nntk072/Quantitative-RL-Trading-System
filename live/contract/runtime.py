"""Live execution runtime: the single owner of account state, fail-closed, restart-safe.

Every decision and every broker report is written to the event log before it changes state, so a
restart replays the log and reaches the same local state. Orders leave only through the risk gate.
A failed submit is not retried automatically; the runtime halts until reconciliation clears it. The
broker's reports and positions override local state; a position mismatch halts the runtime.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from live.contract.broker import BrokerAdapter, BrokerError
from live.contract.event_log import EventLog
from live.contract.orders import OrderError, OrderRecord, OrderState
from live.contract.reconcile import ReconciliationReport, reconcile
from live.contract.risk_gate import RiskGate
from live.contract.value_objects import (
    BrokerOrderReport,
    Execution,
    MarketQuote,
    OrderIntent,
    OrderKind,
    Side,
)
from live.operability.halt import EmergencyHalt

_REPORT_STATES = {
    "accepted": OrderState.ACKED,
    "rejected": OrderState.REJECTED,
    "canceled": OrderState.CANCELED,
    "expired": OrderState.EXPIRED,
}


class OwnershipError(RuntimeError):
    """Another runtime already owns this account's log."""


@dataclass(slots=True)
class SubmitResult:
    """Outcome of one submit call: sent, refused with a reason, or unacknowledged."""

    client_order_id: str
    outcome: str
    reason: str = ""
    broker_order_id: str | None = None


@dataclass(slots=True)
class RuntimeState:
    """The runtime's view, rebuilt from the log and kept current by broker reports."""

    orders: dict[str, OrderRecord] = field(default_factory=dict)
    local_net_lots: dict[str, int] = field(default_factory=dict)
    orphan_execution_ids: list[str] = field(default_factory=list)
    broker_to_client: dict[str, str] = field(default_factory=dict)
    latest_quote: dict[str, MarketQuote] = field(default_factory=dict)
    operator_halt_required: bool = False


def _intent_from(payload: dict[str, Any]) -> OrderIntent:
    """Rebuild an OrderIntent from its logged payload.

    Args:
        payload: Logged intent payload.

    Returns:
        OrderIntent rebuilt from the payload.
    """
    return OrderIntent(
        client_order_id=payload["client_order_id"],
        symbol=payload["symbol"],
        side=Side(payload["side"]),
        kind=OrderKind(payload["kind"]),
        lots=int(payload["lots"]),
        limit_ticks=payload["limit_ticks"],
        created_ns=int(payload["created_ns"]),
        expires_ns=int(payload["expires_ns"]),
    )


def _execution_from(payload: dict[str, Any]) -> Execution:
    """Rebuild an Execution from its logged payload.

    Args:
        payload: Logged execution payload.

    Returns:
        Execution rebuilt from the payload.
    """
    return Execution(
        execution_id=payload["execution_id"],
        broker_order_id=payload["broker_order_id"],
        client_order_id=payload["client_order_id"],
        side=Side(payload["side"]),
        lots=int(payload["lots"]),
        price_ticks=int(payload["price_ticks"]),
        source_ns=int(payload["source_ns"]),
        receive_ns=int(payload["receive_ns"]),
        sequence=int(payload["sequence"]),
    )


@dataclass
class LiveExecutionRuntime:
    """The live runtime. Construct with a broker, a gate and a log path; call ``process`` regularly.

    Attributes:
        broker: The broker adapter.
        gate: The pre-send risk gate.
        log: The verified event log.
        session_start_equity_cents: Equity at the session start, from the caller's account.
        daily_loss_limit_cents: The configured daily loss limit in cents.
        max_heartbeat_gap_ns: Largest silence from the broker before the runtime halts.
    """

    broker: BrokerAdapter
    gate: RiskGate
    log: EventLog
    session_start_equity_cents: int
    daily_loss_limit_cents: int
    max_heartbeat_gap_ns: int
    max_drawdown_floor_cents: int | None = None
    state: RuntimeState = field(default_factory=RuntimeState)
    halt_switch: EmergencyHalt | None = None
    _lock_path: Path | None = None

    @classmethod
    def open(
        cls,
        broker: BrokerAdapter,
        gate: RiskGate,
        log_path: Path,
        session_start_equity_cents: int,
        daily_loss_limit_cents: int,
        max_heartbeat_gap_ns: int,
        *,
        max_drawdown_floor_cents: int | None = None,
    ) -> LiveExecutionRuntime:
        """Take ownership of the log and rebuild state from it.

        The returned runtime must be reconciled before it sends anything.

        Args:
            broker: The broker adapter.
            gate: The risk gate.
            log_path: Path of the event log; a sibling ``.owner`` lock file is created.
            session_start_equity_cents: Equity at the session start.
            daily_loss_limit_cents: Daily loss limit in cents.
            max_heartbeat_gap_ns: Largest tolerated broker silence.
            max_drawdown_floor_cents: Optional rollout-scoped maximum-loss equity floor in cents.

        Returns:
            The opened runtime, halted until its first clean reconciliation.

        Raises:
            OwnershipError: If another owner holds the lock file.
        """
        lock = log_path.with_suffix(".owner")
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise OwnershipError(f"another runtime owns {log_path}") from exc
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        runtime = cls(
            broker=broker,
            gate=gate,
            log=EventLog(log_path),
            session_start_equity_cents=session_start_equity_cents,
            daily_loss_limit_cents=daily_loss_limit_cents,
            max_heartbeat_gap_ns=max_heartbeat_gap_ns,
            max_drawdown_floor_cents=max_drawdown_floor_cents,
        )
        runtime._lock_path = lock
        runtime._replay()
        runtime.gate.halt()  # no sending until a clean reconciliation
        return runtime

    def close(self) -> None:
        """Release the ownership lock. The log is kept."""
        if self._lock_path is not None and self._lock_path.exists():
            self._lock_path.unlink()
        self._lock_path = None

    def _replay(self) -> None:
        """Rebuild order state by replaying each log record in order."""
        for record in self.log.records:
            if record.kind == "intent":
                intent = _intent_from(record.payload)
                self.state.orders[intent.client_order_id] = OrderRecord(intent=intent)
            elif record.kind == "sent":
                self.state.orders[record.payload["client_order_id"]].transition(OrderState.SENT)
            elif record.kind == "submitted":
                order = self.state.orders[record.payload["client_order_id"]]
                order.broker_order_id = record.payload["broker_order_id"]
                self.state.broker_to_client[order.broker_order_id] = order.intent.client_order_id
            elif record.kind == "status":
                order = self.state.orders[record.payload["client_order_id"]]
                order.apply_status(
                    OrderState(record.payload["state"]),
                    int(record.payload["sequence"]),
                    record.payload.get("reason", ""),
                )
            elif record.kind == "fill":
                execution = _execution_from(record.payload)
                self._apply_execution(execution, log_it=False)
            elif record.kind == "breach":
                if record.payload.get("kind") == "max_loss":
                    self.gate.latch_account_breach()
                else:
                    self.gate.latch_breach()
            elif record.kind in {
                "submit_unacknowledged",
                "cancel_failed",
                "heartbeat_lost",
                "broker_error",
                "order_violation",
            }:
                self.state.operator_halt_required = True
                self.gate.halt()
            elif record.kind == "operator_resumed":
                self.state.operator_halt_required = False
                self.gate.resume()

    def _apply_execution(self, execution: Execution, *, log_it: bool) -> bool:
        """Apply an execution to its order and report whether it was new.

        Args:
            execution: Execution to apply.
            log_it: Whether to append the execution to the event log.

        Returns:
            True when the execution was new and applied.
        """
        client_id = execution.client_order_id or self.state.broker_to_client.get(
            execution.broker_order_id
        )
        order = self.state.orders.get(client_id) if client_id else None
        if order is None:
            if execution.execution_id not in self.state.orphan_execution_ids:
                self.state.orphan_execution_ids.append(execution.execution_id)
            return False
        changed = order.apply_execution(execution)
        if changed:
            sign = 1 if execution.side is Side.BUY else -1
            symbol = order.intent.symbol
            self.state.local_net_lots[symbol] = (
                self.state.local_net_lots.get(symbol, 0) + sign * execution.lots
            )
            if log_it:
                self.log.append("fill", _execution_payload(execution))
        return changed

    def submit(self, intent: OrderIntent, now_ns: int) -> SubmitResult:
        """Send an intent through the risk gate. Every refusal is recorded with its reason.

        Args:
            intent: The intent to send.
            now_ns: Current local time in UTC nanoseconds.

        Returns:
            The submit outcome: ``sent``, ``refused``, or ``unacknowledged`` (the broker did not
            confirm; the gate is halted until reconciliation).
        """
        if self.halt_switch is not None and self.halt_switch.active():
            self.log.append(
                "refused", {"client_order_id": intent.client_order_id, "reason": "operator_halt"}
            )
            return SubmitResult(intent.client_order_id, "refused", "operator_halt")
        if intent.client_order_id in self.state.orders:
            self.log.append(
                "refused",
                {"client_order_id": intent.client_order_id, "reason": "duplicate_client_order_id"},
            )
            return SubmitResult(intent.client_order_id, "refused", "duplicate_client_order_id")
        quote = self.state.latest_quote.get(intent.symbol)
        decision = self.gate.check(intent, quote, now_ns)
        if not decision.admitted:
            self.log.append(
                "refused", {"client_order_id": intent.client_order_id, "reason": decision.reason}
            )
            return SubmitResult(intent.client_order_id, "refused", decision.reason)
        self.log.append("intent", _intent_payload(intent))
        order = OrderRecord(intent=intent)
        self.state.orders[intent.client_order_id] = order
        order.transition(OrderState.SENT)
        self.log.append("sent", {"client_order_id": intent.client_order_id})
        try:
            broker_id = self.broker.submit(intent)
        except BrokerError as exc:
            self.log.append(
                "submit_unacknowledged",
                {"client_order_id": intent.client_order_id, "reason": str(exc)},
            )
            self.state.operator_halt_required = True
            self.gate.halt()
            return SubmitResult(intent.client_order_id, "unacknowledged", str(exc))
        order.broker_order_id = broker_id
        self.state.broker_to_client[broker_id] = intent.client_order_id
        self.log.append(
            "submitted", {"client_order_id": intent.client_order_id, "broker_order_id": broker_id}
        )
        self.gate.record_sent(now_ns)
        return SubmitResult(intent.client_order_id, "sent", "", broker_id)

    def cancel(self, client_order_id: str) -> None:
        """Cancel an open order. A broker error halts the runtime, since the order state is unknown.

        Args:
            client_order_id: Local identifier of the order.

        Raises:
            KeyError: If the order is not known to the runtime.
        """
        order = self.state.orders[client_order_id]
        if order.broker_order_id is None:
            raise KeyError(f"{client_order_id} has no broker order id yet")
        try:
            self.broker.cancel(order.broker_order_id)
        except BrokerError as exc:
            self.log.append(
                "cancel_failed", {"client_order_id": client_order_id, "reason": str(exc)}
            )
            self.state.operator_halt_required = True
            self.gate.halt()

    def process(self, now_ns: int) -> ReconciliationReport | None:
        """Poll the broker, apply its reports, check the heartbeat, and reconcile positions.

        Args:
            now_ns: Current local time in UTC nanoseconds.

        Returns:
            The reconciliation report when the broker answered, or None when it did not.
        """
        try:
            quotes = self.broker.poll_quotes()
            reports = self.broker.poll_reports()
            executions = self.broker.poll_executions()
            positions = self.broker.positions()
            account = self.broker.account()
        except BrokerError as exc:
            self.log.append("broker_error", {"reason": str(exc)})
            self.state.operator_halt_required = True
            self.gate.halt()
            return None
        for quote in quotes:
            self.state.latest_quote[quote.symbol] = quote
        for report in reports:
            self._apply_report(report)
        for execution in executions:
            self.log.append("fill", _execution_payload(execution))
            self._apply_execution(execution, log_it=False)
        if now_ns - self.broker.heartbeat_ns() > self.max_heartbeat_gap_ns:
            self.log.append("heartbeat_lost", {"now_ns": now_ns})
            self.state.operator_halt_required = True
            self.gate.halt()
        floor = self.session_start_equity_cents - self.daily_loss_limit_cents
        was_breached = self.gate.breached
        self.gate.observe_equity(account.equity_cents, floor)
        if not was_breached and self.gate.breached:
            self.log.append(
                "breach",
                {"kind": "daily_loss", "equity_cents": account.equity_cents, "floor_cents": floor},
            )
        if self.max_drawdown_floor_cents is not None:
            was_account_breached = self.gate.account_breached
            self.gate.observe_account_equity(account.equity_cents, self.max_drawdown_floor_cents)
            if not was_account_breached and self.gate.account_breached:
                self.log.append(
                    "breach",
                    {
                        "kind": "max_loss",
                        "equity_cents": account.equity_cents,
                        "floor_cents": self.max_drawdown_floor_cents,
                    },
                )
        if self.halt_switch is not None and self.halt_switch.active():
            self.gate.halt()
        recon = reconcile(self.state.local_net_lots, positions, self.state.orphan_execution_ids)
        operator_halt = self.halt_switch is not None and self.halt_switch.active()
        if recon.clean:
            if self.gate.halted and not self._halt_reason_outstanding() and not operator_halt:
                self.gate.resume()
        else:
            self.log.append(
                "reconciliation_failed",
                {
                    "mismatches": [
                        [m.symbol, m.local_lots, m.broker_lots] for m in recon.mismatches
                    ],
                    "orphans": recon.orphan_execution_ids,
                },
            )
            self.gate.halt()
        return recon

    def operator_resume(self, reason: str = "operator_confirmed") -> None:
        """Clear an operator-required halt after manual verification.

        Args:
            reason: Audit reason recorded with the ``operator_resumed`` log event.
        """
        self.state.operator_halt_required = False
        self.log.append("operator_resumed", {"reason": reason})
        self.gate.resume()

    def _halt_reason_outstanding(self) -> bool:
        """Return whether an unresolved operator-required halt is active.

        Returns:
            True when an unresolved operator-required halt must be cleared manually.
        """
        return self.state.operator_halt_required

    def _apply_report(self, report: BrokerOrderReport) -> None:
        """Apply a broker order report to its order, logging reports for unknown orders.

        Args:
            report: Order status report from the broker.
        """
        order = self.state.orders.get(report.client_order_id)
        if order is None:
            self.log.append("orphan_report", {"client_order_id": report.client_order_id})
            return
        target = _REPORT_STATES.get(report.status)
        if target is None:
            self.log.append(
                "orphan_report",
                {"client_order_id": report.client_order_id, "status": report.status},
            )
            return
        try:
            applied = order.apply_status(target, report.sequence, report.reason)
        except OrderError as exc:
            self.log.append(
                "order_violation", {"client_order_id": report.client_order_id, "reason": str(exc)}
            )
            self.state.operator_halt_required = True
            self.gate.halt()
            return
        if applied:
            self.log.append(
                "status",
                {
                    "client_order_id": report.client_order_id,
                    "state": target.value,
                    "sequence": report.sequence,
                    "reason": report.reason,
                },
            )


def _intent_payload(intent: OrderIntent) -> dict[str, Any]:
    """Return the loggable payload of an order intent.

    Args:
        intent: Order intent to serialize.

    Returns:
        Payload mapping with enum values stored as their values.
    """
    payload = asdict(intent)
    payload["side"] = intent.side.value
    payload["kind"] = intent.kind.value
    return payload


def _execution_payload(execution: Execution) -> dict[str, Any]:
    """Return the loggable payload of an execution.

    Args:
        execution: Execution to serialize.

    Returns:
        Payload mapping with the side stored as its value.
    """
    payload = asdict(execution)
    payload["side"] = execution.side.value
    return payload
