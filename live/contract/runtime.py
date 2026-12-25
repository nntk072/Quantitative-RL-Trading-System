"""Live execution runtime: the single owner of account state, fail-closed, restart-safe.

Every decision and every broker report is written to the event log before it changes state, so a
restart replays the log and reaches the same local state. Orders leave only through the risk gate.
A failed submit is not retried automatically; the runtime halts until reconciliation clears it. The
broker's reports and positions override local state; a position mismatch halts the runtime.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

try:
    from psycopg import Error as _PsycopgError
except ImportError:
    # File-backed runtime mode does not require the optional PostgreSQL driver.
    _DATABASE_ERROR_TYPES: tuple[type[BaseException], ...] = (RuntimeError,)
else:
    _DATABASE_ERROR_TYPES = (_PsycopgError,)

from live.contract.broker import BrokerAdapter, BrokerError
from live.contract.event_log import EventLog
from live.contract.orders import REPORT_STATES, TERMINAL, OrderError, OrderRecord, OrderState
from live.contract.provider import BrokerProfile, BrokerProviderRegistry, ProviderAccountClass
from live.contract.reconcile import BrokerSnapshot, ReconciliationReport, reconcile
from live.contract.risk_gate import RiskGate
from live.contract.value_objects import (
    LEGACY_SCOPE,
    BrokerOrderReport,
    BrokerScope,
    CfdAdmissionBinding,
    DispatchAction,
    Execution,
    FuturesAdmissionBinding,
    MarketQuote,
    OrderIntent,
    Side,
)
from live.control_plane.oms import DurableOMS, RiskReservationLimitError
from live.operability.halt import EmergencyHalt
from live.operability.watchdog import (
    HealthSnapshot,
    WatchdogPolicy,
    evaluate_watchdog,
    watchdog_blocks_dispatch,
)
from trading.account import CfdAccountView, FuturesAccountView, cfd_loss_floors
from trading.risk import FuturesOrderRisk

_DATABASE_ORDER_ERRORS: tuple[type[BaseException], ...] = _DATABASE_ERROR_TYPES + (
    OrderError,
    RuntimeError,
)
_DATABASE_RUNTIME_ERRORS: tuple[type[BaseException], ...] = _DATABASE_ERROR_TYPES + (RuntimeError,)


class OwnershipError(RuntimeError):
    """Another runtime already owns this account's log."""


@dataclass(slots=True)
class SubmitResult:
    """Report whether a submit was sent, refused, or left unacknowledged.

    Attributes:
        client_order_id: Local identifier of the submitted intent.
        outcome: ``sent``, ``refused``, or ``unacknowledged``.
        reason: Refusal or broker error detail; empty when none was reported.
        broker_order_id: Broker identifier when the send was acknowledged.
    """

    client_order_id: str
    outcome: str
    reason: str = ""
    broker_order_id: str | None = None


@dataclass(slots=True)
class RuntimeState:
    """Hold the runtime's replayable local view of orders, fills, and quotes.

    Attributes:
        orders: Order records keyed by local client order ID.
        local_net_lots: Signed local position quantities keyed by symbol.
        orphan_execution_ids: Fill identifiers that could not be matched to an order.
        broker_to_client: Broker order IDs mapped to local client order IDs.
        latest_quote: Most recently received quote keyed by symbol.
        positions_reconciled: Whether the latest position snapshot matched local fills.
        operator_halt_required: Whether unresolved broker or execution state requires
            manual verification before entries resume.
    """

    orders: dict[str, OrderRecord] = field(default_factory=dict)
    local_net_lots: dict[str, int] = field(default_factory=dict)
    orphan_execution_ids: list[str] = field(default_factory=list)
    broker_to_client: dict[str, str] = field(default_factory=dict)
    latest_quote: dict[str, MarketQuote] = field(default_factory=dict)
    operator_halt_required: bool = False
    positions_reconciled: bool = False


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
        scope=BrokerScope(**payload["scope"]) if "scope" in payload else LEGACY_SCOPE,
        symbol=payload.get("symbol"),
        epoch=payload.get("epoch", 0),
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
        max_drawdown_floor_cents: Optional rollout-scoped account equity floor in cents.
        state: Reconstructed local orders, positions, quotes, and halt state.
        halt_switch: Optional external emergency-halt control.
        oms: Optional durable, account-scoped order manager.
        run_id: Registered run identifier required when the durable OMS is enabled.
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
    oms: DurableOMS | None = None
    run_id: str | None = None
    provider_profile_identity_sha256: str | None = None
    _closed: bool = False
    _last_snapshot: BrokerSnapshot | None = None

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
        oms: DurableOMS | None = None,
        run_id: str | None = None,
        provider_profile_identity_sha256: str | None = None,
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
            oms: Fenced PostgreSQL OMS for scoped orders.
            run_id: Registered run that owns durable intents.
            provider_profile_identity_sha256: Optional exact provider identity to bind to the runtime.

        Returns:
            The opened runtime, halted until its first clean reconciliation.

        Raises:
            OwnershipError: If another owner holds the lock file.
            ValueError: If ``oms`` is supplied without a registered ``run_id``.
        """
        if oms is not None and not run_id:
            raise ValueError("the durable runtime requires a registered run identifier")
        profile = getattr(broker, "profile", None)
        profile_identity = getattr(profile, "identity_sha256", None)
        if (
            provider_profile_identity_sha256 is not None
            and profile_identity is not None
            and provider_profile_identity_sha256 != profile_identity
        ):
            raise ValueError("runtime provider identity differs from the selected broker profile")
        selected_profile_identity = profile_identity or provider_profile_identity_sha256
        if selected_profile_identity is not None and (
            not isinstance(selected_profile_identity, str)
            or len(selected_profile_identity) != 64
            or any(character not in "0123456789abcdef" for character in selected_profile_identity)
        ):
            raise ValueError("runtime provider identity must be a lowercase SHA-256 digest")
        if oms is not None:
            if (
                not isinstance(profile, BrokerProfile)
                or profile_identity is None
                or selected_profile_identity != profile_identity
            ):
                raise ValueError(
                    "durable broker runtime requires an exact provider profile identity"
                )
            if getattr(oms, "scope", None) != getattr(profile, "scope", None):
                raise ValueError("durable OMS and provider profile account scopes differ")
        lock = log_path.with_suffix(".owner")
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise OwnershipError(f"another runtime owns {log_path}") from exc
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        try:
            runtime = cls(
                broker=broker,
                gate=gate,
                log=EventLog(log_path),
                session_start_equity_cents=session_start_equity_cents,
                daily_loss_limit_cents=daily_loss_limit_cents,
                max_heartbeat_gap_ns=max_heartbeat_gap_ns,
                max_drawdown_floor_cents=max_drawdown_floor_cents,
                oms=oms,
                run_id=run_id,
                provider_profile_identity_sha256=selected_profile_identity,
            )
            runtime._lock_path = lock
            if oms is None:
                runtime._replay()
                runtime._recover_local_dispatches()
            else:
                oms.recover()
                runtime._load_durable_state()
        except BaseException:
            lock.unlink()
            raise
        runtime.gate.halt()
        return runtime

    @classmethod
    def open_profiled(
        cls,
        profile: BrokerProfile,
        registry: BrokerProviderRegistry,
        resolve_secret: Callable[[str], str],
        gate: RiskGate,
        log_path: Path,
        session_start_equity_cents: int,
        daily_loss_limit_cents: int,
        max_heartbeat_gap_ns: int,
        **runtime_options: Any,
    ) -> LiveExecutionRuntime:
        """Build the exact registered provider profile and open its runtime.

        Resolving a profile and creating an adapter stays behind the validated
        registry; durable runtime admission then carries the resulting profile
        identity into every immutable order reservation.

        Args:
            profile: Validated provider/account profile selected for this runtime.
            registry: Registry containing an exact factory and evidence verifiers.
            resolve_secret: Resolver for the profile's named environment references.
            gate: Risk gate for this runtime's configured account and strategy.
            log_path: Event-log path owned by this runtime.
            session_start_equity_cents: Integer-cent equity at session start.
            daily_loss_limit_cents: Hard daily-loss limit in integer cents.
            max_heartbeat_gap_ns: Maximum tolerated broker silence in nanoseconds.
            runtime_options: Optional arguments forwarded to :meth:`open`, such as
                the durable OMS, run ID, or maximum drawdown floor.
            **runtime_options: Additional keyword arguments forwarded to the runtime constructor.

        Returns:
            A halted runtime bound to the exact registered broker profile.

        Raises:
            ValueError: If account identity, OMS scope, or runtime options are invalid.
        """
        broker = registry.build(profile, resolve_secret)
        try:
            return cls.open(
                broker,
                gate,
                log_path,
                session_start_equity_cents,
                daily_loss_limit_cents,
                max_heartbeat_gap_ns,
                **runtime_options,
            )
        except BaseException:
            close = getattr(broker, "close", None)
            if callable(close):
                with suppress(Exception):
                    close()
            raise

    def close(self) -> None:
        """Disable new entries and release this runtime's ownership file.

        Returns:
            ``None``. The operation is safe to repeat after the lock is released.
        """
        was_closed = self._closed
        self._closed = True
        self.gate.halt()
        try:
            if not was_closed:
                close = getattr(self.broker, "close", None)
                if callable(close):
                    close()
        finally:
            if self._lock_path is not None and self._lock_path.exists():
                self._lock_path.unlink()
            self._lock_path = None

    def shutdown(
        self, now_ns: int, final_snapshot: Callable[[], BrokerSnapshot]
    ) -> ReconciliationReport | None:
        """Disable entries, cancel eligible entry orders, and reconcile the final snapshot.

        The durable OMS records the final broker snapshot before the runtime
        closes. Errors during cancellation or reconciliation produce ``None``;
        the runtime closes in all cases.

        Args:
            now_ns: Local UTC time in nanoseconds used for snapshot freshness.
            final_snapshot: Callable that obtains the final scoped broker snapshot.

        Returns:
            The final reconciliation report, or ``None`` when no durable OMS is
            configured, the runtime is already closed, or shutdown fails.
        """
        self.gate.halt()
        try:
            if self.oms is None or self._closed:
                return None
            self.oms.disable_entries()
            self._load_durable_state()
            for client_id, order in self.state.orders.items():
                if (
                    not order.intent.protective
                    and order.broker_order_id is not None
                    and order.state
                    in {OrderState.SENT, OrderState.ACKED, OrderState.PARTIALLY_FILLED}
                ):
                    self.oms.cancel(client_id, f"cancel:{client_id}", self.broker.cancel)
            return self.oms.reconcile(
                final_snapshot(), now_ns=now_ns, max_age_ns=self.max_heartbeat_gap_ns
            )
        except _DATABASE_ORDER_ERRORS:
            return None
        finally:
            self.close()

    def _load_durable_state(self) -> None:
        """Refresh the runtime's order and position views from the durable OMS.

        Returns:
            ``None``; leaves local state unchanged when no durable OMS is configured.
        """
        if self.oms is not None:
            self.state.orders, self.state.local_net_lots = self.oms.load()

    def _recover_local_dispatches(self) -> None:
        """Turn interrupted local sends and cancellations into UNKNOWN orders.

        Returns:
            ``None``. Ambiguous local dispatches also require operator verification.
        """
        for client_id, order in self.state.orders.items():
            ambiguous = order.state is OrderState.SENT and order.broker_order_id is None
            if ambiguous or order.state is OrderState.PENDING_CANCEL:
                self.log.append("dispatch_unknown", {"client_order_id": client_id})
                order.transition(OrderState.UNKNOWN)
                self.state.operator_halt_required = True

    def _replay(self) -> None:
        """Rebuild order, position, and risk state by replaying log records in order.

        Returns:
            ``None``; applies records to the runtime's mutable state and gate.
        """
        for record in self.log.records:
            if record.kind == "intent":
                intent = OrderIntent.from_payload(record.payload)
                self.state.orders[intent.client_order_id] = OrderRecord(intent=intent)
            elif record.kind == "sent":
                self.state.orders[record.payload["client_order_id"]].transition(OrderState.SENT)
            elif record.kind == "cancel_requested":
                self.state.orders[record.payload["client_order_id"]].transition(
                    OrderState.PENDING_CANCEL
                )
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
                    epoch=record.payload.get("epoch", 0),
                )
                broker_id = record.payload.get("broker_order_id")
                if broker_id:
                    order.broker_order_id = broker_id
                    self.state.broker_to_client[broker_id] = order.intent.client_order_id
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
                "dispatch_unknown",
                "execution_violation",
                "heartbeat_lost",
                "broker_error",
                "order_violation",
            }:
                if record.kind in {"submit_unacknowledged", "cancel_failed", "dispatch_unknown"}:
                    order = self.state.orders[record.payload["client_order_id"]]
                    if order.state not in TERMINAL and order.state is not OrderState.INTENT:
                        order.transition(OrderState.UNKNOWN)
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
            if log_it:
                self.log.append("fill", _execution_payload(execution))
            if execution.execution_id not in self.state.orphan_execution_ids:
                self.state.orphan_execution_ids.append(execution.execution_id)
            return False
        record = replace(order, executions=set(order.executions))
        try:
            if self.state.broker_to_client.get(execution.broker_order_id, client_id) != client_id:
                raise OrderError("fill broker order identifier belongs to another order")
            changed = record.apply_execution(execution)
        except OrderError as exc:
            self.state.operator_halt_required = True
            self.gate.halt()
            if log_it:
                self.log.append(
                    "execution_violation",
                    {"execution": _execution_payload(execution), "reason": str(exc)},
                )
            return False
        if log_it:
            self.log.append("fill", _execution_payload(execution))
        if changed:
            client_id = order.intent.client_order_id
            record.broker_order_id = execution.broker_order_id
            self.state.broker_to_client[execution.broker_order_id] = client_id
            self.state.orders[client_id] = record
            sign = 1 if execution.side is Side.BUY else -1
            symbol = order.intent.symbol
            self.state.local_net_lots[symbol] = (
                self.state.local_net_lots.get(symbol, 0) + sign * execution.lots
            )
        return changed

    def submit(
        self,
        intent: OrderIntent,
        now_ns: int,
        *,
        futures_account: FuturesAccountView | None = None,
        futures_order: FuturesOrderRisk | None = None,
        cfd_account: CfdAccountView | None = None,
        reserved_risk_cents: int | None = None,
        dispatch_action: DispatchAction | None = None,
        health_snapshot: HealthSnapshot | None = None,
        watchdog_policy: WatchdogPolicy | None = None,
    ) -> SubmitResult:
        """Send an intent through the risk gate. Every refusal is recorded with its reason.

        Args:
            intent: The intent to send.
            now_ns: Current local time in UTC nanoseconds.

            futures_account: Current reconciled futures account risk inputs.
            futures_order: Stop risk estimate bound to the exact intent.
            cfd_account: Fresh exact-account state and durable cursor for CFD admission.
            reserved_risk_cents: Full reservation for a durable order, including fees.
            dispatch_action: Caller classification validated against position and intent semantics.
            health_snapshot: Evaluated runtime health evidence required for entries.
            watchdog_policy: Freshness limits and dispatch policy applied to entry health evidence.

        Returns:
            The submit outcome: ``sent``, ``refused``, or ``unacknowledged`` (the broker did not
            confirm; the gate is halted until reconciliation).
        """
        if self._closed:
            # The runtime released log ownership at close, so do not append to a
            # ledger another runtime may already own.
            return SubmitResult(intent.client_order_id, "refused", "runtime_closed")
        if not isinstance(dispatch_action, DispatchAction):
            return self._refuse(intent, "dispatch_action_unclassified")
        action_refusal = self._validate_dispatch_action(intent, dispatch_action)
        if action_refusal is not None:
            return self._refuse(intent, action_refusal)
        if dispatch_action is DispatchAction.ENTRY:
            if intent.reduce_only:
                return self._refuse(intent, "entry_reduce_only_mismatch")
        elif not intent.reduce_only:
            intent = replace(intent, reduce_only=True)
        if dispatch_action is DispatchAction.ENTRY:
            # Entry health evidence and its explicit freshness policy are required at
            # the last runtime boundary before any broker-facing operation.
            if not isinstance(health_snapshot, HealthSnapshot) or not isinstance(
                watchdog_policy, WatchdogPolicy
            ):
                return self._refuse(intent, "watchdog_evidence_missing")
            if type(now_ns) is not int or now_ns < 0:
                return self._refuse(intent, "watchdog_submit_time_invalid")
            submit_at = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=now_ns // 1_000)
            evaluated_at = health_snapshot.evaluated_at
            try:
                if (
                    not isinstance(evaluated_at, datetime)
                    or evaluated_at.tzinfo is None
                    or evaluated_at.utcoffset() is None
                ):
                    return self._refuse(intent, "watchdog_snapshot_malformed")
                snapshot_age_seconds = (submit_at - evaluated_at).total_seconds()
            except Exception:
                return self._refuse(intent, "watchdog_snapshot_malformed")
            if snapshot_age_seconds < 0:
                return self._refuse(intent, "watchdog_snapshot_future")
            # The snapshot carries latch/drift state as well as timed health
            # observations, so require the aggregate itself to be recent under
            # every configured evidence-age bound.
            snapshot_max_age = min(
                watchdog_policy.heartbeat_max_age_seconds,
                watchdog_policy.market_data_max_age_seconds,
                watchdog_policy.oms_max_age_seconds,
            )
            if snapshot_age_seconds > snapshot_max_age:
                return self._refuse(intent, "watchdog_snapshot_stale")
            watchdog_decision = evaluate_watchdog(
                replace(health_snapshot, evaluated_at=submit_at), watchdog_policy
            )
            if watchdog_blocks_dispatch(dispatch_action, watchdog_decision):
                return self._refuse(
                    intent, "watchdog_blocked_entry:" + ",".join(watchdog_decision.reasons)
                )
        if self.oms is not None:
            result = self._submit_durable(
                intent,
                now_ns,
                futures_account,
                futures_order,
                cfd_account,
                reserved_risk_cents,
                dispatch_action,
            )
            if result.outcome in {"sent", "unacknowledged"}:
                self.state.positions_reconciled = False
            return result
        if self.gate.cfd_policy is not None or cfd_account is not None:
            return self._refuse(intent, "cfd_durable_oms_required")
        if intent.scope != LEGACY_SCOPE:
            return self._refuse(intent, "durable_oms_required")
        if self.halt_switch is not None and self.halt_switch.active():
            self.log.append(
                "refused", {"client_order_id": intent.client_order_id, "reason": "operator_halt"}
            )
            return SubmitResult(intent.client_order_id, "refused", "operator_halt")
        prior_order = self.state.orders.get(intent.client_order_id)
        if prior_order is not None:
            if prior_order.intent != intent:
                self.log.append(
                    "order_violation",
                    {
                        "client_order_id": intent.client_order_id,
                        "reason": "intent_payload_conflict",
                    },
                )
                self.state.operator_halt_required = True
                self.gate.halt()
                return SubmitResult(intent.client_order_id, "refused", "intent_payload_conflict")
            self.log.append(
                "refused",
                {"client_order_id": intent.client_order_id, "reason": "duplicate_client_order_id"},
            )
            return SubmitResult(intent.client_order_id, "refused", "duplicate_client_order_id")
        quote = self.state.latest_quote.get(intent.symbol)
        decision = (
            self.gate.check(intent, quote, now_ns)
            if dispatch_action is DispatchAction.ENTRY
            else self.gate.check_safety_action(intent, quote, now_ns, dispatch_action)
        )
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
            self.state.positions_reconciled = False
            broker_id = self.broker.submit(intent)
        except BrokerError as exc:
            self.log.append(
                "submit_unacknowledged",
                {"client_order_id": intent.client_order_id, "reason": str(exc)},
            )
            order.transition(OrderState.UNKNOWN)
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

    def _refuse(self, intent: OrderIntent, reason: str) -> SubmitResult:
        """Record one refusal while this runtime still owns its event ledger.

        Args:
            intent: Order intent whose dispatch was refused.
            reason: Stable refusal reason returned by an admission or action check.

        Returns:
            A refusal result bound to ``intent.client_order_id``.
        """
        if not self._closed:
            self.log.append(
                "refused", {"client_order_id": intent.client_order_id, "reason": reason}
            )
        return SubmitResult(intent.client_order_id, "refused", reason)

    def _validate_dispatch_action(self, intent: OrderIntent, action: DispatchAction) -> str | None:
        """Bind non-entry labels to a reconciled position and reducing order quantity.

        Args:
            intent: Proposed order whose side and lot count are checked against local position.
            action: Dispatch classification being authorized by the caller.

        Returns:
            A stable refusal reason when the label, reconciliation state, side, or quantity
            is invalid; ``None`` when the entry path or reducing-action semantics pass.
        """
        if action is DispatchAction.ENTRY:
            return None
        if action is DispatchAction.CANCEL:
            return "cancel_requires_cancel_api"
        if not self.state.positions_reconciled:
            return "dispatch_position_unreconciled"
        if self.state.operator_halt_required:
            return "dispatch_operator_reconciliation_required"
        if any(
            order.intent.symbol == intent.symbol and order.state not in TERMINAL
            for order in self.state.orders.values()
        ):
            return "dispatch_symbol_has_pending_order"
        if type(intent.lots) is not int or intent.lots <= 0:
            return "dispatch_quantity_invalid"
        if intent.side is not Side.BUY and intent.side is not Side.SELL:
            return "dispatch_side_invalid"
        if action is DispatchAction.PROTECTION and intent.protective is not True:
            return "protective_intent_required"
        if action not in {
            DispatchAction.EXIT,
            DispatchAction.REDUCE_ONLY,
            DispatchAction.PROTECTION,
        }:
            return "dispatch_action_unsupported"

        net_lots = self.state.local_net_lots.get(intent.symbol, 0)
        if type(net_lots) is not int or net_lots == 0:
            return "dispatch_position_not_open"
        reduces_position = (net_lots > 0 and intent.side is Side.SELL) or (
            net_lots < 0 and intent.side is Side.BUY
        )
        if not reduces_position:
            return "dispatch_side_not_reducing"
        position_lots = abs(net_lots)
        if action is DispatchAction.EXIT and intent.lots != position_lots:
            return "exit_quantity_must_flatten_position"
        if action is DispatchAction.REDUCE_ONLY and intent.lots >= position_lots:
            return "reduce_only_quantity_must_be_partial"
        if action is DispatchAction.PROTECTION and intent.lots > position_lots:
            return "protective_quantity_exceeds_position"
        return None

    def _submit_durable(
        self,
        intent: OrderIntent,
        now_ns: int,
        account: FuturesAccountView | None,
        order_risk: FuturesOrderRisk | None,
        cfd_account: CfdAccountView | None,
        reserved_risk_cents: int | None,
        dispatch_action: DispatchAction,
    ) -> SubmitResult:
        """Admit and dispatch an order through account-scoped durable controls.

        Args:
            intent: Scoped order request to admit and submit.
            now_ns: Current local time in UTC nanoseconds.
            account: Reconciled futures account view, when futures controls apply.
            order_risk: Stop-risk estimate bound to this intent and latest quote.
            cfd_account: Fresh reconciled CFD risk state, when the account uses a firm policy.
            reserved_risk_cents: Explicit reservation amount for durable account risk.
            dispatch_action: Entry or validated reducing-action classification.

        Returns:
            Submit outcome, including refusal or unacknowledged dispatch state.
        """
        client_id = intent.client_order_id
        if self.oms is None or self.run_id is None:
            return SubmitResult(client_id, "refused", "durable_run_required")
        if self.provider_profile_identity_sha256 is None:
            return SubmitResult(client_id, "refused", "provider_profile_identity_missing")
        if self.halt_switch is not None and self.halt_switch.active():
            return SubmitResult(client_id, "refused", "operator_halt")
        profile = getattr(self.broker, "profile", None)
        if self.gate.cfd_policy is not None or cfd_account is not None:
            return self._submit_durable_cfd(
                intent,
                now_ns,
                profile,
                cfd_account,
                reserved_risk_cents,
                dispatch_action,
            )
        if account is None or order_risk is None or reserved_risk_cents is None:
            return SubmitResult(client_id, "refused", "futures_risk_inputs_missing")
        try:
            required_reservation = self.gate.required_futures_reservation_cents(order_risk)
            if required_reservation is None or reserved_risk_cents < required_reservation:
                return SubmitResult(client_id, "refused", "insufficient_risk_reservation")
            matched_account = (
                self._last_snapshot.account if self._last_snapshot is not None else None
            )
            if (
                matched_account is None
                or matched_account.scope.account_id != account.account_id
                or matched_account.equity_cents != account.equity_cents
                or matched_account.source_ns != account.observed_at_ns
            ):
                return SubmitResult(client_id, "refused", "reconciled_account_required")
            if account.pending_risk_cents < self.oms.outstanding_risk_cents():
                return SubmitResult(client_id, "refused", "durable_reservations_not_covered")
            decision = (
                self.gate.check(
                    intent,
                    self.state.latest_quote.get(intent.symbol),
                    now_ns,
                    futures_account=account,
                    futures_order=order_risk,
                )
                if dispatch_action is DispatchAction.ENTRY
                else self.gate.check_safety_action(
                    intent,
                    self.state.latest_quote.get(intent.symbol),
                    now_ns,
                    dispatch_action,
                    futures_account=account,
                    futures_order=order_risk,
                )
            )
            if not decision.admitted:
                if self.gate.account_breached:
                    self.oms.record_gate_breach("max_loss", account.equity_cents)
                elif self.gate.breached:
                    self.oms.record_gate_breach("daily_loss", account.equity_cents)
                return SubmitResult(client_id, "refused", decision.reason)
            max_total_risk_cents = self.gate.max_total_risk_cents
            if max_total_risk_cents is None:
                return SubmitResult(client_id, "refused", "futures_policy_missing")
            snapshot = self._last_snapshot
            if (
                order_risk.policy_identity_sha256 is None
                or order_risk.instrument_mapping_sha256 is None
                or account.risk_state_id is None
                or account.risk_state_version is None
                or snapshot is None
                or snapshot.account is None
            ):
                return SubmitResult(client_id, "refused", "futures_durable_risk_state_missing")
            admission_binding = FuturesAdmissionBinding(
                policy_identity_sha256=order_risk.policy_identity_sha256,
                instrument_mapping_sha256=order_risk.instrument_mapping_sha256,
                risk_state_id=account.risk_state_id,
                risk_state_version=account.risk_state_version,
                reconciliation_request_id=snapshot.request_id,
                snapshot_as_of_ns=snapshot.as_of_ns,
                account_observed_at_ns=account.observed_at_ns,
                account_equity_cents=account.equity_cents,
                decision_ns=now_ns,
                provider_profile_identity_sha256=self.provider_profile_identity_sha256,
            )
            self.oms.record_intent(
                intent,
                self.run_id,
                reserved_risk_cents=reserved_risk_cents,
                max_total_risk_cents=max_total_risk_cents,
                admission_binding=admission_binding,
            )
            dispatch = self.oms.dispatch(client_id, f"submit:{client_id}", self.broker.submit)
            self._load_durable_state()
        except RiskReservationLimitError:
            return SubmitResult(client_id, "refused", "total_risk_limit")
        except _DATABASE_ORDER_ERRORS:
            self.gate.halt()
            return SubmitResult(client_id, "unacknowledged", "durable_dispatch_refused_or_unknown")
        if dispatch.state in {OrderState.UNKNOWN, OrderState.INTENT}:
            self.gate.halt()
            return SubmitResult(client_id, "unacknowledged", dispatch.state.value)
        self.gate.record_sent(now_ns)
        return SubmitResult(
            client_id, dispatch.state.value, broker_order_id=dispatch.broker_order_id
        )

    def _submit_durable_cfd(
        self,
        intent: OrderIntent,
        now_ns: int,
        profile: object,
        account: CfdAccountView | None,
        reserved_risk_cents: int | None,
        dispatch_action: DispatchAction,
    ) -> SubmitResult:
        """Admit an exact-profile CFD order against current account and firm loss floors.

        Args:
            intent: Account-scoped order to admit.
            now_ns: Current decision time in UTC nanoseconds.
            profile: Validated provider profile selected for the account.
            account: Current reconciled CFD risk state, if available.
            reserved_risk_cents: Risk reservation amount for an entry order.
            dispatch_action: Entry or safety action classification.

        Returns:
            Durable submission outcome, including a refusal reason when admission fails.
        """
        client_id = intent.client_order_id
        oms = self.oms
        if oms is None or self.run_id is None:
            return SubmitResult(client_id, "refused", "durable_run_required")
        if self.provider_profile_identity_sha256 is None:
            return SubmitResult(client_id, "refused", "provider_profile_identity_missing")
        policy = self.gate.cfd_policy
        snapshot = self._last_snapshot
        if (
            policy is None
            or account is None
            or snapshot is None
            or snapshot.account is None
            or getattr(profile, "account_class", None) is not ProviderAccountClass.CFD
        ):
            return SubmitResult(client_id, "refused", "cfd_profile_or_snapshot_missing")
        if (
            getattr(profile, "scope", None) != intent.scope
            or snapshot.scope != intent.scope
            or snapshot.account.scope != intent.scope
            or account.account_id != intent.scope.account_id
            or account.policy_id != policy.policy_id
            or account.policy_id != getattr(profile, "policy_profile_id", None)
            or policy.firm_id != getattr(profile, "firm_id", None)
            or policy.program_id != getattr(profile, "program_id", None)
            or policy.jurisdiction != getattr(profile, "jurisdiction", None)
            or policy.platform != getattr(profile, "platform", None)
        ):
            return SubmitResult(client_id, "refused", "cfd_account_or_policy_mismatch")
        if (
            account.balance_cents != snapshot.account.balance_cents
            or account.equity_cents != snapshot.account.equity_cents
            or account.observed_at_ns != snapshot.account.source_ns
            or now_ns < snapshot.as_of_ns
            or now_ns - snapshot.as_of_ns > self.max_heartbeat_gap_ns
        ):
            return SubmitResult(client_id, "refused", "cfd_reconciled_account_required")
        cursor = oms.latest_reconciliation_event_watermark(snapshot.request_id)
        if cursor is None or account.state_cursor != cursor:
            return SubmitResult(client_id, "refused", "cfd_risk_state_cursor_stale")
        if dispatch_action is DispatchAction.ENTRY:
            try:
                daily_floor, maximum_floor = cfd_loss_floors(policy, account)
            except (TypeError, ValueError):
                return SubmitResult(client_id, "refused", "cfd_loss_floors_invalid")
        else:
            daily_floor, maximum_floor = 0, 0
        capacity = max(0, account.equity_cents - max(daily_floor, maximum_floor))
        outstanding = oms.outstanding_risk_cents()
        if dispatch_action is DispatchAction.ENTRY:
            if (
                type(reserved_risk_cents) is not int
                or reserved_risk_cents <= 0
                or outstanding + reserved_risk_cents > capacity
            ):
                return SubmitResult(client_id, "refused", "cfd_risk_reservation_exceeds_capacity")
            reservation = reserved_risk_cents
            total_limit = capacity
        else:
            if reserved_risk_cents not in (None, 0):
                return SubmitResult(client_id, "refused", "cfd_safety_action_has_entry_reservation")
            reservation = 0
            total_limit = max(1, outstanding)
        quote = self.state.latest_quote.get(intent.symbol)
        decision = (
            self.gate.check(intent, quote, now_ns, cfd_account=account)
            if dispatch_action is DispatchAction.ENTRY
            else self.gate.check_safety_action(intent, quote, now_ns, dispatch_action)
        )
        if not decision.admitted:
            if self.gate.account_breached:
                oms.record_gate_breach("max_loss", account.equity_cents)
            elif self.gate.breached:
                oms.record_gate_breach("daily_loss", account.equity_cents)
            return SubmitResult(client_id, "refused", decision.reason)
        if snapshot.account is None:
            return SubmitResult(client_id, "refused", "cfd_account_snapshot_missing")
        binding = CfdAdmissionBinding(
            policy_id=policy.policy_id,
            policy_identity_sha256=policy.identity_sha256,
            state_cursor=account.state_cursor,
            reconciliation_request_id=snapshot.request_id,
            snapshot_as_of_ns=snapshot.as_of_ns,
            account_balance_cents=account.balance_cents,
            account_equity_cents=account.equity_cents,
            account_observed_at_ns=account.observed_at_ns,
            daily_reset_session_id=account.daily_reset_session_id,
            daily_balance_anchor_cents=account.daily_balance_anchor_cents,
            daily_equity_anchor_cents=account.daily_equity_anchor_cents,
            maximum_balance_anchor_cents=account.maximum_balance_anchor_cents,
            maximum_equity_anchor_cents=account.maximum_equity_anchor_cents,
            daily_floor_cents=daily_floor,
            maximum_floor_cents=maximum_floor,
            decision_ns=now_ns,
            provider_profile_identity_sha256=self.provider_profile_identity_sha256,
        )
        try:
            oms.record_intent(
                intent,
                self.run_id,
                reserved_risk_cents=reservation,
                max_total_risk_cents=total_limit,
                admission_binding=binding,
            )
            dispatch = oms.dispatch(client_id, f"submit:{client_id}", self.broker.submit)
            self._load_durable_state()
        except RiskReservationLimitError:
            return SubmitResult(client_id, "refused", "cfd_total_risk_limit")
        except _DATABASE_ORDER_ERRORS:
            self.gate.halt()
            return SubmitResult(
                client_id, "unacknowledged", "cfd_durable_dispatch_refused_or_unknown"
            )
        if dispatch.state in {OrderState.UNKNOWN, OrderState.INTENT}:
            self.gate.halt()
            return SubmitResult(client_id, "unacknowledged", dispatch.state.value)
        self.gate.record_sent(now_ns)
        self.state.positions_reconciled = False
        return SubmitResult(
            client_id, dispatch.state.value, broker_order_id=dispatch.broker_order_id
        )

    def cancel(self, client_order_id: str) -> None:
        """Cancel an open order. A broker error halts the runtime, since the order state is unknown.

        Args:
            client_order_id: Local identifier of the order.

        Raises:
            KeyError: If the order is not known to the runtime.
        """
        if self._closed:
            return
        if self.oms is not None:
            try:
                self.oms.cancel(client_order_id, f"cancel:{client_order_id}", self.broker.cancel)
                self._load_durable_state()
            except _DATABASE_ORDER_ERRORS:
                self.gate.halt()
            return
        order = self.state.orders[client_order_id]
        if order.broker_order_id is None:
            raise KeyError(f"{client_order_id} has no broker order id yet")
        if order.state in TERMINAL | {OrderState.PENDING_CANCEL, OrderState.UNKNOWN}:
            return
        self.log.append("cancel_requested", {"client_order_id": client_order_id})
        order.transition(OrderState.PENDING_CANCEL)
        try:
            self.broker.cancel(order.broker_order_id)
        except BrokerError as exc:
            self.log.append(
                "cancel_failed", {"client_order_id": client_order_id, "reason": str(exc)}
            )
            order.transition(OrderState.UNKNOWN)
            self.state.operator_halt_required = True
            self.gate.halt()

    def process(
        self, now_ns: int, *, snapshot: BrokerSnapshot | None = None
    ) -> ReconciliationReport | None:
        """Poll the broker, apply its reports, check the heartbeat, and reconcile positions.

        Args:
            now_ns: Current local time in UTC nanoseconds.
            snapshot: Account-scoped evidence required for the durable runtime.

        Returns:
            The reconciliation report when the broker answered, or None when it did not.

        Updates quotes, order and position state, risk latches, event log, and
        gate halt state from the broker response.
        """
        if self._closed:
            return None
        self.state.positions_reconciled = False
        if self.oms is not None:
            return self._process_durable(now_ns, snapshot)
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
            self._apply_execution(execution, log_it=True)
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
        self.state.positions_reconciled = recon.clean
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

    def _process_durable(
        self, now_ns: int, snapshot: BrokerSnapshot | None
    ) -> ReconciliationReport | None:
        """Reconcile scoped broker evidence before enabling durable account entries.

        Args:
            now_ns: Current local time in UTC nanoseconds.
            snapshot: Account-scoped broker evidence, or ``None`` if unavailable.

        Returns:
            Reconciliation outcome, or ``None`` if evidence is missing or processing fails.
        """
        self.gate.halt()
        self._last_snapshot = None
        self.state.positions_reconciled = False
        if self.oms is None or snapshot is None:
            return ReconciliationReport(incomplete=["scoped_broker_snapshot_required"])
        try:
            for quote in self.broker.poll_quotes():
                self.state.latest_quote[quote.symbol] = quote
            result = self.oms.reconcile(
                snapshot, now_ns=now_ns, max_age_ns=self.max_heartbeat_gap_ns
            )
            self._load_durable_state()
            self.state.positions_reconciled = result.clean
            if result.clean and snapshot.account is not None:
                if self.gate.cfd_policy is None:
                    self._observe_durable_equity(snapshot.account.equity_cents)
                heartbeat_ok = 0 <= now_ns - self.broker.heartbeat_ns() <= self.max_heartbeat_gap_ns
                if (
                    heartbeat_ok
                    and self.oms.entry_ready()
                    and (self.halt_switch is None or not self.halt_switch.active())
                ):
                    self._last_snapshot = snapshot
                    self.gate.resume()
            return result
        except _DATABASE_RUNTIME_ERRORS:
            return None

    def _observe_durable_equity(self, equity_cents: int) -> None:
        """Latch daily or account floors in both the local gate and durable OMS.

        Args:
            equity_cents: Reconciled account equity in integer cents.

        Returns:
            ``None``; persists a durable latch when either configured floor is breached.
        """
        if self.oms is None:
            return
        floor = self.session_start_equity_cents - self.daily_loss_limit_cents
        self.gate.observe_equity(equity_cents, floor)
        if equity_cents < floor:
            self.oms.latch_risk("daily_loss", equity_cents, floor)
        if self.max_drawdown_floor_cents is not None:
            self.gate.observe_account_equity(equity_cents, self.max_drawdown_floor_cents)
            if equity_cents < self.max_drawdown_floor_cents:
                self.oms.latch_risk("max_loss", equity_cents, self.max_drawdown_floor_cents)

    def operator_resume(self, reason: str = "operator_confirmed") -> None:
        """Clear an operator-required halt after manual verification.

        Args:
            reason: Audit reason recorded with the ``operator_resumed`` log event.
        """
        if self.oms is not None or self._closed:
            return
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

        Returns:
            ``None``; updates the order projection or records an orphan/violation event.
        """
        order = self.state.orders.get(report.client_order_id)
        if order is None:
            self.log.append("orphan_report", {"client_order_id": report.client_order_id})
            return
        target = REPORT_STATES.get(report.status)
        if target is None:
            self.log.append(
                "orphan_report",
                {"client_order_id": report.client_order_id, "status": report.status},
            )
            return
        record = replace(order)
        try:
            if (
                report.scope != order.intent.scope
                or order.broker_order_id not in (None, report.broker_order_id)
                or self.state.broker_to_client.get(report.broker_order_id, report.client_order_id)
                != report.client_order_id
            ):
                raise OrderError("broker report order identity differs from the local order")
            applied = record.apply_status(
                target, report.sequence, report.reason, epoch=report.epoch
            )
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
                    "epoch": report.epoch,
                    "reason": report.reason,
                    "broker_order_id": report.broker_order_id,
                },
            )
            record.broker_order_id = report.broker_order_id
            self.state.broker_to_client[report.broker_order_id] = report.client_order_id
            self.state.orders[report.client_order_id] = record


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
    return asdict(execution)
