"""Scoped, idempotent paper tickets shared by Studio execution controls."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from threading import RLock, local
from typing import Any, Literal, cast

from artifacts.invariants import require, require_present

from .copy_trader import CopyTraderManager
from .instruments import is_on_price_tick, paper_instrument_terms, supports_paper_instrument
from .market_feed import get_binance_tick_size
from .paper_store import ConfiguredPaperStore, PaperControlStore
from .replay import StudioAccountRegistry


class PaperTicketService:
    """Serialize account-scoped paper commands and retain their execution receipts."""

    def __init__(self, quantity_step: float | None) -> None:
        """Initialize the paper ticket service with the configured quantity increment.

        Args:
            quantity_step: Minimum permitted increment for paper order quantities.
        """
        self.quantity_step = quantity_step
        self.lock = RLock()
        self.control_gate: Any = None
        self.control: Any = None
        self.configured_store: Any = None
        self.registry: Any = None
        self.copy_manager: CopyTraderManager | None = None
        self._copy_authority = object()
        self._copy_local = local()
        self._receipts: dict[str, tuple[str, dict[str, Any]]] = {}

    def control_scope(self) -> Any:
        """Hold the durable entry gate for direct and HTTP ticket callers.

        Returns:
            Context holding the durable paper control gate.
        """
        return (
            self.control_gate.locked(self.control)
            if self.control_gate is not None
            else nullcontext()
        )

    def entries_permitted(self, requested: bool) -> bool:
        """Combine caller restrictions with the current authoritative control state.

        Args:
            requested: Caller restriction on whether entries are permitted.

        Returns:
            Whether both caller and control gate permit entries.
        """
        if self.control is None:
            return requested
        status = self.control.status_snapshot()
        return requested and not (status["paused"] or status["flattened"])

    def require_journal(self, session: Any) -> None:
        """Prevent configured account mutations outside the durable server transaction.

        Args:
            session: Paper session whose mutations are controlled.
        """
        if session.risk_ledger is not None:
            require(
                self.configured_store is not None and self.configured_store.active,
                "configured paper transaction is required",
            )

    def bind_copy(self, copy: CopyTraderManager) -> None:
        """Bind the copy manager to this service's scoped execution authority.

        Args:
            copy: Copy trader bound to the paper ticket service.
        """
        require(
            isinstance(self.control_gate, PaperControlStore)
            and copy._store is not None
            and self.control_gate.root == copy._store.repo_root / "logs/studio/paper",
            "Studio copy ledger and control must share a repository root",
        )
        copy.bind_entry_authority(self._copy_authority, self._copy_entry_guard)
        copy._bind_transaction(self._copy_authority, self)
        self.copy_manager = copy
        if copy._principal_state is not None:
            require(self.registry is not None, "paper account registry is required")
            self.registry.restore_demo_state(copy._principal_state["registry"])
            if self.configured_store is not None and self.configured_store.created:
                self.registry.active_account_id = self.configured_store.session.account_id
            self._receipts.update(
                {key: tuple(value) for key, value in copy._principal_state["receipts"].items()}
            )
        elif copy._open_positions:
            require(
                self.configured_store is not None
                and all(
                    position.get("source_account_id") == self.configured_store.session.account_id
                    for position in copy._open_positions.values()
                ),
                "copy principal ledger is missing; operator recovery required",
            )

    def _copy_write_guard(self) -> None:
        """Require the root's real control lock and configured journal for ledger writes."""
        gate = self.control_gate
        require(
            isinstance(gate, PaperControlStore) and gate.in_scope,
            "paper control scope is required",
        )
        copy = require_present(self.copy_manager, "Studio copy manager is required")
        if copy._store is not None:
            require(
                gate.root == copy._store.repo_root / "logs/studio/paper",
                "copy ledger and paper control roots differ",
            )
        if (gate.root / "configured.provisioned.json").exists():
            require(
                isinstance(self.configured_store, ConfiguredPaperStore)
                and self.configured_store.root == gate.root
                and gate.binding
                == {
                    "config_sha256": self.configured_store.identity,
                    "execution_namespace": self.configured_store.session.execution_namespace,
                }
                and self.configured_store.active,
                "configured paper transaction is required",
            )
        elif self.configured_store is not None:
            require(self.configured_store.active, "configured paper transaction is required")

    def _anchor_copy_ledger(self, ledger_id: str) -> None:
        """Bind copy provisioning to durable control and configured identities.

        Args:
            ledger_id: Durable copy ledger identifier.
        """
        self._copy_write_guard()
        if self.configured_store is not None:
            self.configured_store.bind_copy_ledger(ledger_id)
        self.control_gate.bind_copy_ledger(ledger_id)

    def require_resume_ready(self) -> None:
        """Require a current copy ledger and journal before reopening entries."""
        require(
            self.control_gate is not None and self.control_gate.in_scope,
            "paper control scope is required",
        )
        copy = require_present(self.copy_manager, "Studio copy manager is required")
        copy._check_revision()
        copy._require_mutation()

    def complete_flatten(self) -> None:
        """Clear the flatten intent only after all principal and copy positions close."""
        require(
            self.control_gate is not None and self.control_gate.in_scope,
            "paper control scope is required",
        )
        require(
            self.registry is not None and self.copy_manager is not None,
            "Studio paper state is required",
        )
        copy = require_present(self.copy_manager, "Studio copy manager is required")
        registry = require_present(self.registry, "paper account registry is required")
        copy._require_mutation()
        for session in registry.sessions():
            self.require_journal(session)
            require(
                not session.open_position and not session.pending_orders, "paper positions remain"
            )
        require(not copy.status()["open_positions"], "copy positions remain")
        with self.control._lock:
            self.control.flatten_pending = False

    @contextmanager
    def _copy_transaction(self) -> Any:
        """Stage principal, receipt and copy changes as one paper transaction.

        Yields:
            Context yielding the atomic copy transaction commit callback.
        """
        copy = require_present(self.copy_manager, "Studio copy manager is required")
        registry = require_present(self.registry, "paper account registry is required")
        with copy._transaction(self._copy_authority) as publish:
            saved = registry.transaction_snapshot()
            receipts = deepcopy(self._receipts)
            committed = False

            def commit() -> None:
                """Publish the staged principal and copy state in the same transaction."""
                nonlocal committed
                demo = registry.demo_state()
                ids = set(demo["accounts"])
                principal_state = {
                    "registry": demo,
                    "receipts": {
                        key: value
                        for key, value in self._receipts.items()
                        if json.loads(value[0]).get("account_id") in ids
                    },
                }
                copy._stage_principals(json.loads(json.dumps(principal_state, allow_nan=False)))
                if self.configured_store is not None and self.configured_store.active:
                    checkpoint = self.configured_store.copy_checkpoint()
                    if checkpoint is not None:
                        copy._stage_configured_checkpoint(checkpoint)
                publish()
                committed = True

            try:
                yield commit
            finally:
                if not committed:
                    registry.restore_transaction(saved)
                    self._receipts = receipts

    def _require_copy_transaction(self, copy: CopyTraderManager | None) -> None:
        """Check copy ownership and scope before changing a principal or its followers.

        Args:
            copy: Copy trader bound to the paper ticket service.
        """
        if copy is not None:
            require(
                self.copy_manager is None or copy is self.copy_manager, "unknown paper copy manager"
            )
            copy._require_mutation()

    def _copy_entry_guard(self, source_account_id: str) -> None:
        """Require the active scoped principal before opening a copy entry.

        Args:
            source_account_id: Paper principal owning the copy entry.
        """
        require(
            getattr(self._copy_local, "source", None) == source_account_id,
            "copy entry requires a scoped principal ticket",
        )
        require(
            self.control_gate is not None and self.control_gate.in_scope,
            "copy entry requires the paper control scope",
        )
        require(self.entries_permitted(True), "new paper entries are paused")
        if (
            self.configured_store is not None
            and source_account_id == self.configured_store.session.account_id
        ):
            self.require_journal(self.configured_store.session)

    def _copy_position(self, session: Any, copy: CopyTraderManager, symbol: str) -> dict[str, Any]:
        """Issue one copy entry from the registered principal and current scope.

        Args:
            session: Paper session whose mutations are controlled.
            copy: Copy trader bound to the paper ticket service.
            symbol: Instrument symbol for the paper or market-data operation.

        Returns:
            Copy receipt for the active principal.
        """
        require(
            self.copy_manager is None or copy is self.copy_manager, "unknown paper copy manager"
        )
        if self.registry is not None:
            require(
                self.registry.session(session.account_id) is session, "unknown principal session"
            )
        self.require_journal(session)
        pos = session.open_position
        require(
            pos is not None and session.instrument_symbol == symbol,
            "an active principal position is required",
        )
        self._copy_local.source = session.account_id
        try:
            return copy.fanout_order(
                symbol=symbol,
                side=pos.side,
                qty=pos.qty,
                entry_price=pos.entry_price,
                stop_price=pos.bracket.stop_price,
                target_price=pos.bracket.target_price,
                include_leader=False,
                request_id=f"principal:{session.execution_namespace}:{pos.trade_id}",
                source_account_id=session.account_id,
                source_point_value=pos.point_value,
                _authority=self._copy_authority,
            )
        finally:
            self._copy_local.source = None

    def mirror_position(
        self,
        session: Any,
        copy: CopyTraderManager | None,
        *,
        symbol: str,
        request_id: str,
        previous_trade_id: int | None,
        fraction: float = 1.0,
    ) -> dict[str, Any] | None:
        """Mirror a changed paper position without repeating or altering its principal.

        Args:
            session: Paper session whose mutations are controlled.
            copy: Copy trader bound to the paper ticket service.
            symbol: Instrument symbol for the paper or market-data operation.
            request_id: Idempotency identifier for the paper request.
            previous_trade_id: Identifier of the principal position before the change.
            fraction: Fraction of the open position to close.

        Returns:
            Copy adjustment receipt, or None when no adjustment is required.
        """
        if copy is None:
            return None
        self._require_copy_transaction(copy)
        if self.control_gate is not None:
            require(self.control_gate.in_scope, "paper control scope is required")
        self.require_journal(session)
        current = session.open_position
        current_id = current.trade_id if current is not None else None
        results: dict[str, Any] = {}
        try:
            with copy._savepoint():
                if previous_trade_id != current_id:
                    if previous_trade_id is not None:
                        closed = next(
                            (
                                trade
                                for trade in reversed(session.trades)
                                if trade.trade_id == previous_trade_id
                            ),
                            None,
                        )
                        price = (
                            float(closed.exit_price)
                            if closed is not None
                            else float(session.last_price)
                        )
                        results["close"] = copy.close_source(session.account_id, price=price)
                    if current is not None and copy.auto_mirror_enabled:
                        results["open"] = self._copy_position(session, copy, symbol)
                elif fraction < 1:
                    results["close"] = copy.close_source(
                        session.account_id, price=float(session.last_price), fraction=fraction
                    )
                elif current is not None and session.last_price > 0:
                    marked = copy.mark_source(session.account_id, price=float(session.last_price))
                    if marked:
                        results["mark"] = marked
        except Exception as exc:
            results["status"] = "failed"
            results["reason"] = str(exc)
        return results or None

    def copy_principal(
        self,
        payload: Mapping[str, Any],
        *,
        registry: StudioAccountRegistry,
        symbol: str,
        copy: CopyTraderManager,
        entries_allowed: bool,
    ) -> dict[str, Any]:
        """Copy only the active, already executed principal through the same receipt path.

        Args:
            payload: Validated copy request for the executed principal.
            registry: Account registry used to resolve the paper principal.
            symbol: Instrument symbol for the paper or market-data operation.
            copy: Copy trader bound to the paper ticket service.
            entries_allowed: Whether the caller currently permits new paper entries.

        Returns:
            Receipt for copying the executed principal.
        """
        with self.lock, self.control_scope():
            require(
                self.registry is None or registry is self.registry, "unknown paper account registry"
            )
            require(
                self.copy_manager is None or copy is self.copy_manager,
                "Studio copy manager is required",
            )
            require(self.entries_permitted(entries_allowed), "new paper entries are paused")
            require(
                payload.get("account_id") == registry.active_account_id
                and payload.get("symbol") == symbol,
                "active account or symbol changed",
            )
            session = registry.active_session()
            self.require_journal(session)
            pos = session.open_position
            require(
                pos is not None and session.instrument_symbol == symbol,
                "an active principal position is required",
            )
            return self._copy_position(session, copy, symbol)

    def execute(
        self,
        payload: Mapping[str, Any],
        *,
        registry: StudioAccountRegistry,
        symbol: str,
        candles: Sequence[Mapping[str, Any]],
        copy: CopyTraderManager | None,
        entries_allowed: bool = True,
    ) -> dict[str, Any]:
        """Execute a validated paper command once against the currently selected account.

        Args:
            payload: Validated paper command to execute.
            registry: Account registry used to resolve the paper principal.
            symbol: Instrument symbol for the paper or market-data operation.
            candles: Ordered chart candles available to paper replay.
            copy: Copy trader bound to the paper ticket service.
            entries_allowed: Whether the caller currently permits new paper entries.

        Returns:
            Paper command receipt and account outcome.
        """
        with self.lock, self.control_scope():
            require(
                self.registry is None or registry is self.registry, "unknown paper account registry"
            )
            require(
                self.copy_manager is None or copy is self.copy_manager,
                "Studio copy manager is required",
            )
            request_id = str(payload.get("request_id", ""))
            require(bool(request_id) and len(request_id) <= 128, "ticket request ID is required")
            require(
                payload.get("account_id") == registry.active_account_id, "active account changed"
            )
            require(payload.get("symbol") == symbol, "active symbol changed")
            fingerprint = json.dumps(dict(payload), sort_keys=True, allow_nan=False)
            if request_id in self._receipts:
                previous, receipt = self._receipts[request_id]
                require(previous == fingerprint, "ticket request ID reused with different content")
                return deepcopy(receipt)
            action = str(payload.get("action", ""))
            require(
                self.entries_permitted(entries_allowed)
                or action not in ("open", "pending", "reverse"),
                "new paper entries are paused",
            )
            session = registry.active_session()
            self.require_journal(session)
            self._require_copy_transaction(copy)
            previous_trade_id = session.open_position.trade_id if session.open_position else None
            require(
                not (session.open_position or session.pending_orders)
                or session.instrument_symbol == symbol,
                "paper positions belong to another symbol",
            )
            idx = int(payload.get("bar_idx", -1))
            require(0 <= idx < len(candles), "a current chart quote is required")
            require(idx == session.cursor_idx, "chart cursor changed; refresh the ticket")
            bar = candles[idx]
            quote = float(payload.get("quote_price", 0))
            require(
                math.isfinite(quote)
                and quote > 0
                and math.isclose(quote, float(bar["close"]), rel_tol=0, abs_tol=0.0001),
                "chart quote changed; refresh the ticket",
            )
            source = (session.feed_identity or {}).get("actual_source", "")
            tick = paper_instrument_terms(source, symbol, self.quantity_step or 0.01).tick_size
            if source == "binance" and action in ("open", "pending", "brackets", "move"):
                require(
                    supports_paper_instrument(source, symbol), "paper instrument is unsupported"
                )
                tick = get_binance_tick_size(symbol)
                require(tick is not None, "instrument tick size is unavailable")
            if action in ("open", "pending"):
                require(
                    self.quantity_step is not None and self.quantity_step > 0,
                    "paper quantity step is unavailable",
                )
                quantity_step = require_present(
                    self.quantity_step, "paper quantity step is unavailable"
                )
                require(
                    supports_paper_instrument(source, symbol), "paper instrument is unsupported"
                )
                terms = paper_instrument_terms(source, symbol, quantity_step)
                point_value = terms.point_value if session.risk_ledger is None else None
                step_value = terms.quantity_step if session.risk_ledger is None else quantity_step
                try:
                    qty, step = Decimal(str(payload["qty"])), Decimal(str(step_value))
                    require(
                        qty.is_finite() and qty > 0 and qty % step == 0,
                        "quantity is outside the configured step",
                    )
                except (KeyError, InvalidOperation) as exc:
                    raise ValueError("invalid paper quantity") from exc
                raw_side = str(payload["side"])
                require(raw_side in ("long", "short"), "invalid paper side")
                side = cast(Literal["long", "short"], raw_side)
                require(symbol.upper() not in session.blocked_symbols, "symbol is blocked")
                entry = float(payload["entry_price"])
                sl, tp = float(payload["stop_price"]), float(payload["target_price"])
                require(
                    all(math.isfinite(x) and x > 0 for x in (entry, sl, tp)),
                    "invalid ticket prices",
                )
                require(
                    all(is_on_price_tick(x, tick) for x in (entry, sl, tp)),
                    "ticket price is outside the instrument tick",
                )
                require(
                    sl < entry < tp if side == "long" else tp < entry < sl,
                    "invalid bracket direction",
                )
                session.bind_instrument(symbol)
                if action == "open":
                    require(
                        math.isclose(entry, quote, rel_tol=0, abs_tol=0.0001),
                        "market quote changed",
                    )
                    snap = session.place_manual_order(
                        side=side,
                        bar_idx=idx,
                        entry_time=int(bar["time"]),
                        entry_price=entry,
                        stop_price=sl,
                        target_price=tp,
                        qty=float(qty),
                        point_value=point_value if point_value != 1 else None,
                    )
                else:
                    kind = str(payload["order_type"])
                    require(kind in ("limit", "stop"), "invalid pending type")
                    require(
                        (entry <= quote if side == "long" else entry >= quote)
                        if kind == "limit"
                        else (entry >= quote if side == "long" else entry <= quote),
                        "pending price is on the wrong side of quote",
                    )
                    snap = session.place_pending_order(
                        side=side,
                        order_type=cast(Literal["limit", "stop"], kind),
                        trigger_price=entry,
                        stop_price=sl,
                        target_price=tp,
                        qty=float(qty),
                        point_value=point_value if point_value != 1 else None,
                    )
                session.instrument_symbol = symbol
            elif action == "close":
                snap = session.close_open_position(
                    bar_idx=idx, exit_time=int(bar["time"]), exit_price=quote
                )
            elif action == "reverse":
                snap = session.reverse_open_position(
                    bar_idx=idx, timestamp=int(bar["time"]), price=quote
                )
            elif action == "breakeven":
                snap = session.move_stop_to_breakeven()
            elif action == "scale":
                require(session.open_position is not None, "no open position for partial close")
                position = require_present(
                    session.open_position, "no open position for partial close"
                )
                require(
                    self.quantity_step is not None and self.quantity_step > 0,
                    "paper quantity step is unavailable",
                )
                default_step = require_present(
                    self.quantity_step, "paper quantity step is unavailable"
                )
                terms = paper_instrument_terms(source, symbol, default_step)
                step = Decimal(
                    str(default_step if session.risk_ledger is not None else terms.quantity_step)
                )
                fraction = Decimal(str(payload["fraction"]))
                require(fraction.is_finite() and 0 < fraction < 1, "invalid scale fraction")
                total = Decimal(str(position.qty))
                closed = total * fraction
                require(
                    closed % step == 0 and (total - closed) % step == 0,
                    "scaled quantities are outside the configured step",
                )
                snap = session.partial_close_open_position(
                    fraction=float(fraction),
                    bar_idx=idx,
                    exit_time=int(bar["time"]),
                    exit_price=quote,
                )
            elif action == "brackets":
                require(
                    all(
                        is_on_price_tick(float(payload[key]), tick)
                        for key in ("stop_price", "target_price")
                        if payload.get(key) is not None
                    ),
                    "ticket price is outside the instrument tick",
                )
                snap = session.update_open_brackets(
                    stop_price=payload.get("stop_price"), target_price=payload.get("target_price")
                )
            elif action == "cancel":
                snap = session.cancel_pending_order(str(payload["order_id"]))
            elif action == "cancel_all":
                snap = session.cancel_all_pending_orders()
            elif action == "move":
                order = next(
                    (
                        o
                        for o in session.pending_orders
                        if o["order_id"] == str(payload["order_id"])
                    ),
                    None,
                )
                order = require_present(order, "pending order not found")
                trigger = float(payload["trigger_price"])
                require(math.isfinite(trigger) and trigger > 0, "invalid pending price")
                require(
                    is_on_price_tick(trigger, tick), "ticket price is outside the instrument tick"
                )
                require(
                    (trigger <= quote if order["side"] == "long" else trigger >= quote)
                    if order["order_type"] == "limit"
                    else (trigger >= quote if order["side"] == "long" else trigger <= quote),
                    "pending price is on the wrong side of quote",
                )
                snap = session.update_pending_order(str(payload["order_id"]), trigger_price=trigger)
            else:
                raise ValueError("unknown paper ticket action")
            # Record the principal before any optional follower processing.
            self._receipts[request_id] = (fingerprint, snap)
            mirror_receipt = self.mirror_position(
                session,
                copy,
                symbol=symbol,
                request_id=request_id,
                previous_trade_id=previous_trade_id,
                fraction=float(payload["fraction"]) if action == "scale" else 1.0,
            )
            if (
                action in ("brackets", "breakeven")
                and copy is not None
                and session.open_position is not None
            ):
                bracket = session.open_position.bracket
                try:
                    with copy._savepoint():
                        mirror_receipt = {
                            "brackets": copy.update_source_brackets(
                                session.account_id,
                                stop=bracket.stop_price,
                                target=bracket.target_price,
                            )
                        }
                except Exception as exc:
                    mirror_receipt = {"status": "failed", "reason": str(exc)}
            if mirror_receipt:
                snap["copy_receipt"] = mirror_receipt
            return deepcopy(snap)
