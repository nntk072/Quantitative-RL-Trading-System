"""Crash-aware persistence for the configured Studio paper account."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from datetime import date
from pathlib import Path
from typing import IO, Any, cast

from artifacts.atomic import (
    exclusive_file_lock,
    fsync_directory,
    lock_file_handle,
    unlock_file_handle,
    write_json_atomic,
)
from artifacts.invariants import require, require_present
from live.control_plane.api import ControlPlaneController
from trading.orders.execution_algos import OcoBracketState

from .replay import StudioPaperSession, TradeRecord, _OpenPosition


def _digest(value: Any) -> str:
    """Hash canonical JSON for the persisted paper state.

    Args:
        value: Input value to parse, hash, or redact.

    Returns:
        Hexadecimal SHA-256 of the canonical state.
    """
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


_INITIAL_LOCK_MARKER = b"qrl-paper-initializing-v1\n"


@contextmanager
def _initialization_lock(path: Path) -> Iterator[tuple[IO[bytes], bool]]:
    """Create a marked lock atomically before first provisioning.

    An existing unmarked lock never authorizes recreation of missing state.

    Args:
        path: Persistent lock shared with ordinary paper transactions.

    Yields:
        Locked file and whether first provisioning is in progress.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fd, name = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(_INITIAL_LOCK_MARKER)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(name, path)
                fsync_directory(path.parent)
            except FileExistsError:
                pass
        finally:
            Path(name).unlink()
    with path.open("a+b") as handle:
        lock_file_handle(handle, non_blocking=True)
        try:
            handle.seek(0)
            yield handle, handle.read() == _INITIAL_LOCK_MARKER
        finally:
            unlock_file_handle(handle)


def _finish_initialization_lock(handle: IO[bytes]) -> None:
    """Retire the first-provisioning marker on the locked inode.

    Args:
        handle: Locked persistent file.
    """
    handle.seek(0)
    handle.truncate()
    handle.flush()
    os.fsync(handle.fileno())


class ConfiguredPaperStore:
    """Persist one policy-bound ledger and fail closed after an interrupted mutation."""

    def __init__(self, root: Path, config: Any, session: StudioPaperSession, tickets: Any) -> None:
        """Bind the configured paper ledger to its policy and ticket service.

        Args:
            root: Repository root containing the registered artifacts.
            config: Configuration or configuration path for the registered operation.
            session: Paper session whose mutations are controlled.
            tickets: Paper ticket service associated with the configured ledger.
        """
        from threading import local

        from omegaconf import OmegaConf

        self.root = root / "logs/studio/paper"
        self.path = self.root / "configured.json"
        self.intent = self.root / "configured.pending.json"
        self.lock_path = self.root / "configured.lock"
        self.provision = self.root / "configured.provisioned.json"
        self.initializing = self.root / "configured.initializing.json"
        self.identity = _digest(OmegaConf.to_container(config, resolve=True))
        self.session = session
        self.tickets = tickets
        self.generation = 0
        self.created = False
        self._local = local()
        existing_lock = self.lock_path.exists()
        with _initialization_lock(self.lock_path) as (lock_handle, initial_lock):
            if self.initializing.exists():
                self._resume_initialization()
                self.created = True
            if not self.path.exists():
                require(
                    (not existing_lock or initial_lock)
                    and not self.provision.exists()
                    and not self.intent.exists(),
                    "configured paper ledger is missing; operator recovery required",
                )
                self.generation = 1
                payload = self._payload()
                self.generation = 0
                write_json_atomic(
                    self.initializing,
                    {
                        "schema": "configured-paper-init-v1",
                        "payload": payload,
                        "sha256": _digest(payload),
                    },
                    default=None,
                    new_file_mode=0o600,
                )
                self._resume_initialization()
                self.created = True
            elif self.provision.exists():
                self._verify_provision()
            if self.intent.exists():
                intent = json.loads(self.intent.read_text())
                require(
                    self.path.exists()
                    and intent.get("config_sha256") == self.identity
                    and (
                        self._read()["generation"] == intent.get("generation", -2) + 1
                        or (
                            intent.get("schema") == "configured-paper-intent-v2"
                            and self._read()["generation"] == intent.get("generation")
                            and bool(intent.get("transaction_id"))
                            and bool(intent.get("copy_revision"))
                        )
                    ),
                    "interrupted configured paper mutation requires operator recovery",
                )
                if self._read()["generation"] == intent["generation"] + 1:
                    self.intent.unlink()
                    fsync_directory(self.root)
            if self.path.exists():
                self._restore()
                if not self.provision.exists():
                    write_json_atomic(
                        self.provision,
                        {
                            "schema": "configured-paper-provision-v1",
                            "config_sha256": self.identity,
                            "execution_namespace": session.execution_namespace,
                        },
                        default=None,
                        new_file_mode=0o600,
                    )
            else:
                self._save()
            if initial_lock:
                _finish_initialization_lock(lock_handle)

    def _resume_initialization(self) -> None:
        """Publish only the initial state recorded before provisioning began."""
        journal = json.loads(self.initializing.read_text())
        payload = journal["payload"]
        namespace = payload["session"]["execution_namespace"]
        provision = {
            "schema": "configured-paper-provision-v1",
            "config_sha256": self.identity,
            "execution_namespace": namespace,
        }
        require(
            journal.get("schema") == "configured-paper-init-v1"
            and journal.get("sha256") == _digest(payload)
            and payload.get("schema") == "configured-paper-v1"
            and payload.get("config_sha256") == self.identity
            and payload.get("generation") == 1
            and isinstance(namespace, str)
            and uuid.UUID(namespace).hex == namespace
            and not self.intent.exists(),
            "configured paper initialization mismatch",
        )
        if self.provision.exists():
            require(
                json.loads(self.provision.read_text()) == provision,
                "configured paper initialization changed",
            )
        if self.path.exists():
            require(self._read() == payload, "configured paper initialization changed")
        if not self.provision.exists():
            write_json_atomic(self.provision, provision, default=None, new_file_mode=0o600)
        if not self.path.exists():
            write_json_atomic(
                self.path,
                {"payload": payload, "sha256": journal["sha256"]},
                default=None,
                new_file_mode=0o600,
            )

    def _verify_provision(self) -> None:
        """Require the durable provisioning identity to match the existing ledger."""
        require(
            self.provision.exists() and self.path.exists(),
            "configured paper ledger is missing; operator recovery required",
        )
        provision = json.loads(self.provision.read_text())
        require(
            provision.get("schema") == "configured-paper-provision-v1"
            and provision.get("config_sha256") == self.identity
            and provision.get("execution_namespace")
            == self._read()["session"]["execution_namespace"],
            "configured paper provisioning identity mismatch",
        )

    def bind_copy_ledger(self, ledger_id: str) -> None:
        """Anchor the copy ledger to the configured account before its first publication.

        Args:
            ledger_id: Durable copy ledger identifier.
        """
        require(self.active, "configured paper transaction is required")
        self._verify_provision()
        provision = json.loads(self.provision.read_text())
        require(
            provision.get("copy_ledger_id", ledger_id) == ledger_id, "copy ledger identity mismatch"
        )
        if "copy_ledger_id" not in provision:
            write_json_atomic(
                self.provision,
                {**provision, "copy_ledger_id": ledger_id},
                default=None,
                new_file_mode=0o600,
            )

    def _payload(self) -> dict[str, Any]:
        """Serialize the configured account and its risk ledger.

        Returns:
            Serializable configured account and risk state.
        """
        s = self.session
        ledger = require_present(s.risk_ledger, "configured risk ledger is required")
        account = asdict(ledger.account)
        sid = ledger.session_id
        return {
            "schema": "configured-paper-v1",
            "config_sha256": self.identity,
            "generation": self.generation,
            "account": account,
            "session_id": {"date": sid.isoformat()} if isinstance(sid, date) else sid,
            "breaches": ledger.breaches,
            "events": ledger.events,
            "cycle": ledger.cycle,
            "session": {
                key: getattr(s, key)
                for key in (
                    "balance",
                    "peak_equity",
                    "realized_pnl_usd",
                    "last_price",
                    "cursor_idx",
                    "_last_replay_idx",
                    "_last_replay_bar",
                    "trailing_distance",
                    "lockout_active",
                    "lockout_reason",
                    "breach_type",
                    "next_trade_id",
                    "_next_pending_id",
                    "instrument_symbol",
                    "feed_identity",
                    "feed_bar_count",
                    "chart_cache",
                    "execution_namespace",
                    "commission_per_unit",
                    "spread_points",
                    "slippage_points",
                    "pending_orders",
                    "order_rejections",
                    "equity_curve",
                    "account_name",
                    "account_preset",
                    "max_position_size",
                    "blocked_symbols",
                    "allowed_hours_utc",
                    "timed_lockout_until_utc",
                    "dll_action",
                    "lock_on_profit_target",
                )
            },
            "position": asdict(s.open_position) if s.open_position else None,
            "trades": [asdict(t) for t in s.trades],
            "receipts": {
                key: value
                for key, value in self.tickets._receipts.items()
                if json.loads(value[0]).get("account_id") == s.account_id
            },
        }

    def _save(self) -> None:
        """Publish a checksummed configured paper ledger atomically."""
        self.generation += 1
        payload = self._payload()
        write_json_atomic(
            self.path,
            {"payload": payload, "sha256": _digest(payload)},
            default=None,
            new_file_mode=0o600,
        )

    def _read(self) -> dict[str, Any]:
        """Read and authenticate the configured paper ledger.

        Returns:
            Verified persisted paper state.
        """
        envelope = json.loads(self.path.read_text())
        payload = envelope["payload"]
        require(envelope["sha256"] == _digest(payload), "configured paper ledger checksum mismatch")
        require(
            payload["schema"] == "configured-paper-v1"
            and payload["config_sha256"] == self.identity,
            "configured paper ledger policy changed; operator recovery required",
        )
        return cast(dict[str, Any], payload)

    def _restore(self) -> None:
        """Restore the configured session from its policy-bound ledger."""
        p = self._read()
        s = self.session
        ledger = require_present(s.risk_ledger, "configured risk ledger is required")
        require(
            p["account"]["initial_balance"] == ledger.initial
            and p["account"]["policy_mode"] == ledger.policy.mode,
            "configured account identity mismatch",
        )
        for field in fields(ledger.account):
            value = p["account"][field.name]
            if isinstance(value, (float, int)):
                require(math.isfinite(value), "invalid configured account value")
            setattr(ledger.account, field.name, value)
        sid = p["session_id"]
        ledger.session_id = date.fromisoformat(sid["date"]) if isinstance(sid, dict) else sid
        require(set(p["breaches"]) == {"daily", "maximum", "trailing"}, "invalid breach state")
        ledger.breaches = p["breaches"]
        ledger.events = p["events"]
        ledger.cycle = p["cycle"]
        for key, value in p["session"].items():
            require(key in self._payload()["session"], "unknown configured session field")
            setattr(
                s, key, tuple(value) if key == "_last_replay_bar" and value is not None else value
            )
        s.trades = [TradeRecord(**row) for row in p["trades"]]
        pos = p["position"]
        s.open_position = None
        if pos:
            bracket = pos.pop("bracket")
            entry = float(pos["entry_price"])
            direction = bracket["direction"]
            base = OcoBracketState(entry, entry - direction, entry + direction, direction)
            for key, value in bracket.items():
                setattr(base, key, value)
            s.open_position = _OpenPosition(**pos, bracket=base)
        self.tickets._receipts = {
            key: value
            for key, value in self.tickets._receipts.items()
            if json.loads(value[0]).get("account_id") != s.account_id
        }
        self.tickets._receipts.update({key: tuple(value) for key, value in p["receipts"].items()})
        self.generation = p["generation"]

    def begin(
        self,
        *,
        copy_revision: str | None = None,
        copy_ledger_id: str | None = None,
        copy_provisioned: bool = False,
    ) -> None:
        """Write a durable intent before allowing a paper mutation.

        Args:
            copy_revision: Expected copy-ledger revision for the transaction.
            copy_ledger_id: Identity of the copy ledger bound to the transaction.
            copy_provisioned: Whether the copy ledger has been provisioned.
        """
        require(not self.active, "configured paper transaction is already active")
        require(
            not self.intent.exists(),
            "interrupted configured paper mutation requires operator recovery",
        )
        self._verify_provision()
        require(
            self._read()["generation"] == self.generation,
            "configured paper ledger changed in another server",
        )
        intent: dict[str, Any] = {
            "schema": "configured-paper-intent-v1",
            "config_sha256": self.identity,
            "generation": self.generation,
        }
        if copy_revision is not None:
            require(bool(copy_ledger_id), "copy ledger identity is required")
            intent.update(
                schema="configured-paper-intent-v2",
                transaction_id=uuid.uuid4().hex,
                copy_revision=copy_revision,
                copy_ledger_id=copy_ledger_id,
                copy_provisioned=copy_provisioned,
            )
        write_json_atomic(
            self.intent,
            intent,
            default=None,
            new_file_mode=0o600,
        )
        self._local.active = True

    def copy_checkpoint(self) -> dict[str, Any] | None:
        """Return the next configured state for the atomic copy publication.

        Returns:
            Recovery checkpoint for a version two mutation, when active.
        """
        require(self.active, "configured paper transaction is required")
        intent = json.loads(self.intent.read_text())
        if intent["schema"] != "configured-paper-intent-v2":
            return None
        payload = self._payload()
        payload["generation"] = self.generation + 1
        return {
            "transaction_id": intent["transaction_id"],
            "payload": payload,
            "sha256": _digest(payload),
        }

    def recover_copy_checkpoint(self, state: Any, revision: str) -> None:
        """Resolve an interrupted mutation under the control and configured locks.

        Args:
            state: Persisted copy ledger, if present.
            revision: Current copy ledger digest.
        """
        if not self.intent.exists():
            return
        intent = json.loads(self.intent.read_text())
        require(
            intent.get("schema") == "configured-paper-intent-v2"
            and intent.get("config_sha256") == self.identity
            and intent.get("generation") == self.generation,
            "interrupted configured paper mutation requires operator recovery",
        )
        if revision != intent["copy_revision"]:
            checkpoint = (state or {}).get("configured_checkpoint") or {}
            payload = checkpoint.get("payload") or {}
            require(
                checkpoint.get("transaction_id") == intent["transaction_id"]
                and checkpoint.get("sha256") == _digest(payload)
                and payload.get("schema") == "configured-paper-v1"
                and payload.get("config_sha256") == self.identity
                and payload.get("generation") == self.generation + 1,
                "configured paper checkpoint mismatch; operator recovery required",
            )
            write_json_atomic(
                self.path,
                {"payload": payload, "sha256": checkpoint["sha256"]},
                default=None,
                new_file_mode=0o600,
            )
            self._restore()
        self.intent.unlink()
        fsync_directory(self.root)

    @property
    def active(self) -> bool:
        """Whether this thread holds a journaled configured mutation.

        Returns:
            Whether this thread holds a journaled mutation.
        """
        return bool(getattr(self._local, "active", False))

    def end_scope(self) -> None:
        """Clear the thread's transaction capability after the caller releases it."""
        self._local.active = False

    def commit(self) -> None:
        """Publish the new ledger before removing the crash marker."""
        require(self.active, "configured paper transaction is required")
        try:
            self._save()
            self.intent.unlink()
            fsync_directory(self.root)
        finally:
            self.end_scope()

    def abort(self) -> None:
        """Remove an uncommitted intent only while the original ledger is intact."""
        require(self.active, "configured paper transaction is required")
        require(
            self._read()["generation"] == self.generation,
            "configured paper ledger changed; operator recovery required",
        )
        self.intent.unlink()
        fsync_directory(self.root)
        self.end_scope()


class PaperControlStore:
    """Persist the Studio entry gate and serialize its changes across processes."""

    def __init__(
        self, root: Path, control: Any, configured: ConfiguredPaperStore | None = None
    ) -> None:
        """Bind the durable control gate to the paper services.

        Args:
            root: Repository root containing the registered artifacts.
            control: Paper control state being published or restored.
            configured: Configured paper store sharing the control gate.
        """
        from threading import local

        self.root = root / "logs/studio/paper"
        self.path = self.root / "control.json"
        self.lock_path = self.root / "control.lock"
        self.provision = self.root / "control.provisioned.json"
        self.initializing = self.root / "control.initializing.json"
        self.upgrading = self.root / "control.upgrading.json"
        self.binding = (
            {
                "config_sha256": configured.identity,
                "execution_namespace": configured.session.execution_namespace,
            }
            if configured is not None
            else None
        )
        require(
            configured is not None or not (self.root / "configured.provisioned.json").exists(),
            "configured paper policy is required for its control gate",
        )
        self._local = local()
        self._last_flags = (False, False)
        existed = self.lock_path.exists()
        with _initialization_lock(self.lock_path) as (lock_handle, initial_lock):
            if self.upgrading.exists():
                self._resume_upgrade()
            if self.initializing.exists():
                self._resume_initialization()
            if not self.path.exists():
                require(
                    (not existed or initial_lock)
                    and not self.provision.exists()
                    and (configured is None or configured.created),
                    "paper control state is missing; operator recovery required",
                )
                gate_id = uuid.uuid4().hex
                payload: dict[str, Any] = {
                    "schema": "paper-control-v1",
                    "gate_id": gate_id,
                    "configured_identity": self.binding,
                    "generation": 1,
                    "paused": False,
                    "flattened": False,
                    "flatten_pending": False,
                    "audit": [],
                }
                write_json_atomic(
                    self.initializing,
                    {
                        "schema": "paper-control-init-v1",
                        "payload": payload,
                        "sha256": _digest(payload),
                    },
                    default=None,
                    new_file_mode=0o600,
                )
                self._resume_initialization()
            elif not self.provision.exists():
                # Upgrade an existing, verified gate without changing its flags.
                require(existed, "paper control lock is missing; operator recovery required")
                payload = self._read(verify_provision=False)
                require("gate_id" not in payload, "paper control provisioning is missing")
                gate_id = uuid.uuid4().hex
                upgraded = {**payload, "gate_id": gate_id, "configured_identity": self.binding}
                record = {"original": payload, "upgraded": upgraded}
                write_json_atomic(
                    self.upgrading,
                    {"schema": "paper-control-upgrade-v1", **record, "sha256": _digest(record)},
                    default=None,
                    new_file_mode=0o600,
                )
                self._resume_upgrade()
            elif configured is not None and configured.created:
                # Bind a previously provisioned demo gate to the new configured account.
                payload = self._read(verify_provision=False)
                provision = json.loads(self.provision.read_text())
                require(
                    provision.get("gate_id") == payload.get("gate_id"),
                    "paper control identity mismatch",
                )
                if payload.get("configured_identity") is None:
                    require(
                        provision.get("configured_identity") in (None, self.binding),
                        "paper control identity mismatch",
                    )
                    self._provision(provision["gate_id"], provision.get("copy_ledger_id"))
                    self._write({**payload, "configured_identity": self.binding})
                else:
                    require(
                        payload.get("configured_identity") == self.binding
                        and provision.get("configured_identity") == self.binding,
                        "paper control identity mismatch",
                    )
            self._apply(control, self._read())
            if self.initializing.exists():
                self.initializing.unlink()
                fsync_directory(self.root)
            if self.upgrading.exists():
                self.upgrading.unlink()
                fsync_directory(self.root)
            if configured is not None and configured.initializing.exists():
                with exclusive_file_lock(configured.lock_path):
                    configured.initializing.unlink()
                    fsync_directory(self.root)
            if initial_lock:
                _finish_initialization_lock(lock_handle)

    def _resume_upgrade(self) -> None:
        """Resume a recorded legacy gate upgrade while preserving its flags."""
        journal = json.loads(self.upgrading.read_text())
        original, upgraded = journal["original"], journal["upgraded"]
        record = {"original": original, "upgraded": upgraded}
        require(
            journal.get("schema") == "paper-control-upgrade-v1"
            and journal.get("sha256") == _digest(record)
            and "gate_id" not in original
            and upgraded
            == {**original, "gate_id": upgraded["gate_id"], "configured_identity": self.binding},
            "paper control upgrade mismatch",
        )
        current = self._read(verify_provision=False)
        require(current in (original, upgraded), "paper control changed during upgrade")
        provision = {
            "schema": "paper-control-provision-v1",
            "gate_id": upgraded["gate_id"],
            "configured_identity": self.binding,
        }
        if self.provision.exists():
            require(
                json.loads(self.provision.read_text()) == provision, "paper control upgrade changed"
            )
        else:
            self._provision(upgraded["gate_id"])
        if current == original:
            self._write(upgraded)

    def _resume_initialization(self) -> None:
        """Complete a recorded first publication without replacing existing state."""
        journal = json.loads(self.initializing.read_text())
        payload = journal["payload"]
        require(
            journal.get("schema") == "paper-control-init-v1"
            and journal.get("sha256") == _digest(payload)
            and payload.get("schema") == "paper-control-v1"
            and payload.get("configured_identity") == self.binding
            and payload.get("generation") == 1
            and not payload["paused"]
            and not payload["flattened"]
            and not payload["flatten_pending"]
            and not payload["audit"],
            "paper control initialization mismatch",
        )
        provision = {
            "schema": "paper-control-provision-v1",
            "gate_id": payload["gate_id"],
            "configured_identity": self.binding,
        }
        if self.provision.exists():
            require(
                json.loads(self.provision.read_text()) == provision,
                "paper control initialization changed",
            )
        if self.path.exists():
            require(
                self._read(verify_provision=False) == payload,
                "paper control initialization changed",
            )
        if not self.provision.exists():
            self._provision(payload["gate_id"])
        if not self.path.exists():
            self._write(payload)

    def _provision(self, gate_id: str, copy_ledger_id: str | None = None) -> None:
        """Write the durable paper control provisioning identity.

        Args:
            gate_id: Durable paper control gate identifier.
            copy_ledger_id: Copy ledger identifier to bind to the gate, if provisioned.
        """
        write_json_atomic(
            self.provision,
            {
                "schema": "paper-control-provision-v1",
                "gate_id": gate_id,
                "configured_identity": self.binding,
                **({"copy_ledger_id": copy_ledger_id} if copy_ledger_id else {}),
            },
            default=None,
            new_file_mode=0o600,
        )

    def bind_copy_ledger(self, ledger_id: str) -> None:
        """Anchor copy provisioning to the independently durable control identity.

        Args:
            ledger_id: Durable copy ledger identifier.
        """
        require(self.in_scope, "paper control lock is required")
        self._read()
        provision = json.loads(self.provision.read_text())
        require(
            provision.get("copy_ledger_id", ledger_id) == ledger_id, "copy ledger identity mismatch"
        )
        if "copy_ledger_id" not in provision:
            write_json_atomic(
                self.provision,
                {**provision, "copy_ledger_id": ledger_id},
                default=None,
                new_file_mode=0o600,
            )

    def _read(self, *, verify_provision: bool = True) -> dict[str, Any]:
        """Read and verify the durable paper control envelope.

        Args:
            verify_provision: Whether to verify the durable provisioning record.

        Returns:
            Verified persisted paper state.
        """
        require(self.path.exists(), "paper control state is missing; operator recovery required")
        envelope = json.loads(self.path.read_text())
        payload = envelope["payload"]
        require(
            envelope["sha256"] == _digest(payload)
            and payload["schema"] == "paper-control-v1"
            and isinstance(payload["paused"], bool)
            and isinstance(payload["flattened"], bool)
            and isinstance(payload.get("flatten_pending", False), bool)
            and (not payload.get("flatten_pending", False) or payload["paused"]),
            "paper control state is invalid",
        )
        if verify_provision:
            require(self.provision.exists(), "paper control provisioning is missing")
            provision = json.loads(self.provision.read_text())
            require(
                provision.get("schema") == "paper-control-provision-v1"
                and bool(provision.get("gate_id"))
                and provision.get("gate_id") == payload.get("gate_id")
                and provision.get("configured_identity")
                == payload.get("configured_identity")
                == self.binding,
                "paper control identity mismatch; operator recovery required",
            )
        return cast(dict[str, Any], payload)

    def _write(self, payload: dict[str, Any]) -> None:
        """Publish the paper control envelope atomically.

        Args:
            payload: Validated request or serialized state to process.
        """
        write_json_atomic(
            self.path,
            {"payload": payload, "sha256": _digest(payload)},
            default=None,
            new_file_mode=0o600,
        )

    def _apply(self, control: Any, payload: dict[str, Any]) -> None:
        """Apply durable control fields to the in-memory control state.

        Args:
            control: Paper control state being published or restored.
            payload: Validated request or serialized state to process.
        """
        with control._lock:
            control.paused = payload["paused"]
            control.flattened = payload["flattened"]
            control.flatten_pending = payload.get("flatten_pending", False)
            control.audit_log = list(payload["audit"])
        self._last_flags = (control.paused, control.flattened)

    def publish(
        self, control: Any, *, allow_open: bool = False, allow_flatten_complete: bool = False
    ) -> None:
        """Publish the current gate while holding the cross-process lock.

        Args:
            control: Current in-memory paper control state.
            allow_open: Whether the control update may permit new entries.
            allow_flatten_complete: Whether the completed flatten may clear its durable intent.
        """
        require(getattr(self._local, "depth", 0) > 0, "paper control lock is required")
        previous = self._read()
        with control._lock:
            paused, flattened = control.paused, control.flattened
            pending = control.flatten_pending
            if not allow_flatten_complete:
                pending = pending or previous.get("flatten_pending", False)
            paused = paused or pending
            if not allow_open:
                paused = paused or previous["paused"]
                flattened = flattened or previous["flattened"]
            audit = list(control.audit_log)[-100:]
        if (paused, flattened, pending, audit) != (
            previous["paused"],
            previous["flattened"],
            previous.get("flatten_pending", False),
            previous["audit"],
        ):
            self._write(
                {
                    "schema": "paper-control-v1",
                    "gate_id": previous["gate_id"],
                    "configured_identity": self.binding,
                    "generation": previous["generation"] + 1,
                    "paused": paused,
                    "flattened": flattened,
                    "flatten_pending": pending,
                    "audit": audit,
                }
            )
        self._apply(control, self._read())

    def close_for_action(self, control: Any, action: str) -> None:
        """Durably pause entry before attempting a pause or flatten operation.

        Args:
            control: Paper control state being published or restored.
            action: Requested control action.
        """
        require(getattr(self._local, "depth", 0) > 0, "paper control lock is required")
        with control._lock:
            control.paused = True
            if action == "flatten":
                control.flatten_pending = True
            control.audit_log.append(
                {"action": f"{action}_intent", "paused": True, "flattened": control.flattened}
            )
        self.publish(control)

    def restore_published(self, control: Any) -> None:
        """Discard uncommitted control changes while retaining the durable gate.

        Args:
            control: Paper control state being published or restored.
        """
        require(self.in_scope, "paper control lock is required")
        self._apply(control, self._read())

    def locked(self, control: Any) -> Any:
        """Return a reentrant scope holding the shared process lock.

        Args:
            control: Paper control state being published or restored.

        Returns:
            A reentrant context holding the paper control lock.
        """
        from contextlib import contextmanager

        @contextmanager
        def scope() -> Iterator[None]:
            """Hold the process lock while executing the control operation.

            Yields:
                Control while the process lock is held.
            """
            depth = getattr(self._local, "depth", 0)
            if depth:
                self._local.depth = depth + 1
                try:
                    yield
                finally:
                    self._local.depth = depth
                return
            with exclusive_file_lock(self.lock_path):
                payload = self._read()
                local_flags = (control.paused, control.flattened)
                previous_local = self._last_flags
                self._local.depth = 1
                try:
                    self._apply(control, payload)
                    if local_flags != previous_local and any(local_flags):
                        with control._lock:
                            control.paused = control.paused or local_flags[0]
                            control.flattened = control.flattened or local_flags[1]
                        self.publish(control)
                    yield
                finally:
                    self._local.depth = 0

        return scope()

    @property
    def in_scope(self) -> bool:
        """Whether the current thread holds the paper control lock.

        Returns:
            Whether this thread holds the control lock.
        """
        return bool(getattr(self._local, "depth", 0))


class StudioPaperControl(ControlPlaneController):
    """Persist direct pauses and require scoped operations to resume or flatten."""

    gate: PaperControlStore | None = None
    resume_guard: Any = None
    flatten_pending: bool = False

    def status_snapshot(self) -> dict[str, Any]:
        """Report whether a durable flatten intent still needs completion.

        Returns:
            Current durable control status and pending flatten state.
        """
        return {**super().status_snapshot(), "flatten_pending": self.flatten_pending}

    def pause(self) -> dict[str, Any]:
        """Request a durable pause of paper entries.

        Returns:
            Updated paper control status.
        """
        if self.gate is None:
            return super().pause()
        nested = self.gate.in_scope
        with self.gate.locked(self):
            self.gate.close_for_action(self, "pause")
            result = super().pause()
            if not nested:
                self.gate.publish(self)
            return {**result, "flatten_pending": self.flatten_pending}

    def flatten(self) -> dict[str, Any]:
        """Request a durable flatten of the paper accounts.

        Returns:
            Updated paper control status.
        """
        if self.gate is None:
            return super().flatten()
        nested = self.gate.in_scope
        with self.gate.locked(self):
            self.gate.close_for_action(self, "flatten")
            require(nested, "flatten requires a scoped Studio paper operation")
            return super().flatten()

    def resume(self) -> dict[str, Any]:
        """Resume paper entries when the durable control permits it.

        Returns:
            Updated paper control status.
        """
        if self.gate is None:
            return super().resume()
        require(self.gate.in_scope, "resume requires a scoped Studio paper operation")
        require(
            not self.flatten_pending and not self.gate._read().get("flatten_pending", False),
            "flatten must complete before resuming entries",
        )
        require(self.resume_guard is not None, "paper resume readiness is required")
        self.resume_guard()
        return super().resume()
