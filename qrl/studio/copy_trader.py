"""Multi-account Leader -> Followers Copy Trader engine (Paper/Sim, live broker locked)."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from threading import local
from typing import TYPE_CHECKING, Any, Literal

import duckdb

from artifacts.atomic import exclusive_file_lock, fsync_directory, write_json_atomic
from artifacts.invariants import InvariantViolationError, require, require_positive, require_present
from qrl.studio.instruments import copy_paper_point_value, copy_paper_quantity_step

from .database import studio_connection
from .feature_lab import ResearchFeatureStore

if TYPE_CHECKING:
    from .paper_store import ConfiguredPaperStore, PaperControlStore, StudioPaperControl


def _copy_database_snapshot(conn: Any) -> tuple[Any, list[dict[str, Any]], str]:
    """Read the ledger and profiles together and identify their contents.

    Args:
        conn: Open Studio database connection in the caller's transaction.

    Returns:
        Ledger state, ordered account profiles, and their content digest.
    """
    row = conn.execute("SELECT payload_json FROM copy_state WHERE id = 1").fetchone()
    state = json.loads(row[0]) if row else None
    profiles = [
        json.loads(row[0])
        for row in conn.execute(
            "SELECT payload_json FROM copy_accounts ORDER BY account_id"
        ).fetchall()
    ]
    if state is not None:
        require(
            sorted(state["accounts"], key=lambda a: a["account_id"]) == profiles,
            "copy ledger and account profiles disagree; operator recovery required",
        )
    raw = json.dumps([state, profiles], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return state, profiles, hashlib.sha256(raw.encode()).hexdigest()


def _read_copy_database(path: Path) -> tuple[Any, list[dict[str, Any]], str]:
    """Read a consistent copy ledger snapshot without changing the database.

    Args:
        path: Location of the Studio database.

    Returns:
        Ledger state, account profiles, and the snapshot digest.
    """
    try:
        with studio_connection(path, read_only=True) as conn:
            conn.execute("BEGIN TRANSACTION")
            try:
                snapshot = _copy_database_snapshot(conn)
                conn.execute("COMMIT")
                return snapshot
            except Exception:
                conn.execute("ROLLBACK")
                raise
    except duckdb.Error as exc:
        raise InvariantViolationError(
            "copy database unavailable; operator recovery required"
        ) from exc


def read_copy_recovery_snapshot(store: ResearchFeatureStore) -> dict[str, Any]:
    """Read persisted profiles for inspection without provisioning or enabling copies.

    Args:
        store: Studio feature store containing the copy tables.

    Returns:
        Unverified profile data and an explicit recovery indicator.
    """
    _, profiles, _ = _read_copy_database(store.db_path)
    return {"recovery_required": True, "accounts": profiles, "live_broker_locked": True}


def _copy_provision_path(store: ResearchFeatureStore) -> Path:
    """Return the durable provisioning record outside the copy database.

    Args:
        store: Feature store identifying the repository root.

    Returns:
        Path to the copy ledger provisioning record.
    """
    return store.repo_root / "logs/studio/paper/copy.provisioned.json"


def recover_configured_copy_checkpoint(
    store: ResearchFeatureStore,
    gate: PaperControlStore,
    control: StudioPaperControl,
    configured: ConfiguredPaperStore | None,
) -> None:
    """Resolve a durable configured intent against the published copy ledger.

    Args:
        store: Studio database and repository location.
        gate: Durable paper control gate.
        control: Control state protected by the gate.
        configured: Configured paper store, when present.
    """
    if configured is None:
        return
    with gate.locked(control), exclusive_file_lock(configured.lock_path):
        if not configured.intent.exists():
            return
        state, profiles, revision = _read_copy_database(store.db_path)
        intent = json.loads(configured.intent.read_text())
        if (
            intent.get("schema") == "configured-paper-intent-v2"
            and revision == intent.get("copy_revision")
            and intent.get("copy_provisioned") is False
        ):
            require(state is None and not profiles, "unexpected unprovisioned copy ledger")
            ledger_id = intent.get("copy_ledger_id")
            require(bool(ledger_id), "copy ledger identity is required")
            anchors = (configured.provision, gate.provision)
            records = [json.loads(path.read_text()) for path in anchors]
            require(
                all(record.get("copy_ledger_id", ledger_id) == ledger_id for record in records),
                "copy ledger identity mismatch",
            )
            provision = _copy_provision_path(store)
            if provision.exists():
                require(
                    json.loads(provision.read_text())
                    == {"schema": "paper-copy-provision-v1", "ledger_id": ledger_id},
                    "copy ledger identity mismatch",
                )
            for path, record in zip(anchors, records, strict=True):
                if "copy_ledger_id" in record:
                    del record["copy_ledger_id"]
                    write_json_atomic(path, record, default=None, new_file_mode=0o600)
            if provision.exists():
                provision.unlink()
                fsync_directory(provision.parent)
        _verify_copy_provision(store, state, profiles)
        configured.recover_copy_checkpoint(state, revision)


def _verify_copy_provision(store: ResearchFeatureStore, state: Any, profiles: Any) -> None:
    """Reject missing or inconsistent established copy ledgers.

    Args:
        store: Feature store containing the provisioning record.
        state: Persisted copy ledger state, if present.
        profiles: Account profiles read from the database.
    """
    path = _copy_provision_path(store)
    ledger_id = state.get("ledger_id") if state is not None else None
    for name in ("configured.provisioned.json", "control.provisioned.json"):
        anchor = store.repo_root / "logs/studio/paper" / name
        if anchor.exists():
            anchor_id = json.loads(anchor.read_text()).get("copy_ledger_id")
            require(
                not anchor_id or anchor_id == ledger_id,
                "anchored copy ledger is missing or changed; operator recovery required",
            )
    if path.exists() or ledger_id:
        require(
            path.is_file() and bool(ledger_id), "copy ledger is missing; operator recovery required"
        )
        record = json.loads(path.read_text())
        require(
            record == {"schema": "paper-copy-provision-v1", "ledger_id": ledger_id},
            "copy ledger identity mismatch; operator recovery required",
        )
    else:
        require(
            state is not None or not profiles, "copy ledger is missing; operator recovery required"
        )


def _write_copy_database(manager: CopyTraderManager) -> str:
    """Publish profiles and ledger together while checking the Studio authority.

    Args:
        manager: Authorized copy trader holding the staged ledger.

    Returns:
        Digest of the published ledger and profiles.
    """
    manager._authorize_write()
    assert manager._store is not None and manager._revision is not None
    path = manager._store.db_path
    payload, expected = manager._snapshot(), manager._revision
    raw = json.dumps(payload, sort_keys=True, allow_nan=False)
    now = datetime.now(UTC).isoformat()
    with studio_connection(path) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            current, profiles, revision = _copy_database_snapshot(conn)
            require(revision == expected, "copy ledger changed; restart Studio")
            _verify_copy_provision(manager._store, current, profiles)
            manager._transaction_service._anchor_copy_ledger(payload["ledger_id"])
            provision = _copy_provision_path(manager._store)
            if not provision.exists():
                write_json_atomic(
                    provision,
                    {"schema": "paper-copy-provision-v1", "ledger_id": payload["ledger_id"]},
                    default=None,
                    new_file_mode=0o600,
                )
            conn.execute("DELETE FROM copy_accounts")
            for account in payload["accounts"]:
                conn.execute(
                    "INSERT INTO copy_accounts (account_id, payload_json, updated_at_utc) VALUES (?, ?, ?)",
                    [
                        account["account_id"],
                        json.dumps(account, sort_keys=True, allow_nan=False),
                        now,
                    ],
                )
            conn.execute("INSERT OR REPLACE INTO copy_state VALUES (1, ?)", [raw])
            revision = _copy_database_snapshot(conn)[2]
            manager._authorize_write()
            conn.execute("COMMIT")
            return revision
        except Exception:
            conn.execute("ROLLBACK")
            raise


PROP_TIER_PRESETS: dict[str, dict[str, float | int | str]] = {
    "25k": {
        "tier_name": "25k",
        "account_size_usd": 25_000.0,
        "daily_loss_limit_usd": 500.0,
        "trailing_max_dd_usd": 1_000.0,
        "max_contracts": 3,
        "profit_target_lock_usd": 1_500.0,
    },
    "50k": {
        "tier_name": "50k",
        "account_size_usd": 50_000.0,
        "daily_loss_limit_usd": 1_000.0,
        "trailing_max_dd_usd": 2_000.0,
        "max_contracts": 5,
        "profit_target_lock_usd": 3_000.0,
    },
    "100k": {
        "tier_name": "100k",
        "account_size_usd": 100_000.0,
        "daily_loss_limit_usd": 2_000.0,
        "trailing_max_dd_usd": 3_000.0,
        "max_contracts": 10,
        "profit_target_lock_usd": 6_000.0,
    },
    "150k": {
        "tier_name": "150k",
        "account_size_usd": 150_000.0,
        "daily_loss_limit_usd": 3_000.0,
        "trailing_max_dd_usd": 4_500.0,
        "max_contracts": 15,
        "profit_target_lock_usd": 9_000.0,
    },
}


@dataclass(slots=True)
class CopyAccountProfile:
    """Simulated Leader or Follower account profile with per-account prop risk rules."""

    account_id: str
    label: str
    broker: Literal["rithmic_sim", "mt5_sim", "paper_local"] = "rithmic_sim"
    role: Literal["leader", "follower"] = "follower"
    tier_name: str = "50k"
    account_size_usd: float = 50_000.0
    equity_usd: float = 50_000.0
    daily_pnl_usd: float = 0.0
    sizing_mode: Literal["multiplier", "fixed_qty", "risk_pct"] = "multiplier"
    size_value: float = 1.0
    symbol_map: dict[str, str] = field(default_factory=dict)
    daily_loss_limit_usd: float = 1_000.0
    trailing_max_dd_usd: float = 2_000.0
    max_contracts: int = 5
    profit_target_lock_usd: float = 3_000.0
    enabled: bool = True
    locked: bool = False
    peak_equity_usd: float | None = None
    breach_latched: bool = False
    point_value_usd: float = 1.0

    def __post_init__(self) -> None:
        """Validate account invariants on construction."""
        require(bool(self.account_id.strip()), "account_id must be non-empty")
        require(bool(self.label.strip()), "label must be non-empty")
        require(
            self.broker in ("rithmic_sim", "mt5_sim", "paper_local"),
            "unsupported broker mode",
        )
        require(self.role in ("leader", "follower"), "role must be leader or follower")
        require(
            self.sizing_mode in ("multiplier", "fixed_qty", "risk_pct"),
            "unsupported sizing_mode",
        )
        require_positive(self.account_size_usd, "account_size_usd")
        require_positive(self.size_value, "size_value")
        require(self.max_contracts >= 1, "max_contracts must be >= 1")
        require_positive(self.daily_loss_limit_usd, "daily_loss_limit_usd")
        require_positive(self.trailing_max_dd_usd, "trailing_max_dd_usd")
        require_positive(self.point_value_usd, "point_value_usd")
        require(
            math.isfinite(self.equity_usd) and math.isfinite(self.daily_pnl_usd),
            "invalid account equity",
        )
        if self.peak_equity_usd is None:
            self.peak_equity_usd = max(self.account_size_usd, self.equity_usd)
        require(
            math.isfinite(self.peak_equity_usd) and self.peak_equity_usd >= self.equity_usd,
            "invalid equity peak",
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize account profile to a JSON-compatible dictionary.

        Returns:
            Dictionary representation of this account profile.
        """
        return asdict(self)


def _starter_accounts() -> list[CopyAccountProfile]:
    """Return default simulated Leader + Follower starter accounts for first launch.

    Returns:
        List of three realistic prop-tier starter accounts.
    """
    return [
        CopyAccountProfile(
            account_id="leader_lucid_150k",
            label="Lucid Leader $150k",
            broker="rithmic_sim",
            role="leader",
            tier_name="150k",
            account_size_usd=150_000.0,
            equity_usd=150_000.0,
            daily_pnl_usd=0.0,
            sizing_mode="multiplier",
            size_value=1.0,
            symbol_map={},
            daily_loss_limit_usd=3_000.0,
            trailing_max_dd_usd=4_500.0,
            max_contracts=15,
            profit_target_lock_usd=9_000.0,
            enabled=True,
            locked=False,
        ),
        CopyAccountProfile(
            account_id="follower_lucid_50k",
            label="Lucid Follower A $50k",
            broker="rithmic_sim",
            role="follower",
            tier_name="50k",
            account_size_usd=50_000.0,
            equity_usd=50_000.0,
            daily_pnl_usd=0.0,
            sizing_mode="multiplier",
            size_value=0.5,
            symbol_map={"NQ=F": "MNQ=F"},
            daily_loss_limit_usd=1_000.0,
            trailing_max_dd_usd=2_000.0,
            max_contracts=5,
            profit_target_lock_usd=3_000.0,
            enabled=True,
            locked=False,
        ),
        CopyAccountProfile(
            account_id="follower_mt5_25k",
            label="MT5 Follower B $25k",
            broker="mt5_sim",
            role="follower",
            tier_name="25k",
            account_size_usd=25_000.0,
            equity_usd=25_000.0,
            daily_pnl_usd=0.0,
            sizing_mode="fixed_qty",
            size_value=2.0,
            symbol_map={"NQ=F": "MNQ=F"},
            daily_loss_limit_usd=500.0,
            trailing_max_dd_usd=1_000.0,
            max_contracts=3,
            profit_target_lock_usd=1_500.0,
            enabled=True,
            locked=False,
        ),
    ]


def migrate_legacy_copy_profiles(
    store: ResearchFeatureStore,
    gate: PaperControlStore,
    control: StudioPaperControl,
    configured: ConfiguredPaperStore | None,
) -> None:
    """Upgrade only the unchanged, pre-ledger starter profiles.

    A durable journal permits interruption at any publication step. Established
    ledgers and modified profiles remain subject to normal integrity checks.
    No positions or executions are inferred from legacy account balances.

    Args:
        store: Studio database and repository location.
        gate: Durable paper control gate.
        control: Control state protected by the gate.
        configured: Configured paper store, when present.
    """
    if configured is None:
        return
    root = _copy_provision_path(store).parent
    journal_path = root / "copy-legacy-migration-v1.json"
    legacy = [
        {
            key: value
            for key, value in account.to_dict().items()
            if key not in {"peak_equity_usd", "breach_latched", "point_value_usd"}
        }
        for account in _starter_accounts()
    ]
    legacy.sort(key=lambda account: account["account_id"])
    accounts = sorted(
        (account.to_dict() for account in _starter_accounts()),
        key=lambda account: account["account_id"],
    )
    with gate.locked(control), exclusive_file_lock(configured.lock_path):
        configured._verify_provision()
        require(not configured.intent.exists(), "configured paper mutation is incomplete")
        with studio_connection(store.db_path) as conn:
            conn.execute("BEGIN TRANSACTION")
            try:
                state, profiles, _ = _copy_database_snapshot(conn)
                journal = json.loads(journal_path.read_text()) if journal_path.exists() else None
                if journal is not None and journal.get("status") == "complete":
                    conn.execute("COMMIT")
                    return
                if journal is None:
                    if state is not None or profiles != legacy:
                        conn.execute("COMMIT")
                        return
                    if _copy_provision_path(store).exists():
                        conn.execute("COMMIT")
                        return
                    anchors = {
                        path.name: json.loads(path.read_text())
                        for path in (configured.provision, gate.provision)
                    }
                    if any("copy_ledger_id" in anchor for anchor in anchors.values()):
                        conn.execute("COMMIT")
                        return
                    paper = configured._read()
                    if (
                        paper["position"] is not None
                        or paper["trades"]
                        or paper["session"]["pending_orders"]
                        or paper["receipts"]
                        or conn.execute("SELECT COUNT(*) FROM trade_journal").fetchone()[0]
                    ):
                        conn.execute("COMMIT")
                        return
                    journal = {
                        "schema": "paper-copy-legacy-migration-v1",
                        "status": "pending",
                        "ledger_id": uuid.uuid4().hex,
                        "profiles": legacy,
                        "anchors": anchors,
                        "configured_digest": hashlib.sha256(
                            json.dumps(paper, sort_keys=True, allow_nan=False).encode()
                        ).hexdigest(),
                    }
                    write_json_atomic(journal_path, journal, default=None, new_file_mode=0o600)
                require(
                    journal.get("schema") == "paper-copy-legacy-migration-v1"
                    and journal.get("status") == "pending"
                    and journal.get("profiles") == legacy,
                    "legacy copy migration journal mismatch",
                )
                paper = configured._read()
                require(
                    journal.get("configured_digest")
                    == hashlib.sha256(
                        json.dumps(paper, sort_keys=True, allow_nan=False).encode()
                    ).hexdigest()
                    and not paper["position"]
                    and not paper["trades"]
                    and not paper["session"]["pending_orders"]
                    and not paper["receipts"]
                    and not conn.execute("SELECT COUNT(*) FROM trade_journal").fetchone()[0],
                    "legacy copy migration paper state changed",
                )
                ledger_id = journal["ledger_id"]
                payload = {
                    "schema": "paper-copy-ledger-v1",
                    "ledger_id": ledger_id,
                    "demo_principals": None,
                    "accounts": accounts,
                    "positions": {},
                    "receipts": [],
                    "requests": {},
                }
                require(
                    (state is None and profiles == legacy)
                    or (state == payload and profiles == accounts),
                    "legacy copy migration data changed",
                )
                for path in (configured.provision, gate.provision):
                    original = journal["anchors"][path.name]
                    require("copy_ledger_id" not in original, "invalid legacy copy anchor")
                    anchored = {**original, "copy_ledger_id": ledger_id}
                    current = json.loads(path.read_text())
                    require(current in (original, anchored), "legacy copy anchor changed")
                    if current != anchored:
                        write_json_atomic(path, anchored, default=None, new_file_mode=0o600)
                provision = _copy_provision_path(store)
                record = {"schema": "paper-copy-provision-v1", "ledger_id": ledger_id}
                if provision.exists():
                    require(
                        json.loads(provision.read_text()) == record, "copy ledger identity mismatch"
                    )
                else:
                    write_json_atomic(provision, record, default=None, new_file_mode=0o600)
                if state is None:
                    now = datetime.now(UTC).isoformat()
                    for account in accounts:
                        conn.execute(
                            "UPDATE copy_accounts SET payload_json = ?, updated_at_utc = ? WHERE account_id = ?",
                            [
                                json.dumps(account, sort_keys=True, allow_nan=False),
                                now,
                                account["account_id"],
                            ],
                        )
                    conn.execute(
                        "INSERT INTO copy_state VALUES (1, ?)",
                        [json.dumps(payload, sort_keys=True, allow_nan=False)],
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        write_json_atomic(
            journal_path, {**journal, "status": "complete"}, default=None, new_file_mode=0o600
        )


class CopyTraderManager:
    """Manage multi-account Leader -> Followers paper/sim order fan-out and risk guards."""

    def __init__(self, feature_store: ResearchFeatureStore | None = None) -> None:
        """Initialize the copy trader manager, loading persisted accounts from DuckDB.

        Args:
            feature_store: Optional :class:`ResearchFeatureStore` for DuckDB persistence.
        """
        self._store = feature_store
        self._accounts: dict[str, CopyAccountProfile] = {}
        self._open_positions: dict[str, dict[str, Any]] = {}
        self._receipts: list[dict[str, Any]] = []
        self._requests: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        self._entry_authority: object | None = None
        self._entry_guard: Any = None
        self._transaction_authority: object | None = None
        self._transaction_guard: Callable[[], None] | None = None
        self._transaction_service: Any = None
        self._local = local()
        self._revision: str | None = None
        self._ledger_id = uuid.uuid4().hex
        self._principal_state: dict[str, Any] | None = None
        self._configured_checkpoint: dict[str, Any] | None = None
        self.auto_mirror_enabled: bool = False
        self._load_or_seed()

    def bind_entry_authority(self, authority: object, guard: Any) -> None:
        """Require the Studio ticket scope for all subsequent copy entries.

        Args:
            authority: Private token required for scoped entries.
            guard: Callback that validates the active ticket scope.
        """
        require(self._entry_authority is None, "copy entry authority is already bound")
        self._entry_authority, self._entry_guard = authority, guard

    def _load_or_seed(self) -> None:
        """Load accounts from DuckDB or seed the three default starter sim accounts."""
        loaded: list[dict[str, Any]] = []
        if self._store is not None:
            state, profiles, self._revision = _read_copy_database(self._store.db_path)
            _verify_copy_provision(self._store, state, profiles)
            if state is not None:
                require(state.get("schema") == "paper-copy-ledger-v1", "unknown copy ledger schema")
                self._ledger_id = state.get("ledger_id") or self._ledger_id
                self._principal_state = state.get("demo_principals")
                self._configured_checkpoint = state.get("configured_checkpoint")
                self.auto_mirror_enabled = bool(state.get("auto_mirror_enabled", False))
                loaded = state["accounts"]
                self._open_positions = dict(state["positions"])
                self._receipts = list(state["receipts"])
                self._requests = {
                    key: (tuple(value[0]), value[1]) for key, value in state["requests"].items()
                }
            else:
                loaded = profiles
        if loaded:
            for row in loaded:
                prof = CopyAccountProfile(**row)
                self._accounts[prof.account_id] = prof
            require(
                all(key in self._accounts for key in self._open_positions),
                "copy ledger has unknown accounts",
            )
        if not self._accounts:
            for acc in _starter_accounts():
                self._accounts[acc.account_id] = acc

    def _snapshot(self) -> dict[str, Any]:
        """Return the complete persisted representation of the ledger.

        Returns:
            Serializable ledger state with bounded receipts and request history.
        """
        return {
            "schema": "paper-copy-ledger-v1",
            "ledger_id": self._ledger_id,
            "demo_principals": deepcopy(self._principal_state),
            "accounts": self.list_accounts(),
            "positions": deepcopy(self._open_positions),
            "receipts": deepcopy(self._receipts[-30:]),
            "requests": deepcopy(dict(list(self._requests.items())[-256:])),
            "auto_mirror_enabled": self.auto_mirror_enabled,
            **(
                {"configured_checkpoint": deepcopy(self._configured_checkpoint)}
                if self._configured_checkpoint is not None
                else {}
            ),
        }

    def _bind_transaction(self, authority: object, service: Any) -> None:
        """Bind the Studio service's private ledger transaction authority once.

        Args:
            authority: Private token used to enter ledger transactions.
            service: Ticket service responsible for publishing the ledger.
        """
        from .tickets import PaperTicketService

        require(isinstance(service, PaperTicketService), "Studio ticket service is required")
        require(self._transaction_authority is None, "copy transaction is already bound")
        self._transaction_authority = authority
        self._transaction_service = service
        self._transaction_guard = service._copy_write_guard

    def _authorize_write(self) -> None:
        """Check the bound service and active transaction before any DuckDB write."""
        require(
            self._transaction_service is not None
            and self._transaction_service.copy_manager is self
            and getattr(self._local, "active", False)
            and getattr(self._local, "publishing", False),
            "Studio copy transaction is required",
        )
        self._transaction_service._copy_write_guard()

    def _stage_principals(self, state: dict[str, Any]) -> None:
        """Include demo principal state and receipts in the copy transaction.

        Args:
            state: Principal state to publish with the ledger.
        """
        self._require_mutation()
        self._principal_state = deepcopy(state)

    def _stage_configured_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Include configured state in the same durable copy publication.

        Args:
            checkpoint: Configured paper transaction recovery data.
        """
        self._require_mutation()
        self._configured_checkpoint = deepcopy(checkpoint)

    @contextmanager
    def _savepoint(self) -> Iterator[None]:
        """Roll back an unsuccessful follower operation without repeating its principal.

        Yields:
            Control to the follower operation within the savepoint.
        """
        self._require_mutation()
        saved = deepcopy((self._accounts, self._open_positions, self._receipts, self._requests))
        try:
            yield
        except Exception:
            self._accounts, self._open_positions, self._receipts, self._requests = saved
            raise

    def _check_revision(self) -> None:
        """Reject a stale Studio instance before opening a configured journal."""
        if self._store is not None:
            state, profiles, revision = _read_copy_database(self._store.db_path)
            _verify_copy_provision(self._store, state, profiles)
            require(
                revision == self._revision,
                "copy ledger changed; restart Studio",
            )

    def publication_identity(self) -> dict[str, Any]:
        """Return the identity captured before a configured paper mutation.

        Returns:
            Copy revision and provisioning identity for the durable intent.
        """
        self._check_revision()
        return {
            "copy_revision": require_present(self._revision, "copy revision is required"),
            "copy_ledger_id": self._ledger_id,
            "copy_provisioned": self._store is not None
            and _copy_provision_path(self._store).exists(),
        }

    def _require_mutation(self) -> None:
        """Reject store-backed mutations before touching in-memory ledger state."""
        if self._store is not None or self._transaction_authority is not None:
            require(getattr(self._local, "active", False), "Studio copy transaction is required")
            assert self._transaction_guard is not None
            self._transaction_guard()

    @contextmanager
    def _transaction(self, authority: object) -> Iterator[Callable[[], None]]:
        """Stage mutations and atomically publish them under the Studio control lock.

        Args:
            authority: Private token bound by the ticket service.

        Yields:
            Commit callback for the staged transaction.
        """
        require(
            self._transaction_authority is not None and authority is self._transaction_authority,
            "unknown copy transaction authority",
        )
        assert self._transaction_guard is not None
        self._transaction_guard()
        require(not getattr(self._local, "active", False), "nested copy transaction")
        self._check_revision()
        saved = deepcopy(
            (
                self._accounts,
                self._open_positions,
                self._receipts,
                self._requests,
                self._principal_state,
                self._configured_checkpoint,
                self.auto_mirror_enabled,
            )
        )
        before = self._snapshot()
        committed = False
        self._local.active = True

        def commit() -> None:
            """Publish staged changes once while the transaction authority is active."""
            nonlocal committed
            require(not committed, "copy transaction already committed")
            guard = require_present(self._transaction_guard, "copy transaction guard is required")
            guard()
            after = self._snapshot()
            if self._store is not None and after != before:
                self._local.publishing = True
                try:
                    self._revision = _write_copy_database(self)
                finally:
                    self._local.publishing = False
            committed = True
            self._local.active = False

        try:
            yield commit
        finally:
            self._local.active = False
            if not committed:
                (
                    self._accounts,
                    self._open_positions,
                    self._receipts,
                    self._requests,
                    self._principal_state,
                    self._configured_checkpoint,
                    self.auto_mirror_enabled,
                ) = saved

    def list_accounts(self) -> list[dict[str, Any]]:
        """Return ordered Leader-first serialized account profiles.

        Returns:
            List of account profile dictionaries.
        """
        items = sorted(
            self._accounts.values(),
            key=lambda a: (0 if a.role == "leader" else 1, a.label.lower()),
        )
        return [a.to_dict() for a in items]

    def upsert_account(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create or update a Leader or Follower account profile.

        Args:
            payload: Account configuration dictionary from the UI/API.

        Returns:
            Saved account profile dictionary.
        """
        self._require_mutation()
        acc_id = str(payload.get("account_id", "")).strip() or f"acc_{uuid.uuid4().hex[:8]}"
        previous = self._accounts.get(acc_id)
        if previous is not None:
            payload = {**previous.to_dict(), **payload}
            for key in ("account_size_usd", "equity_usd", "daily_pnl_usd", "point_value_usd"):
                require(
                    payload[key] == getattr(previous, key),
                    "paper account ledger values cannot be edited",
                )
            if previous.breach_latched or acc_id in self._open_positions:
                require(
                    float(payload["daily_loss_limit_usd"]) <= previous.daily_loss_limit_usd
                    and float(payload["trailing_max_dd_usd"]) <= previous.trailing_max_dd_usd,
                    "active paper risk limits cannot be weakened",
                )
        tier = str(payload.get("tier_name", "50k")).strip().lower()
        preset = PROP_TIER_PRESETS.get(tier, PROP_TIER_PRESETS["50k"])
        broker_raw = str(payload.get("broker", "rithmic_sim")).strip().lower()
        role_raw = str(payload.get("role", "follower")).strip().lower()
        sizing_raw = str(payload.get("sizing_mode", "multiplier")).strip().lower()

        raw_map = payload.get("symbol_map", {})
        sym_map: dict[str, str] = {}
        if isinstance(raw_map, dict):
            for k, v in raw_map.items():
                if str(k).strip() and str(v).strip():
                    sym_map[str(k).strip()] = str(v).strip()

        profile = CopyAccountProfile(
            account_id=acc_id,
            label=str(payload.get("label", f"Account {tier.upper()}")).strip(),
            broker="mt5_sim"
            if broker_raw == "mt5_sim"
            else ("paper_local" if broker_raw == "paper_local" else "rithmic_sim"),
            role="leader" if role_raw == "leader" else "follower",
            tier_name=str(preset["tier_name"]),
            account_size_usd=float(payload.get("account_size_usd", preset["account_size_usd"])),
            equity_usd=float(payload.get("equity_usd", preset["account_size_usd"])),
            daily_pnl_usd=float(payload.get("daily_pnl_usd", 0.0)),
            sizing_mode="fixed_qty"
            if sizing_raw == "fixed_qty"
            else ("risk_pct" if sizing_raw == "risk_pct" else "multiplier"),
            size_value=float(payload.get("size_value", 1.0)),
            symbol_map=sym_map,
            daily_loss_limit_usd=float(
                payload.get("daily_loss_limit_usd", preset["daily_loss_limit_usd"])
            ),
            trailing_max_dd_usd=float(
                payload.get("trailing_max_dd_usd", preset["trailing_max_dd_usd"])
            ),
            max_contracts=int(payload.get("max_contracts", preset["max_contracts"])),
            profit_target_lock_usd=float(
                payload.get("profit_target_lock_usd", preset["profit_target_lock_usd"])
            ),
            enabled=bool(payload.get("enabled", True)),
            locked=bool(payload.get("locked", False)),
            point_value_usd=float(payload.get("point_value_usd", 1.0)),
        )
        if previous is not None:
            profile.breach_latched = previous.breach_latched or profile.breach_latched
            profile.peak_equity_usd = max(
                require_present(previous.peak_equity_usd, "copy peak equity is required"),
                require_present(profile.peak_equity_usd, "copy peak equity is required"),
            )
        self._accounts[profile.account_id] = profile
        return profile.to_dict()

    def delete_account(self, account_id: str) -> bool:
        """Delete an account profile by ID.

        Args:
            account_id: Target account identifier.

        Returns:
            ``True`` when the account existed and was removed.
        """
        self._require_mutation()
        clean_id = account_id.strip()
        require(
            clean_id not in self._accounts or not self._accounts[clean_id].breach_latched,
            "breached paper accounts cannot be deleted",
        )
        require(
            clean_id not in self._open_positions,
            "close the paper position before deleting its account",
        )
        existed = self._accounts.pop(clean_id, None) is not None
        self._open_positions.pop(clean_id, None)
        return existed

    def _compute_follower_qty(
        self,
        acc: CopyAccountProfile,
        leader_qty: float,
        entry_price: float,
        stop_price: float,
        point_value: float,
        quantity_step: float,
    ) -> float:
        """Compute scaled order quantity capped at ``acc.max_contracts``.

        Args:
            acc: Target account profile.
            leader_qty: Quantity submitted on the Leader account.
            entry_price: Planned fill price.
            stop_price: Planned stop-loss price.
            point_value: Dollar value per price unit for this instrument.
            quantity_step: Minimum quantity increment for the target instrument.

        Returns:
            Bounded positive quantity for the account.
        """
        if acc.role == "leader":
            raw = leader_qty
        elif acc.sizing_mode == "fixed_qty":
            raw = acc.size_value
        elif acc.sizing_mode == "risk_pct":
            stop_dist = max(abs(entry_price - stop_price), max(entry_price * 0.001, 0.25))
            risk_usd = acc.equity_usd * (acc.size_value / 100.0)
            raw = risk_usd / (stop_dist * point_value)
        else:
            raw = leader_qty * acc.size_value
        step = Decimal(str(quantity_step))
        bounded = Decimal(str(min(raw, float(acc.max_contracts))))
        return float((bounded / step).to_integral_value(rounding=ROUND_FLOOR) * step)

    def fanout_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: float,
        entry_price: float,
        stop_price: float = 0.0,
        target_price: float = 0.0,
        mode: str = "paper_sim",
        include_leader: bool = False,
        request_id: str | None = None,
        source_account_id: str | None = None,
        source_point_value: float | None = None,
        _authority: object | None = None,
    ) -> dict[str, Any]:
        """Fan out a simulated order from Leader to all eligible Follower accounts.

        Enforces fail-closed ``live_broker_locked=True``, symbol mapping, sizing
        modes, contract caps, daily loss limits, profit-target locks, and anti-hedge
        protection across accounts.

        Args:
            symbol: Leader instrument symbol.
            side: Trade direction (``long`` or ``short``).
            qty: Positive Leader quantity.
            entry_price: Positive reference execution price.
            stop_price: Optional stop-loss price (used by ``risk_pct`` sizing).
            target_price: Optional take-profit price.
            mode: Execution mode (must be ``paper_sim`` while live broker is locked).
            include_leader: Whether the independent copy leader also receives an order.
            request_id: Optional idempotency key for this fan-out.
            source_account_id: Paper principal owning the follower positions.
            source_point_value: Verified principal value per price unit, if scoped.
            _authority: Private token authorizing the scoped entry.

        Returns:
            Fan-out receipt dictionary with per-account outcomes.

        Raises:
            InvariantViolationError: If live execution is requested or inputs are invalid.
        """
        self._require_mutation()
        if self._entry_authority is not None:
            require(
                _authority is self._entry_authority and bool(source_account_id),
                "copy entry requires a scoped principal ticket",
            )
            self._entry_guard(source_account_id)
        clean_mode = mode.strip().lower()
        require(
            clean_mode == "paper_sim",
            "live broker execution is locked; only paper_sim copy fan-out is allowed",
            context={"mode": clean_mode},
        )
        clean_side = side.strip().lower()
        require(clean_side in ("long", "short"), "side must be 'long' or 'short'")
        clean_sym = symbol.strip()
        require(bool(clean_sym), "symbol must be non-empty")
        leader_qty = require_positive(qty, "qty")
        fill_price = require_positive(entry_price, "entry_price")
        if source_point_value is not None:
            source_point_value = require_positive(source_point_value, "source_point_value")
        if self._entry_authority is not None:
            require(source_point_value is not None, "scoped copy requires instrument valuation")
        request = (
            clean_sym,
            clean_side,
            leader_qty,
            fill_price,
            stop_price,
            target_price,
            include_leader,
            source_account_id,
            *((source_point_value,) if source_point_value is not None else ()),
        )
        if request_id and request_id in self._requests:
            previous, receipt = self._requests[request_id]
            require(previous == request, "copy request ID reused with different order")
            return deepcopy(receipt)

        existing_sides = {str(pos["side"]) for pos in self._open_positions.values()}
        results: list[dict[str, Any]] = []
        filled_count = 0
        blocked_count = 0
        now = datetime.now(UTC).isoformat()

        ordered = sorted(
            self._accounts.values(),
            key=lambda a: (0 if a.role == "leader" else 1, a.label.lower()),
        )
        for acc in ordered:
            if not include_leader and acc.role == "leader":
                continue
            mapped_sym = acc.symbol_map.get(clean_sym, clean_sym)
            reason: str | None = None
            point_value = (
                acc.point_value_usd
                if source_point_value is None
                else copy_paper_point_value(clean_sym, mapped_sym, source_point_value)
            )
            acc_qty = 0.0
            quantity_step = copy_paper_quantity_step(mapped_sym)
            if (
                acc.equity_usd
                < require_present(acc.peak_equity_usd, "copy peak equity is required")
                - acc.trailing_max_dd_usd
                or acc.daily_pnl_usd < -acc.daily_loss_limit_usd
            ):
                acc.breach_latched = True
            if not acc.enabled:
                reason = "DISABLED"
            elif acc.daily_pnl_usd < -abs(acc.daily_loss_limit_usd):
                reason = "DAILY_LOSS_LIMIT"
            elif acc.locked or acc.breach_latched:
                reason = "LOCKED"
            elif (
                acc.profit_target_lock_usd > 0.0 and acc.daily_pnl_usd >= acc.profit_target_lock_usd
            ):
                reason = "PROFIT_TARGET_LOCK"
            elif existing_sides and clean_side not in existing_sides:
                reason = "ANTI_HEDGE"
            elif acc.account_id in self._open_positions:
                reason = "POSITION_EXISTS"
            elif point_value is None:
                reason = "UNVERIFIED_SYMBOL_MAPPING"
            else:
                try:
                    acc_qty = self._compute_follower_qty(
                        acc, leader_qty, fill_price, stop_price, point_value, quantity_step
                    )
                    if acc_qty <= 0:
                        reason = "SIZING_BELOW_STEP"
                    elif stop_price <= 0:
                        reason = "STOP_REQUIRED"
                    elif not math.isfinite(target_price) or not (
                        stop_price < fill_price < target_price
                        if clean_side == "long"
                        else target_price < fill_price < stop_price and target_price > 0
                    ):
                        reason = "BRACKET_INVALID"
                    else:
                        distance = (
                            fill_price - stop_price
                            if clean_side == "long"
                            else stop_price - fill_price
                        )
                        daily_room = acc.daily_loss_limit_usd + acc.daily_pnl_usd
                        total_room = acc.equity_usd - (
                            require_present(acc.peak_equity_usd, "copy peak equity is required")
                            - acc.trailing_max_dd_usd
                        )
                        if distance <= 0 or acc_qty * distance * point_value >= min(
                            daily_room, total_room
                        ):
                            reason = "STOP_RISK_LIMIT"
                except (ValueError, ArithmeticError, InvariantViolationError):
                    reason = "SIZING_FAILED"

            if reason is not None:
                blocked_count += 1
                results.append(
                    {
                        "account_id": acc.account_id,
                        "label": acc.label,
                        "role": acc.role,
                        "symbol": mapped_sym,
                        "side": clean_side,
                        "qty": 0.0,
                        "status": "BLOCKED",
                        "reason": reason,
                        "timestamp_utc": now,
                    }
                )
                continue

            self._open_positions[acc.account_id] = {
                "account_id": acc.account_id,
                "label": acc.label,
                "symbol": mapped_sym,
                "source_symbol": clean_sym,
                "side": clean_side,
                "qty": acc_qty,
                "entry_price": fill_price,
                "stop_price": stop_price,
                "target_price": target_price,
                "opened_at_utc": now,
                "source_account_id": source_account_id,
                "point_value_usd": point_value,
                "quantity_step": quantity_step,
                "opening_equity_usd": acc.equity_usd,
                "opening_daily_pnl_usd": acc.daily_pnl_usd,
            }
            existing_sides.add(clean_side)
            filled_count += 1
            results.append(
                {
                    "account_id": acc.account_id,
                    "label": acc.label,
                    "role": acc.role,
                    "symbol": mapped_sym,
                    "side": clean_side,
                    "qty": acc_qty,
                    "entry_price": fill_price,
                    "status": "FILLED_SIM",
                    "reason": "OK",
                    "timestamp_utc": now,
                }
            )

        receipt = {
            "fanout_id": uuid.uuid4().hex[:10],
            "symbol": clean_sym,
            "side": clean_side,
            "leader_qty": leader_qty,
            "filled_count": filled_count,
            "blocked_count": blocked_count,
            "live_broker_locked": True,
            "results": results,
            "timestamp_utc": now,
        }
        self._receipts.append(receipt)
        if request_id:
            self._requests[request_id] = (request, receipt)
        if len(self._receipts) > 30:
            del self._receipts[:-30]
        return deepcopy(receipt)

    def set_auto_mirror(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable automatic mirroring of leader Terminal orders.

        Args:
            enabled: Target auto-mirror state.

        Returns:
            Updated Copy Trader status snapshot.
        """
        self._require_mutation()
        self.auto_mirror_enabled = bool(enabled)
        return self.status()

    def apply_group_preset(self, preset_id: str) -> dict[str, Any]:
        """Seed a curated multi-account follower group preset (paper simulation only).

        Args:
            preset_id: One of ``topstep_3x_50k`` or ``lucid_5x_100k``.

        Returns:
            Summary dictionary with ``created_count`` and updated ``status``.
        """
        self._require_mutation()
        if preset_id == "topstep_3x_50k":
            specs = [
                ("Topstep $50k #1", "50k", "rithmic_sim"),
                ("Topstep $50k #2", "50k", "rithmic_sim"),
                ("Topstep $50k #3", "50k", "rithmic_sim"),
            ]
        elif preset_id == "lucid_5x_100k":
            specs = [(f"Lucid $100k #{i}", "100k", "rithmic_sim") for i in range(1, 6)]
        else:
            raise ValueError(f"unknown group preset: {preset_id}")
        created = 0
        for label, tier, broker in specs:
            self.upsert_account(
                {
                    "label": label,
                    "broker": broker,
                    "role": "follower",
                    "tier_name": tier,
                    "sizing_mode": "multiplier",
                    "size_value": 1.0,
                    "symbol_map": {"US100.cash": "MNQ"},
                }
            )
            created += 1
        return {"created_count": created, "preset_id": preset_id, "status": self.status()}

    def flatten_all(
        self, *, price: float | None = None, symbol: str | None = None
    ) -> dict[str, Any]:
        """Clear all open simulated positions across Leader and Follower accounts.

        Args:
            price: Current executable paper price for the positions.
            symbol: Source instrument matching every open position.

        Returns:
            Summary dictionary with ``closed_count`` and updated status.
        """
        self._require_mutation()
        if self._open_positions:
            require(price is not None, "a current paper price is required to flatten")
            require(
                symbol is not None
                and all(
                    pos.get("source_symbol") == symbol for pos in self._open_positions.values()
                ),
                "all copy positions require a matching source quote",
            )
            price = require_positive(
                require_present(price, "a current paper price is required to flatten"), "price"
            )
        results = []
        for account_id in list(self._open_positions):
            results.append(
                self._close_position(
                    account_id,
                    require_present(price, "a current paper price is required to flatten"),
                    1.0,
                )
            )
        return {"closed_count": len(results), "results": results, "status": self.status()}

    @staticmethod
    def _position_point_value(position: dict[str, Any], account: CopyAccountProfile) -> float:
        """Read the entry valuation, retaining compatibility with older positions.

        Args:
            position: Stored paper position containing its entry valuation.
            account: Account supplying the fallback paper point value.

        Returns:
            Dollar value of one price unit for the stored position.
        """
        return require_positive(
            float(position.get("point_value_usd", account.point_value_usd)), "point_value_usd"
        )

    def _close_position(self, account_id: str, price: float, fraction: float) -> dict[str, Any]:
        """Realize one paper position at its supplied executable mark.

        Args:
            account_id: Account holding the position.
            price: Executable paper price.
            fraction: Portion of the position to close.

        Returns:
            Closed quantity and realized dollar profit or loss.
        """
        self._require_mutation()
        pos = self._open_positions[account_id]
        acc = self._accounts[account_id]
        step = Decimal(str(pos.get("quantity_step", copy_paper_quantity_step(str(pos["symbol"])))))
        requested = Decimal(str(pos["qty"])) * Decimal(str(fraction))
        qty = (
            float(pos["qty"])
            if fraction == 1
            else float((requested / step).to_integral_value(rounding=ROUND_FLOOR) * step)
        )
        if qty <= 0:
            return {
                "account_id": account_id,
                "qty": 0.0,
                "status": "BLOCKED",
                "reason": "SIZING_BELOW_STEP",
            }
        direction = 1 if pos["side"] == "long" else -1
        point_value = self._position_point_value(pos, acc)
        pnl = (price - float(pos["entry_price"])) * direction * qty * point_value
        base_equity = float(pos["opening_equity_usd"])
        base_daily = float(pos["opening_daily_pnl_usd"])
        total_pnl = (
            (price - float(pos["entry_price"])) * direction * float(pos["qty"]) * point_value
        )
        acc.equity_usd = base_equity + total_pnl
        acc.daily_pnl_usd = base_daily + total_pnl
        acc.peak_equity_usd = max(
            require_present(acc.peak_equity_usd, "copy peak equity is required"), acc.equity_usd
        )
        if (
            acc.daily_pnl_usd < -acc.daily_loss_limit_usd
            or acc.equity_usd < acc.peak_equity_usd - acc.trailing_max_dd_usd
        ):
            acc.breach_latched = True
        if qty >= float(pos["qty"]):
            del self._open_positions[account_id]
        else:
            pos["qty"] = float(Decimal(str(pos["qty"])) - Decimal(str(qty)))
            pos["opening_equity_usd"] = base_equity + pnl
            pos["opening_daily_pnl_usd"] = base_daily + pnl
        return {"account_id": account_id, "qty": qty, "pnl_usd": pnl, "status": "CLOSED_SIM"}

    def mark_source(self, source_account_id: str, *, price: float) -> dict[str, Any] | None:
        """Mark each follower independently and close on its own risk or bracket limit.

        Args:
            source_account_id: Paper principal owning the copied positions.
            price: Current executable paper price.

        Returns:
            Closure receipt, or None when no follower closes.
        """
        self._require_mutation()
        price = require_positive(price, "price")
        results = []
        for account_id, pos in list(self._open_positions.items()):
            if pos.get("source_account_id") != source_account_id:
                continue
            acc = self._accounts[account_id]
            direction = 1 if pos["side"] == "long" else -1
            pnl = (
                (price - float(pos["entry_price"]))
                * direction
                * float(pos["qty"])
                * self._position_point_value(pos, acc)
            )
            acc.equity_usd = float(pos["opening_equity_usd"]) + pnl
            acc.daily_pnl_usd = float(pos["opening_daily_pnl_usd"]) + pnl
            acc.peak_equity_usd = max(
                require_present(acc.peak_equity_usd, "copy peak equity is required"), acc.equity_usd
            )
            breach = (
                acc.daily_pnl_usd < -acc.daily_loss_limit_usd
                or acc.equity_usd < acc.peak_equity_usd - acc.trailing_max_dd_usd
            )
            stop = (
                price <= float(pos["stop_price"])
                if direction == 1
                else price >= float(pos["stop_price"])
            )
            target = float(pos["target_price"]) > 0 and (
                price >= float(pos["target_price"])
                if direction == 1
                else price <= float(pos["target_price"])
            )
            if breach or stop or target:
                if breach:
                    acc.breach_latched = True
                results.append(
                    {
                        **self._close_position(account_id, price, 1.0),
                        "reason": "RISK_BREACH" if breach else "STOP" if stop else "TARGET",
                    }
                )
        if not results:
            return None
        receipt = {
            "fanout_id": uuid.uuid4().hex[:10],
            "source_account_id": source_account_id,
            "results": results,
            "live_broker_locked": True,
        }
        self._receipts.append(receipt)
        self._receipts = self._receipts[-30:]
        return deepcopy(receipt)

    def close_source(
        self, source_account_id: str, *, price: float, fraction: float = 1.0
    ) -> dict[str, Any]:
        """Close only copies belonging to one paper principal, retaining a receipt per follower.

        Args:
            source_account_id: Paper principal owning the copies.
            price: Executable paper price.
            fraction: Portion of each position to close.

        Returns:
            Receipt containing the individual follower outcomes.
        """
        self._require_mutation()
        require(0 < fraction <= 1, "invalid copy close fraction")
        price = require_positive(price, "price")
        results = []
        for account_id, position in list(self._open_positions.items()):
            if position.get("source_account_id") != source_account_id:
                continue
            results.append(self._close_position(account_id, price, fraction))
        receipt = {
            "fanout_id": uuid.uuid4().hex[:10],
            "source_account_id": source_account_id,
            "results": results,
            "live_broker_locked": True,
        }
        self._receipts.append(receipt)
        self._receipts = self._receipts[-30:]
        return deepcopy(receipt)

    def update_source_brackets(
        self, source_account_id: str, *, stop: float, target: float
    ) -> dict[str, Any]:
        """Apply protection changes only where each follower's remaining risk permits them.

        Args:
            source_account_id: Paper principal owning the copies.
            stop: Proposed stop-loss price.
            target: Proposed take-profit price.

        Returns:
            Receipt identifying updated and blocked followers.
        """
        self._require_mutation()
        results = []
        for account_id, pos in self._open_positions.items():
            if pos.get("source_account_id") != source_account_id:
                continue
            acc = self._accounts[account_id]
            direction = 1 if pos["side"] == "long" else -1
            entry = float(pos["entry_price"])
            risk = (
                max(0.0, (entry - stop) * direction)
                * float(pos["qty"])
                * self._position_point_value(pos, acc)
            )
            room = min(
                acc.daily_loss_limit_usd + acc.daily_pnl_usd,
                acc.equity_usd
                - (
                    require_present(acc.peak_equity_usd, "copy peak equity is required")
                    - acc.trailing_max_dd_usd
                ),
            )
            if risk >= room or acc.breach_latched:
                results.append(
                    {"account_id": account_id, "status": "BLOCKED", "reason": "STOP_RISK_LIMIT"}
                )
                continue
            pos["stop_price"], pos["target_price"] = stop, target
            results.append({"account_id": account_id, "status": "UPDATED_SIM"})
        receipt = {
            "fanout_id": uuid.uuid4().hex[:10],
            "source_account_id": source_account_id,
            "results": results,
            "live_broker_locked": True,
        }
        self._receipts = [*self._receipts, receipt][-30:]
        return deepcopy(receipt)

    def status(self) -> dict[str, Any]:
        """Return full Copy Trader state snapshot for the Studio UI.

        Returns:
            Dictionary with ``accounts``, ``presets``, ``open_positions``,
            ``recent_receipts``, ``total_equity_usd``, ``auto_mirror_enabled``,
            and ``live_broker_locked``.
        """
        accounts = self.list_accounts()
        total_eq = round(sum(float(a["equity_usd"]) for a in accounts), 2)
        return deepcopy(
            {
                "live_broker_locked": True,
                "auto_mirror_enabled": self.auto_mirror_enabled,
                "accounts": accounts,
                "presets": PROP_TIER_PRESETS,
                "open_positions": list(self._open_positions.values()),
                "recent_receipts": list(reversed(self._receipts[-10:])),
                "total_equity_usd": total_eq,
            }
        )
