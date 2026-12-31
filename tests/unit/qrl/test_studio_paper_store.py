"""Verify configured paper ledger recovery and policy binding."""

import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Any
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import duckdb
from qrl.studio import copy_trader
from qrl.studio.database import studio_connection
from qrl.studio.server import StudioState, restore_paper_chart, serve_studio

from artifacts.atomic import exclusive_file_lock, write_json_atomic
from artifacts.invariants import InvariantViolationError, require_present

ROOT = Path(__file__).resolve().parents[3]


class ConfiguredPaperStoreTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        config = self.root / "config/base/default.yaml"
        config.parent.mkdir(parents=True)
        copyfile(ROOT / "config/base/default.yaml", config)
        self.config = config

    def legacy_profiles(self, *, changed: bool = False) -> list[dict[str, Any]]:
        state = StudioState(self.root)
        store = require_present(state.feature_store, "feature store is required")
        profiles = [
            {
                key: value
                for key, value in account.to_dict().items()
                if key not in {"peak_equity_usd", "breach_latched", "point_value_usd"}
            }
            for account in copy_trader._starter_accounts()
        ]
        if changed:
            profiles[0]["equity_usd"] -= 10
        with studio_connection(store.db_path) as conn:
            for profile in profiles:
                conn.execute(
                    "INSERT INTO copy_accounts VALUES (?, ?, ?)",
                    [profile["account_id"], json.dumps(profile), "legacy"],
                )
        return profiles

    def test_legacy_starter_migration_resumes_after_interrupted_anchor(self):
        profiles = self.legacy_profiles()
        original_write = write_json_atomic

        def interrupted(path, payload, **kwargs):
            if path.name == "control.provisioned.json":
                raise OSError("fixture interruption")
            return original_write(path, payload, **kwargs)

        with (
            patch.object(copy_trader, "write_json_atomic", side_effect=interrupted),
            self.assertRaises(OSError),
        ):
            StudioState(self.root)
        restored = StudioState(self.root)
        self.assertFalse(restored.copy_recovery_required)
        actual = require_present(restored.copy_trader, "copy trader is required").list_accounts()
        for profile in profiles:
            match = next(row for row in actual if row["account_id"] == profile["account_id"])
            self.assertEqual(profile, {key: match[key] for key in profile})
        journal = self.root / "logs/studio/paper/copy-legacy-migration-v1.json"
        self.assertEqual(json.loads(journal.read_text())["status"], "complete")
        self.assertFalse(StudioState(self.root).copy_recovery_required)

    def test_modified_legacy_profiles_are_never_reseeded(self):
        self.legacy_profiles(changed=True)
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)
        self.assertFalse((self.root / "logs/studio/paper/copy-legacy-migration-v1.json").exists())

    def test_interrupted_legacy_migration_rechecks_configured_state(self):
        self.legacy_profiles()
        original_write = write_json_atomic

        def interrupted(path, payload, **kwargs):
            if path.name == "control.provisioned.json":
                raise OSError("fixture interruption")
            return original_write(path, payload, **kwargs)

        with (
            patch.object(copy_trader, "write_json_atomic", side_effect=interrupted),
            self.assertRaises(OSError),
        ):
            StudioState(self.root)
        path = self.root / "logs/studio/paper/configured.json"
        original = json.loads(path.read_text())
        payload = original["payload"]
        payload["session"]["balance"] += 1
        from qrl.studio.paper_store import _digest

        original["sha256"] = _digest(payload)
        path.write_text(json.dumps(original))
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)

    def test_configured_checkpoint_recovers_crashes_and_pending_orders(self):
        code = """
import os, sys
from pathlib import Path
from artifacts.atomic import exclusive_file_lock, write_json_atomic
from qrl.studio import copy_trader
from qrl.studio.server import StudioState
state = StudioState(Path(sys.argv[1]))
mode = sys.argv[2]
store = state.paper_store
copy = state.copy_trader
if mode == "anchor":
    from qrl.studio import paper_store
    original = paper_store.write_json_atomic
    def crash(path, payload, **kwargs):
        if path.name == "control.provisioned.json":
            os._exit(17)
        return original(path, payload, **kwargs)
    paper_store.write_json_atomic = crash
elif mode == "published":
    original = copy_trader._write_copy_database
    def crash(manager):
        original(manager)
        os._exit(17)
    copy_trader._write_copy_database = crash
with state.paper_control_store.locked(state.control_plane), exclusive_file_lock(store.lock_path):
    store.begin(**copy.publication_identity())
    with state.paper_tickets._copy_transaction() as commit:
        state.paper_session.bind_instrument("US100.cash")
        state.paper_session.place_manual_order(side="long", bar_idx=0, entry_time=1,
            entry_price=10000, stop_price=9995, target_price=10010, qty=1)
        state.paper_session.place_pending_order(side="long", order_type="limit",
            trigger_price=9990, stop_price=9985, target_price=10010, qty=1)
        copy.set_auto_mirror(True)
        if mode == "before":
            os._exit(17)
        commit()
        store.commit()
"""
        for mode in ("before", "anchor", "published"):
            with self.subTest(mode=mode):
                root = self.root / mode
                config = root / "config/base/default.yaml"
                config.parent.mkdir(parents=True)
                copyfile(self.config, config)
                result = subprocess.run(
                    [sys.executable, "-c", code, str(root), mode], cwd=ROOT, check=False
                )
                self.assertEqual(result.returncode, 17)
                restored = StudioState(root)
                self.assertEqual(
                    restored.paper_session.open_position is not None, mode == "published"
                )
                self.assertEqual(bool(restored.paper_session.pending_orders), mode == "published")
                self.assertEqual(
                    require_present(
                        restored.copy_trader, "copy trader is required"
                    ).auto_mirror_enabled,
                    mode == "published",
                )
                self.assertFalse(
                    require_present(restored.paper_store, "store required").intent.exists()
                )
                again = StudioState(root)
                self.assertEqual(
                    again.paper_session.pending_orders, restored.paper_session.pending_orders
                )

    def test_initial_provisioning_resumes_without_replacing_existing_state(self):
        code = """
import os, sys
from pathlib import Path
from qrl.studio import paper_store
from qrl.studio.server import StudioState
original = paper_store.write_json_atomic
def crash(path, payload, **kwargs):
    original(path, payload, **kwargs)
    if path.name == sys.argv[2]:
        os._exit(17)
paper_store.write_json_atomic = crash
StudioState(Path(sys.argv[1]))
"""
        for name in (
            "configured.initializing.json",
            "configured.provisioned.json",
            "configured.json",
            "control.initializing.json",
            "control.provisioned.json",
        ):
            with self.subTest(name=name):
                root = self.root / name
                config = root / "config/base/default.yaml"
                config.parent.mkdir(parents=True)
                copyfile(self.config, config)
                result = subprocess.run(
                    [sys.executable, "-c", code, str(root), name], cwd=ROOT, check=False
                )
                self.assertEqual(result.returncode, 17)
                restored = StudioState(root)
                self.assertFalse(restored.copy_recovery_required)
                self.assertFalse((root / "logs/studio/paper/configured.initializing.json").exists())
                self.assertFalse((root / "logs/studio/paper/control.initializing.json").exists())

    def test_first_lock_creation_can_resume_before_initial_journal(self):
        code = """
import os, sys
from pathlib import Path
from qrl.studio.paper_store import _initialization_lock
with _initialization_lock(Path(sys.argv[1]) / "logs/studio/paper" / sys.argv[2]):
    os._exit(17)
"""
        for name in ("configured.lock", "control.lock"):
            with self.subTest(name=name):
                root = self.root / name
                config = root / "config/base/default.yaml"
                config.parent.mkdir(parents=True)
                copyfile(self.config, config)
                result = subprocess.run(
                    [sys.executable, "-c", code, str(root), name], cwd=ROOT, check=False
                )
                self.assertEqual(result.returncode, 17)
                self.assertFalse(StudioState(root).copy_recovery_required)

    def test_legacy_control_upgrade_resumes_after_provision(self):
        state = StudioState(self.root)
        gate = require_present(state.paper_control_store, "gate required")
        payload = gate._read()
        del payload["gate_id"]
        del payload["configured_identity"]
        gate._write(payload)
        gate.provision.unlink()
        with (
            patch.object(type(gate), "_write", side_effect=OSError("fixture interruption")),
            self.assertRaises(OSError),
        ):
            StudioState(self.root)
        restored = StudioState(self.root)
        self.assertEqual(restored.control_plane.paused, payload["paused"])
        self.assertFalse((self.root / "logs/studio/paper/control.upgrading.json").exists())

    def test_checkpoint_replaces_previously_open_position_after_crash(self):
        state = StudioState(self.root)
        store = require_present(state.paper_store, "store required")
        copy = require_present(state.copy_trader, "copy required")
        with (
            require_present(state.paper_control_store, "gate required").locked(state.control_plane),
            exclusive_file_lock(store.lock_path),
        ):
            store.begin(**copy.publication_identity())
            try:
                with state.paper_tickets._copy_transaction() as commit:
                    state.paper_session.bind_instrument("US100.cash")
                    state.paper_session.place_manual_order(
                        side="long",
                        bar_idx=0,
                        entry_time=1,
                        entry_price=10000,
                        stop_price=9995,
                        target_price=10010,
                        qty=1,
                    )
                    commit()
                store.commit()
            finally:
                store.end_scope()
        code = """
import os, sys
from pathlib import Path
from artifacts.atomic import exclusive_file_lock, write_json_atomic
from qrl.studio import copy_trader
from qrl.studio.server import StudioState
state = StudioState(Path(sys.argv[1]))
original = copy_trader._write_copy_database
def crash(manager):
    original(manager)
    os._exit(17)
copy_trader._write_copy_database = crash
store = state.paper_store
with state.paper_control_store.locked(state.control_plane), exclusive_file_lock(store.lock_path):
    store.begin(**state.copy_trader.publication_identity())
    with state.paper_tickets._copy_transaction() as commit:
        state.paper_session.close_open_position(bar_idx=1, exit_time=2, exit_price=10001)
        commit()
"""
        result = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 17)
        restored = StudioState(self.root)
        self.assertIsNone(restored.paper_session.open_position)
        self.assertEqual(len(restored.paper_session.trades), 1)

    def test_saved_remote_chart_is_displayed_without_fetching_or_advancing(self):
        state = StudioState(self.root)
        from qrl.studio.market_feed import load_studio_candles

        feed = load_studio_candles(
            self.root, source="demo", symbol="US100.cash", timeframe="M15", limit=30
        )
        session = state.paper_session
        session.anchor_replay(feed["candles"], len(feed["candles"]) - 1)
        session.feed_identity = {
            "actual_source": "binance",
            "symbol": "US100.cash",
            "timeframe": "M15",
            "sha256": feed["sha256"],
            "location": "",
        }
        session.chart_cache = {key: feed[key] for key in ("candles", "sha256", "price_unit")}
        before = session.snapshot()
        with patch(
            "qrl.studio.server.load_studio_candles", side_effect=AssertionError("source fetch")
        ):
            result = restore_paper_chart(state)
        self.assertTrue(result["recovery_preview"])
        self.assertEqual(result["candles"], feed["candles"])
        self.assertEqual(session.snapshot(), before)
        self.assertEqual(state.active_candles, [])
        state.active_candles = [{"time": 123}]
        state.active_feed_identity = {"actual_source": "other"}
        with patch(
            "qrl.studio.server.load_studio_candles", side_effect=AssertionError("source fetch")
        ):
            restore_paper_chart(state)
        self.assertEqual(state.active_candles, [{"time": 123}])
        self.assertEqual(state.active_feed_identity, {"actual_source": "other"})
        session.feed_identity["actual_source"] = "demo"
        self.assertTrue(restore_paper_chart(state)["recovery_preview"])
        self.assertEqual(state.active_candles, [{"time": 123}])
        self.assertEqual(state.active_feed_identity, {"actual_source": "other"})
        session.chart_cache["candles"][0]["close"] += 1
        with self.assertRaises(InvariantViolationError):
            restore_paper_chart(state)

    def test_restart_preserves_position_breach_and_policy_identity(self):
        state = StudioState(self.root)
        store = state.paper_store
        session = state.paper_session
        with exclusive_file_lock(require_present(store, "fixture value is required").lock_path):
            require_present(store, "fixture value is required").begin()
            session.bind_instrument("US100.cash")
            session.place_manual_order(
                side="long",
                bar_idx=0,
                entry_time=1,
                entry_price=10000,
                stop_price=9900,
                target_price=11000,
                qty=1,
            )
            require_present(store, "fixture value is required").commit()
        restarted = StudioState(self.root)
        self.assertEqual(
            require_present(
                restarted.paper_session.open_position, "fixture value is required"
            ).entry_price,
            10000,
        )
        store = restarted.paper_store
        with exclusive_file_lock(require_present(store, "fixture value is required").lock_path):
            require_present(store, "fixture value is required").begin()
            with self.assertRaises(InvariantViolationError):
                restarted.paper_session.on_live_tick(price=1, timestamp=2)
            restarted.paper_session.step_to(
                [
                    {"time": 1, "open": 10000, "high": 10001, "low": 9999, "close": 10000},
                    {"time": 2, "open": 1, "high": 2, "low": 1, "close": 1},
                ],
                1,
            )
            require_present(store, "fixture value is required").commit()
        final = StudioState(self.root)
        self.assertTrue(final.paper_session.lockout_active)
        self.assertIsNone(final.paper_session.open_position)
        self.assertTrue(
            any(
                require_present(
                    final.paper_session.risk_ledger, "fixture value is required"
                ).breaches.values()
            )
        )
        with self.assertRaises(InvariantViolationError):
            final.account_registry.delete_account("configured_policy")
        self.config.write_text(self.config.read_text() + "\nchanged_setting: true\n")
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)

    def test_interrupted_mutation_requires_recovery_and_completed_save_recovers(self):
        state = StudioState(self.root)
        code = """
import os, sys
from pathlib import Path
from artifacts.atomic import exclusive_file_lock, write_json_atomic
from qrl.studio.server import StudioState
state = StudioState(Path(sys.argv[1]))
store = state.paper_store
with exclusive_file_lock(store.lock_path):
    store.begin()
    if sys.argv[2] == 'saved':
        store._save()
    os._exit(17)
"""
        result = subprocess.run(
            [sys.executable, "-c", code, str(self.root), "unsaved"], cwd=ROOT, check=False
        )
        self.assertEqual(result.returncode, 17)
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)
        # Reconcile this fixture's known no-op mutation before removing its marker.
        require_present(state.paper_store, "fixture value is required").intent.unlink()
        result = subprocess.run(
            [sys.executable, "-c", code, str(self.root), "saved"], cwd=ROOT, check=False
        )
        self.assertEqual(result.returncode, 17)
        restored = StudioState(self.root)
        self.assertFalse(
            require_present(restored.paper_store, "fixture value is required").intent.exists()
        )
        self.assertGreater(
            require_present(restored.paper_store, "fixture value is required").generation,
            require_present(state.paper_store, "fixture value is required").generation,
        )

    def test_checksum_and_concurrent_writer_fail_closed(self):
        first = StudioState(self.root)
        stale = StudioState(self.root)
        with exclusive_file_lock(
            require_present(first.paper_store, "fixture value is required").lock_path
        ):
            require_present(first.paper_store, "fixture value is required").begin()
            require_present(first.paper_store, "fixture value is required").commit()
        with (
            exclusive_file_lock(
                require_present(stale.paper_store, "fixture value is required").lock_path
            ),
            self.assertRaises(InvariantViolationError),
        ):
            require_present(stale.paper_store, "fixture value is required").begin()
        envelope = json.loads(
            require_present(first.paper_store, "fixture value is required").path.read_text()
        )
        envelope["payload"]["account"]["balance"] += 1
        require_present(first.paper_store, "fixture value is required").path.write_text(
            json.dumps(envelope)
        )
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)

    def test_missing_established_ledger_never_reprovisions(self):
        state = StudioState(self.root)
        store = state.paper_store
        with exclusive_file_lock(require_present(store, "fixture value is required").lock_path):
            require_present(store, "fixture value is required").begin()
            require_present(state.paper_session.risk_ledger, "fixture value is required").breaches[
                "daily"
            ] = True
            state.paper_session.lockout_active = True
            state.paper_session.breach_type = "daily"
            require_present(store, "fixture value is required").commit()
        saved = require_present(store, "fixture value is required").path.read_bytes()
        require_present(store, "fixture value is required").path.unlink()
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)
        with (
            exclusive_file_lock(require_present(store, "fixture value is required").lock_path),
            self.assertRaises(InvariantViolationError),
        ):
            require_present(store, "fixture value is required").begin()
        require_present(store, "fixture value is required").path.write_bytes(saved)
        restored = StudioState(self.root)
        self.assertTrue(
            require_present(
                restored.paper_session.risk_ledger, "fixture value is required"
            ).breaches["daily"]
        )
        self.assertEqual(
            require_present(restored.paper_store, "fixture value is required").generation,
            require_present(store, "fixture value is required").generation,
        )

    def test_control_files_cannot_be_reprovisioned_over_configured_identity(self):
        state = StudioState(self.root)
        gate = state.paper_control_store
        self.assertTrue(require_present(state.paper_store, "fixture value is required").created)
        self.assertTrue(require_present(gate, "fixture value is required").provision.exists())
        state.control_plane.pause()
        files = (
            require_present(gate, "fixture value is required").path,
            require_present(gate, "fixture value is required").lock_path,
            require_present(gate, "fixture value is required").provision,
        )
        saved = {path: path.read_bytes() for path in files}
        for missing in (
            (
                require_present(gate, "fixture value is required").path,
                require_present(gate, "fixture value is required").lock_path,
            ),
            (
                require_present(gate, "fixture value is required").path,
                require_present(gate, "fixture value is required").lock_path,
                require_present(gate, "fixture value is required").provision,
            ),
            (require_present(gate, "fixture value is required").provision,),
        ):
            with self.subTest(missing=missing):
                for path in missing:
                    path.unlink(missing_ok=True)
                with self.assertRaises(InvariantViolationError):
                    StudioState(self.root)
                for path, content in saved.items():
                    path.write_bytes(content)
        self.assertTrue(StudioState(self.root).control_plane.paused)

    def test_existing_demo_gate_binds_new_configured_account_without_reopening(self):
        root = self.root / "existing-demo"
        demo = StudioState(root)
        demo.control_plane.pause()
        config = root / "config/base/default.yaml"
        config.parent.mkdir(parents=True)
        copyfile(self.config, config)
        configured = StudioState(root)
        self.assertTrue(
            require_present(configured.paper_store, "fixture value is required").created
        )
        self.assertTrue(configured.control_plane.paused)
        self.assertEqual(
            require_present(
                require_present(
                    configured.paper_control_store, "fixture value is required"
                ).binding,
                "fixture binding is required",
            )["execution_namespace"],
            configured.paper_session.execution_namespace,
        )
        self.assertTrue(StudioState(root).control_plane.paused)

    def test_direct_copy_entry_cannot_bypass_ticket_or_journal(self):
        state = StudioState(self.root)
        order: dict[str, Any] = dict(
            symbol="US100.cash",
            side="long",
            qty=1,
            entry_price=100,
            stop_price=95,
            target_price=110,
            source_account_id="configured_policy",
        )
        with self.assertRaises(InvariantViolationError):
            require_present(state.copy_trader, "fixture value is required").fanout_order(**order)
        with (
            require_present(state.paper_control_store, "fixture value is required").locked(
                state.control_plane
            ),
            exclusive_file_lock(
                require_present(state.paper_store, "fixture value is required").lock_path
            ),
        ):
            require_present(state.paper_store, "fixture value is required").begin()
            try:
                with self.assertRaises(InvariantViolationError):
                    require_present(state.copy_trader, "fixture value is required").fanout_order(
                        **order
                    )
                require_present(state.paper_store, "fixture value is required").commit()
            finally:
                require_present(state.paper_store, "fixture value is required").end_scope()
        state.control_plane.pause()
        with self.assertRaises(InvariantViolationError):
            require_present(state.copy_trader, "fixture value is required").fanout_order(**order)
        self.assertEqual(
            require_present(state.copy_trader, "fixture value is required").status()[
                "open_positions"
            ],
            [],
        )

    def test_copy_profile_writes_require_matching_control_and_configured_journal(self):
        state = StudioState(self.root)
        store = state.paper_store
        with require_present(state.paper_control_store, "fixture value is required").locked(
            state.control_plane
        ):
            with (
                self.assertRaises(InvariantViolationError),
                state.paper_tickets._copy_transaction(),
            ):
                pass
            with exclusive_file_lock(require_present(store, "fixture value is required").lock_path):
                require_present(store, "fixture value is required").begin()
                try:
                    with self.assertRaises(InvariantViolationError):
                        require_present(
                            state.copy_trader, "fixture value is required"
                        ).upsert_account({"account_id": "direct", "label": "Direct"})
                    with state.paper_tickets._copy_transaction() as commit:
                        require_present(
                            state.copy_trader, "fixture value is required"
                        ).upsert_account({"account_id": "valid", "label": "Valid"})
                        commit()
                    require_present(store, "fixture value is required").commit()
                finally:
                    require_present(store, "fixture value is required").end_scope()
        restarted = StudioState(self.root)
        ids = [
            a["account_id"]
            for a in require_present(
                restarted.copy_trader, "fixture value is required"
            ).list_accounts()
        ]
        self.assertIn("valid", ids)
        self.assertNotIn("direct", ids)

    def test_configured_identity_detects_loss_of_database_and_copy_provision(self):
        state = StudioState(self.root)
        store = state.paper_store
        with (
            require_present(state.paper_control_store, "fixture value is required").locked(
                state.control_plane
            ),
            exclusive_file_lock(require_present(store, "fixture value is required").lock_path),
        ):
            require_present(store, "fixture value is required").begin()
            try:
                with state.paper_tickets._copy_transaction() as commit:
                    require_present(state.copy_trader, "fixture value is required").upsert_account(
                        {"account_id": "custom", "label": "Custom"}
                    )
                    commit()
                require_present(store, "fixture value is required").commit()
            finally:
                require_present(store, "fixture value is required").end_scope()
        provision = json.loads(
            require_present(store, "fixture value is required").provision.read_text()
        )
        self.assertTrue(provision["copy_ledger_id"])
        require_present(state.feature_store, "fixture value is required").db_path.unlink()
        (self.root / "logs/studio/paper/copy.provisioned.json").unlink()
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)

    def test_recovery_workspace_keeps_paper_mutations_locked(self):
        state = StudioState(self.root)
        store = require_present(state.paper_store, "configured store is required")
        with (
            require_present(state.paper_control_store, "control store is required").locked(
                state.control_plane
            ),
            exclusive_file_lock(store.lock_path),
        ):
            store.begin()
            try:
                with state.paper_tickets._copy_transaction() as commit:
                    require_present(state.copy_trader, "copy manager is required").upsert_account(
                        {"account_id": "custom", "label": "Custom"}
                    )
                    commit()
                store.commit()
            finally:
                store.end_scope()
        provision = self.root / "logs/studio/paper/copy.provisioned.json"
        provision.unlink()
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)
        recovery = StudioState(self.root, allow_recovery_workspace=True)
        self.assertTrue(recovery.copy_recovery_required)
        self.assertIsNone(recovery.copy_trader)
        self.assertFalse(provision.exists())
        with serve_studio(recovery, host="127.0.0.1", port=0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def post(route: str) -> Any:
                request = Request(
                    base + route, data=b"{}", headers={"Content-Type": "application/json"}
                )
                with urlopen(request, timeout=5) as response:
                    return json.load(response)

            try:
                with urlopen(base + "/", timeout=5) as response:
                    self.assertEqual(response.status, 200)
                with urlopen(base + "/api/copy-trader/status", timeout=5) as response:
                    copy_status = json.load(response)
                self.assertTrue(copy_status["recovery_required"])
                self.assertIn("custom", [row["account_id"] for row in copy_status["accounts"]])
                saved = store.path.read_bytes()
                chart = post("/api/chart/load")
                self.assertTrue(chart["recovery_preview"])
                self.assertGreater(len(chart["candles"]), 0)
                self.assertNotIn("account_snapshot", chart)
                self.assertEqual(store.path.read_bytes(), saved)
                self.assertEqual(recovery.active_candles, [])
                with self.assertRaises(HTTPError):
                    request = Request(
                        base + "/api/chart/load",
                        data=b'{"source":"binance"}',
                        headers={"Content-Type": "application/json"},
                    )
                    urlopen(request, timeout=5)
                for route in (
                    "/api/trade/manual",
                    "/api/control/resume",
                    "/api/copy-trader/accounts",
                ):
                    with self.assertRaises(HTTPError) as failure:
                        post(route)
                    self.assertEqual(failure.exception.code, 409)
                self.assertTrue(post("/api/control/pause")["paused"])
                self.assertFalse(provision.exists())
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_stale_configured_instance_can_pause_but_cannot_resume(self):
        first, stale = StudioState(self.root), StudioState(self.root)
        store = first.paper_store
        with (
            require_present(first.paper_control_store, "fixture value is required").locked(
                first.control_plane
            ),
            exclusive_file_lock(require_present(store, "fixture value is required").lock_path),
        ):
            require_present(store, "fixture value is required").begin()
            try:
                with first.paper_tickets._copy_transaction() as commit:
                    require_present(first.copy_trader, "fixture value is required").upsert_account(
                        {"account_id": "new", "label": "New"}
                    )
                    commit()
                require_present(store, "fixture value is required").commit()
            finally:
                require_present(store, "fixture value is required").end_scope()
        with serve_studio(stale, host="127.0.0.1", port=0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(route: Any) -> Any:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/control/{route}",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=5) as response:
                    return json.load(response)

            try:
                self.assertTrue(post("pause")["paused"])
                with self.assertRaises(HTTPError):
                    post("resume")
            finally:
                server.shutdown()
                thread.join(timeout=5)
        self.assertTrue(StudioState(self.root).control_plane.paused)

    def test_emergency_pause_survives_missing_or_corrupt_copy_database(self):
        for configured in (False, True):
            for damage in ("missing", "corrupt"):
                with self.subTest(configured=configured, damage=damage):
                    root = self.root if configured else self.root / f"demo-{damage}"
                    if configured and damage == "corrupt":
                        root = self.root / "configured-corrupt"
                        config = root / "config/base/default.yaml"
                        config.parent.mkdir(parents=True)
                        copyfile(self.config, config)
                    state = StudioState(root)
                    with ExitStack() as stack:
                        stack.enter_context(
                            require_present(
                                state.paper_control_store, "fixture value is required"
                            ).locked(state.control_plane)
                        )
                        if state.paper_store is not None:
                            stack.enter_context(exclusive_file_lock(state.paper_store.lock_path))
                            state.paper_store.begin()
                        try:
                            commit = stack.enter_context(state.paper_tickets._copy_transaction())
                            require_present(
                                state.copy_trader, "fixture value is required"
                            ).upsert_account({"account_id": "custom", "label": "Custom"})
                            commit()
                            if state.paper_store is not None:
                                state.paper_store.commit()
                        finally:
                            if state.paper_store is not None:
                                state.paper_store.end_scope()
                    path = require_present(state.feature_store, "fixture value is required").db_path
                    original = path.read_bytes()
                    if damage == "missing":
                        path.unlink()
                    else:
                        path.write_bytes(b"invalid DuckDB database")
                    with serve_studio(state, host="127.0.0.1", port=0) as server:
                        thread = Thread(target=server.serve_forever, daemon=True)
                        thread.start()

                        def post(route: Any, payload: Any) -> Any:
                            request = Request(
                                f"http://127.0.0.1:{server.server_port}{route}",
                                data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"},
                            )
                            with urlopen(request, timeout=5) as response:
                                return json.load(response)

                        try:
                            with self.assertRaises(HTTPError) as failed_flatten:
                                post("/api/control/flatten", {})
                            failure = json.load(failed_flatten.exception)
                            self.assertTrue(failure["paused"])
                            self.assertTrue(failure["flatten_deferred"])
                            self.assertTrue(state.control_plane.flatten_pending)
                            paused = post("/api/control/pause", {})
                            self.assertTrue(paused["paused"])
                            self.assertTrue(paused["pending_cancellation_deferred"])
                            gate = json.loads(
                                require_present(
                                    state.paper_control_store, "fixture value is required"
                                ).path.read_text()
                            )["payload"]
                            self.assertTrue(gate["paused"])
                            self.assertTrue(state.control_plane.paused)
                            with self.assertRaises(HTTPError):
                                post("/api/control/resume", {})
                            ticket = {
                                "request_id": "blocked",
                                "account_id": state.account_registry.active_account_id,
                                "symbol": "US100.cash",
                                "bar_idx": 0,
                                "quote_price": 100,
                                "action": "open",
                                "side": "long",
                                "qty": 1,
                                "entry_price": 100,
                                "stop_price": 95,
                                "target_price": 110,
                            }
                            with self.assertRaises(HTTPError):
                                post("/api/trade/ticket", ticket)
                            with self.assertRaises(InvariantViolationError):
                                state.paper_tickets.execute(
                                    ticket,
                                    registry=state.account_registry,
                                    symbol="US100.cash",
                                    candles=[
                                        {
                                            "time": 1,
                                            "open": 100,
                                            "high": 101,
                                            "low": 99,
                                            "close": 100,
                                        }
                                    ],
                                    copy=state.copy_trader,
                                )
                            with (
                                require_present(
                                    state.paper_control_store, "fixture value is required"
                                ).locked(state.control_plane),
                                self.assertRaises(InvariantViolationError),
                            ):
                                state.control_plane.resume()
                            with self.assertRaises((InvariantViolationError, duckdb.Error)):
                                StudioState(root)
                        finally:
                            server.shutdown()
                            thread.join(timeout=5)
                    path.write_bytes(original)
                    recovered = StudioState(root)
                    self.assertTrue(recovered.control_plane.paused)
                    self.assertTrue(recovered.control_plane.flatten_pending)
                    self.assertIn(
                        "custom",
                        [
                            a["account_id"]
                            for a in require_present(
                                recovered.copy_trader, "fixture value is required"
                            ).list_accounts()
                        ],
                    )
                    with serve_studio(recovered, host="127.0.0.1", port=0) as server:
                        thread = Thread(target=server.serve_forever, daemon=True)
                        thread.start()
                        try:
                            request = Request(
                                f"http://127.0.0.1:{server.server_port}/api/control/resume",
                                data=b"{}",
                                headers={"Content-Type": "application/json"},
                            )
                            with self.assertRaises(HTTPError), urlopen(request, timeout=5):
                                pass
                            request = Request(
                                f"http://127.0.0.1:{server.server_port}/api/control/flatten",
                                data=b"{}",
                                headers={"Content-Type": "application/json"},
                            )
                            with urlopen(request, timeout=5) as response:
                                self.assertTrue(json.load(response)["flattened"])
                            request = Request(
                                f"http://127.0.0.1:{server.server_port}/api/control/resume",
                                data=b"{}",
                                headers={"Content-Type": "application/json"},
                            )
                            with urlopen(request, timeout=5) as response:
                                self.assertFalse(json.load(response)["paused"])
                        finally:
                            server.shutdown()
                            thread.join(timeout=5)
                    self.assertFalse(StudioState(root).control_plane.paused)

    def test_flatten_closes_gate_when_configured_intent_is_unresolved(self):
        state = StudioState(self.root)
        store = state.paper_store
        with exclusive_file_lock(require_present(store, "fixture value is required").lock_path):
            require_present(store, "fixture value is required").begin()
            require_present(store, "fixture value is required").end_scope()
        with serve_studio(state, host="127.0.0.1", port=0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(route: Any) -> Any:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/control/{route}",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=5) as response:
                    return json.load(response)

            try:
                with self.assertRaises(HTTPError) as failed:
                    post("flatten")
                self.assertTrue(json.load(failed.exception)["flatten_deferred"])
                self.assertTrue(state.control_plane.paused)
                self.assertTrue(state.control_plane.flatten_pending)
                self.assertTrue(post("pause")["paused"])
                with self.assertRaises(HTTPError):
                    post("resume")
            finally:
                server.shutdown()
                thread.join(timeout=5)
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)
        # The fixture has no published mutation, so the original ledger is intact.
        require_present(store, "fixture value is required").intent.unlink()
        recovered = StudioState(self.root)
        self.assertTrue(recovered.control_plane.paused)
        self.assertTrue(recovered.control_plane.flatten_pending)

    def test_http_flatten_crash_after_gate_close_keeps_intent(self):
        code = """
import os, sys
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen
from qrl.studio.server import StudioState, serve_studio
state = StudioState(Path(sys.argv[1]))
state.copy_trader._check_revision = lambda: os._exit(19)
with serve_studio(state, host="127.0.0.1", port=0) as server:
    Thread(target=server.serve_forever, daemon=True).start()
    urlopen(Request(f"http://127.0.0.1:{server.server_port}/api/control/flatten",
                    data=b"{}", headers={"Content-Type": "application/json"}), timeout=5)
"""
        result = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 19)
        recovered = StudioState(self.root)
        self.assertTrue(recovered.control_plane.paused)
        self.assertTrue(recovered.control_plane.flatten_pending)
        self.assertFalse(recovered.control_plane.flattened)

    def test_configured_ticket_retry_after_copy_publish_failure(self):
        state = StudioState(self.root)
        state.paper_tickets.quantity_step = 0.01
        with serve_studio(state, host="127.0.0.1", port=0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(path: Any, body: Any) -> Any:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}{path}",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=5) as response:
                    return json.load(response)

            try:
                feed = post("/api/chart/load", {"source": "demo", "symbol": "US100.cash"})
                bars = feed["candles"]
                quote = bars[-1]["close"]
                post("/api/copy-trader/settings", {"auto_mirror_enabled": True})
                ticket = {
                    "request_id": "retry-configured",
                    "account_id": "configured_policy",
                    "symbol": "US100.cash",
                    "bar_idx": len(bars) - 1,
                    "quote_price": quote,
                    "action": "open",
                    "side": "long",
                    "qty": 1,
                    "entry_price": quote,
                    "stop_price": quote - 20,
                    "target_price": quote + 40,
                }
                with (
                    patch.object(
                        copy_trader, "_write_copy_database", side_effect=RuntimeError("fixture")
                    ),
                    self.assertRaises(HTTPError),
                ):
                    post("/api/trade/ticket", ticket)
                self.assertIsNone(state.paper_session.open_position)
                self.assertNotIn(ticket["request_id"], state.paper_tickets._receipts)
                self.assertFalse(
                    require_present(state.paper_store, "fixture value is required").intent.exists()
                )
                opened = post("/api/trade/ticket", ticket)
                self.assertEqual(opened["copy_receipt"]["open"]["filled_count"], 2)
                self.assertEqual(
                    len(
                        require_present(state.copy_trader, "fixture value is required").status()[
                            "open_positions"
                        ]
                    ),
                    2,
                )
                self.assertEqual(post("/api/trade/ticket", ticket), opened)
            finally:
                server.shutdown()
                thread.join(timeout=5)
        restarted = StudioState(self.root)
        self.assertIsNotNone(restarted.paper_session.open_position)
        self.assertEqual(
            len(
                require_present(restarted.copy_trader, "fixture value is required").status()[
                    "open_positions"
                ]
            ),
            2,
        )

    def test_crash_after_copy_commit_recovers_demo_and_blocks_incomplete_configured(self):
        code = """
import os, sys
from contextlib import ExitStack
from pathlib import Path
from artifacts.atomic import exclusive_file_lock, write_json_atomic
from qrl.studio import copy_trader
from qrl.studio.server import StudioState
state = StudioState(Path(sys.argv[1]))
state.paper_tickets.quantity_step = 0.01
original = copy_trader._write_copy_database
def crash(manager):
    original(manager)
    os._exit(17)
copy_trader._write_copy_database = crash
with ExitStack() as stack:
    stack.enter_context(state.paper_control_store.locked(state.control_plane))
    if state.paper_store is not None:
        stack.enter_context(exclusive_file_lock(state.paper_store.lock_path))
        state.paper_store.begin()
    commit = stack.enter_context(state.paper_tickets._copy_transaction())
    state.copy_trader.set_auto_mirror(True)
    import hashlib, json
    bars = [{"time": 10, "open": 10000, "high": 10001, "low": 9999, "close": 10000}]
    digest = hashlib.sha256(json.dumps(bars, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    state.paper_session.anchor_replay(bars, 0)
    state.paper_session.bind_feed({"actual_source": "demo", "symbol": "US100.cash", "timeframe": "M1", "sha256": digest, "location": ""})
    state.paper_session.chart_cache = {"candles": bars, "sha256": digest, "price_unit": None}
    state.paper_tickets.execute(
        {"request_id": "crash-ticket", "account_id": state.account_registry.active_account_id,
         "symbol": "US100.cash", "bar_idx": 0, "quote_price": 10000, "action": "open",
         "side": "long", "qty": 1, "entry_price": 10000, "stop_price": 9995,
         "target_price": 10010},
        registry=state.account_registry, symbol="US100.cash",
        candles=[{"time": 10, "open": 10000, "high": 10001, "low": 9999, "close": 10000}],
        copy=state.copy_trader,
    )
    commit()
"""
        demo = self.root / "demo"
        result = subprocess.run([sys.executable, "-c", code, str(demo)], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 17)
        resumed = StudioState(demo)
        self.assertIsNotNone(resumed.paper_session.open_position)
        self.assertEqual(
            len(
                require_present(resumed.copy_trader, "fixture value is required").status()[
                    "open_positions"
                ]
            ),
            2,
        )
        self.assertIn("crash-ticket", resumed.paper_tickets._receipts)
        ticket = {
            "request_id": "crash-ticket",
            "account_id": "acc_100k",
            "symbol": "US100.cash",
            "bar_idx": 0,
            "quote_price": 10000,
            "action": "open",
            "side": "long",
            "qty": 1,
            "entry_price": 10000,
            "stop_price": 9995,
            "target_price": 10010,
        }
        with (
            require_present(resumed.paper_control_store, "fixture value is required").locked(
                resumed.control_plane
            ),
            resumed.paper_tickets._copy_transaction() as commit,
        ):
            receipt = resumed.paper_tickets.execute(
                ticket,
                registry=resumed.account_registry,
                symbol="US100.cash",
                candles=[],
                copy=resumed.copy_trader,
            )
            commit()
        self.assertEqual(receipt["copy_receipt"]["open"]["filled_count"], 2)
        self.assertEqual(
            len(
                require_present(resumed.copy_trader, "fixture value is required").status()[
                    "open_positions"
                ]
            ),
            2,
        )
        result = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 17)
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)

    def test_control_pause_flatten_restart_and_direct_ticket(self):
        def action(state: Any, path: Any) -> Any:
            with serve_studio(state, host="127.0.0.1", port=0) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    req = Request(
                        f"http://127.0.0.1:{server.server_port}/api/control/{path}",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                    )
                    with urlopen(req, timeout=5) as response:
                        return json.load(response)
                finally:
                    server.shutdown()
                    thread.join(timeout=5)

        def direct_ticket(state: Any) -> Any:
            store = state.paper_store
            with (
                state.paper_control_store.locked(state.control_plane),
                exclusive_file_lock(store.lock_path),
            ):
                store.begin()
                try:
                    with state.paper_tickets._copy_transaction() as commit:
                        state.account_registry.switch_account("configured_policy")
                        state.paper_session = state.account_registry.active_session()
                        state.paper_session.bind_feed(
                            {
                                "actual_source": "demo",
                                "symbol": "US100.cash",
                                "timeframe": "M1",
                                "sha256": "fixture",
                                "location": "",
                            }
                        )
                        result = state.paper_tickets.execute(
                            {
                                "request_id": "direct",
                                "account_id": "configured_policy",
                                "symbol": "US100.cash",
                                "bar_idx": 0,
                                "quote_price": 100,
                                "action": "open",
                                "side": "long",
                                "entry_price": 100,
                                "stop_price": 95,
                                "target_price": 110,
                                "qty": 1,
                            },
                            registry=state.account_registry,
                            symbol="US100.cash",
                            candles=[
                                {"time": 1, "open": 100, "high": 101, "low": 99, "close": 100}
                            ],
                            copy=state.copy_trader,
                            entries_allowed=True,
                        )
                        commit()
                    store.commit()
                    return result
                except Exception:
                    if store.active:
                        store.abort()
                    raise
                finally:
                    store.end_scope()

        first = StudioState(self.root)
        self.assertTrue(action(first, "pause")["paused"])
        second = StudioState(self.root)
        self.assertTrue(second.control_plane.paused)
        for state in (first, second):
            with self.assertRaises(InvariantViolationError):
                direct_ticket(state)
        self.assertTrue(action(second, "flatten")["flattened"])
        third = StudioState(self.root)
        self.assertTrue(third.control_plane.flattened)
        with self.assertRaises(InvariantViolationError):
            direct_ticket(third)
        self.assertFalse(action(third, "resume")["paused"])
        fourth = StudioState(self.root)
        self.assertFalse(fourth.control_plane.paused)
        self.assertIsNotNone(direct_ticket(fourth)["open_position"])

    def test_control_intent_crash_and_missing_state_fail_closed(self):
        StudioState(self.root)
        code = """
import os, sys
from pathlib import Path
from qrl.studio.server import StudioState
s = StudioState(Path(sys.argv[1]))
with s.paper_control_store.locked(s.control_plane):
    s.paper_control_store.close_for_action(s.control_plane, 'flatten')
    os._exit(19)
"""
        result = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 19)
        recovered = StudioState(self.root)
        self.assertTrue(recovered.control_plane.paused)
        self.assertFalse(recovered.control_plane.flattened)
        self.assertTrue(recovered.control_plane.flatten_pending)
        with (
            require_present(recovered.paper_control_store, "fixture value is required").locked(
                recovered.control_plane
            ),
            self.assertRaises(InvariantViolationError),
        ):
            recovered.control_plane.resume()
        saved = require_present(
            recovered.paper_control_store, "fixture value is required"
        ).path.read_bytes()
        require_present(recovered.paper_control_store, "fixture value is required").path.unlink()
        with self.assertRaises(InvariantViolationError):
            StudioState(self.root)
        require_present(
            recovered.paper_control_store, "fixture value is required"
        ).path.write_bytes(saved)
        self.assertTrue(StudioState(self.root).control_plane.paused)

    def test_control_serializes_other_writer_without_config(self):
        root = self.root / "demo-only"
        first, second = StudioState(root), StudioState(root)
        entered, finished = Event(), Event()
        results = []

        def attempt():
            entered.set()
            try:
                second.paper_tickets.execute(
                    {
                        "request_id": "race",
                        "account_id": "acc_100k",
                        "symbol": "US100.cash",
                        "bar_idx": 0,
                        "quote_price": 100,
                        "action": "open",
                        "side": "long",
                        "entry_price": 100,
                        "stop_price": 95,
                        "target_price": 110,
                        "qty": 1,
                    },
                    registry=second.account_registry,
                    symbol="US100.cash",
                    candles=[{"time": 1, "open": 100, "high": 101, "low": 99, "close": 100}],
                    copy=None,
                )
                results.append("opened")
            except InvariantViolationError:
                results.append("blocked")
            finally:
                finished.set()

        with require_present(first.paper_control_store, "fixture value is required").locked(
            first.control_plane
        ):
            require_present(
                first.paper_control_store, "fixture value is required"
            ).close_for_action(first.control_plane, "pause")
            thread = Thread(target=attempt, daemon=True)
            thread.start()
            self.assertTrue(entered.wait(5))
            self.assertFalse(finished.wait(0.1))
        thread.join(timeout=5)
        self.assertEqual(results, ["blocked"])
        self.assertTrue(StudioState(root).control_plane.paused)

    def test_direct_configured_ticket_requires_journal_and_resume_is_explicit(self):
        state = StudioState(self.root)
        ticket = {
            "request_id": "unjournaled",
            "account_id": "configured_policy",
            "symbol": "US100.cash",
            "bar_idx": 0,
            "quote_price": 100,
            "action": "open",
            "side": "long",
            "entry_price": 100,
            "stop_price": 95,
            "target_price": 110,
            "qty": 1,
        }
        with self.assertRaises(InvariantViolationError):
            state.paper_tickets.execute(
                ticket,
                registry=state.account_registry,
                symbol="US100.cash",
                candles=[{"time": 1, "open": 100, "high": 101, "low": 99, "close": 100}],
                copy=None,
            )
        state.control_plane.pause()
        with require_present(state.paper_control_store, "fixture value is required").locked(
            state.control_plane
        ):
            self.assertTrue(state.control_plane.paused)
        with self.assertRaises(InvariantViolationError):
            state.control_plane.resume()
        with self.assertRaises(InvariantViolationError):
            state.control_plane.flatten()
        with require_present(state.paper_control_store, "fixture value is required").locked(
            state.control_plane
        ):
            self.assertTrue(state.control_plane.paused)
        self.assertTrue(StudioState(self.root).control_plane.paused)

    def test_http_ticket_and_feed_restore_after_restart(self):
        def run(state: Any, previous: Any = None) -> Any:
            with serve_studio(state, host="127.0.0.1", port=0) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()

                def post(path: Any, body: Any) -> Any:
                    request = Request(
                        f"http://127.0.0.1:{server.server_port}{path}",
                        data=json.dumps(body).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urlopen(request, timeout=5) as response:
                        return json.load(response)

                try:
                    feed = post("/api/chart/load", {"source": "demo", "symbol": "US100.cash"})
                    bars = feed["candles"]
                    quote = bars[-1]["close"]
                    ticket = {
                        "request_id": "configured-one",
                        "account_id": "configured_policy",
                        "symbol": "US100.cash",
                        "bar_idx": len(bars) - 1,
                        "quote_price": quote,
                        "action": "open",
                        "side": "long",
                        "entry_price": quote,
                        "stop_price": quote - 20,
                        "target_price": quote + 40,
                        "qty": 1,
                    }
                    result = post("/api/trade/ticket", ticket)
                    if previous is not None:
                        self.assertEqual(result, previous)
                    self.assertEqual(state.paper_session.next_trade_id, 2)
                    return result
                finally:
                    server.shutdown()
                    thread.join(timeout=5)

        receipt = run(StudioState(self.root))
        run(StudioState(self.root), receipt)
