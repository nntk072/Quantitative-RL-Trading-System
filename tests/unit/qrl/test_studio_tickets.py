"""Exercise scoped paper tickets, follower isolation and persisted receipts."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Any, cast
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import duckdb
from qrl.studio import copy_trader
from qrl.studio.copy_trader import CopyTraderManager
from qrl.studio.feature_lab import ResearchFeatureStore
from qrl.studio.replay import StudioAccountRegistry
from qrl.studio.server import StudioState, serve_studio
from qrl.studio.tickets import PaperTicketService

from artifacts.invariants import InvariantViolationError, require_present


def bind_fixture_feed(registry: StudioAccountRegistry, candles: list[dict[str, Any]]) -> None:
    """Bind the same verified demo chart that a ticket endpoint would load."""
    session = registry.active_session()
    digest = hashlib.sha256(
        json.dumps(candles, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    session.bind_feed(
        {
            "actual_source": "demo",
            "symbol": "US100.cash",
            "timeframe": "M1",
            "location": "",
            "sha256": digest,
        }
    )
    session.anchor_replay(candles, len(candles) - 1)
    session.chart_cache = {"candles": candles, "sha256": digest, "price_unit": "index points"}
    session.feed_bar_count = len(candles)


class CopyInstrumentTests(TestCase):
    def test_micro_futures_use_whole_contracts_and_their_own_multiplier(self):
        manager = CopyTraderManager()
        for account in manager.list_accounts():
            manager.delete_account(account["account_id"])
        manager.upsert_account(
            {
                "account_id": "micro",
                "symbol_map": {"NQ=F": "MNQ"},
                "sizing_mode": "fixed_qty",
                "size_value": 1.8,
            }
        )
        manager.upsert_account(
            {
                "account_id": "small",
                "symbol_map": {"NQ=F": "MNQ"},
                "sizing_mode": "fixed_qty",
                "size_value": 0.5,
            }
        )
        manager.upsert_account({"account_id": "unknown", "symbol_map": {"NQ=F": "ES"}})
        receipt = manager.fanout_order(
            symbol="NQ=F",
            side="long",
            qty=1,
            entry_price=100,
            stop_price=95,
            target_price=110,
            source_account_id="source",
            source_point_value=20,
        )
        results = {row["account_id"]: row for row in receipt["results"]}
        self.assertEqual(results["micro"]["qty"], 1)
        self.assertEqual(results["small"]["reason"], "SIZING_BELOW_STEP")
        self.assertEqual(results["unknown"]["reason"], "UNVERIFIED_SYMBOL_MAPPING")
        manager.mark_source("source", price=102)
        account = next(a for a in manager.list_accounts() if a["account_id"] == "micro")
        self.assertEqual(account["equity_usd"], account["account_size_usd"] + 4)
        partial = manager.close_source("source", price=103, fraction=0.5)
        self.assertEqual(partial["results"][0]["status"], "BLOCKED")
        closed = manager.close_source("source", price=103)
        self.assertEqual(closed["results"][0]["pnl_usd"], 6)


class PaperTicketTests(TestCase):
    def setUp(self):
        self.registry = StudioAccountRegistry()
        self.service = PaperTicketService(0.01)
        self.copy = CopyTraderManager()
        self.candles = [{"time": 10, "open": 100, "high": 101, "low": 99, "close": 100}]
        bind_fixture_feed(self.registry, self.candles)
        self.ticket = {
            "request_id": "one",
            "account_id": "acc_100k",
            "symbol": "US100.cash",
            "bar_idx": 0,
            "quote_price": 100,
            "action": "open",
            "side": "long",
            "entry_price": 100,
            "stop_price": 95,
            "target_price": 110,
            "qty": 2,
        }

    def execute(self, payload: Any) -> Any:
        return self.service.execute(
            payload,
            registry=self.registry,
            symbol="US100.cash",
            candles=self.candles,
            copy=self.copy,
        )

    def test_scope_quote_step_and_idempotency(self):
        for update in (
            {"account_id": "acc_50k"},
            {"symbol": "OTHER"},
            {"quote_price": 101},
            {"qty": 0.015},
            {"entry_price": 101},
        ):
            with self.subTest(update=update), self.assertRaises(InvariantViolationError):
                self.execute({**self.ticket, **update})
        first = self.execute(self.ticket)
        self.assertEqual(self.execute(self.ticket), first)
        with self.assertRaises(InvariantViolationError):
            self.execute({**self.ticket, "qty": 3})
        self.registry.switch_account("acc_50k")
        with self.assertRaises(InvariantViolationError):
            self.execute(self.ticket)
        self.assertIsNone(self.registry.active_session().open_position)

    def test_published_ticks_are_enforced_before_paper_mutation(self):
        session = self.registry.active_session()
        session.bind_feed({"actual_source": "yfinance", "symbol": "NQ=F", "timeframe": "M1"})
        ticket = {**self.ticket, "symbol": "NQ=F", "qty": 1}

        def execute(payload: dict[str, Any]) -> dict[str, Any]:
            return self.service.execute(
                payload, registry=self.registry, symbol="NQ=F", candles=self.candles, copy=self.copy
            )

        with self.assertRaisesRegex(InvariantViolationError, "instrument tick"):
            execute({**ticket, "stop_price": 95.13})
        self.assertIsNone(session.open_position)
        execute(ticket)
        with self.assertRaisesRegex(InvariantViolationError, "instrument tick"):
            execute({**ticket, "request_id": "bracket", "action": "brackets", "stop_price": 95.13})
        assert session.open_position is not None
        self.assertEqual(session.open_position.bracket.stop_price, 95)

    def test_binance_tick_metadata_is_required_for_new_orders(self):
        session = self.registry.active_session()
        session.bind_feed({"actual_source": "binance", "symbol": "BTCUSDT", "timeframe": "M1"})
        ticket = {**self.ticket, "symbol": "BTCUSDT"}
        with (
            patch("qrl.studio.tickets.get_binance_tick_size", return_value=None),
            self.assertRaisesRegex(InvariantViolationError, "tick size is unavailable"),
        ):
            self.service.execute(
                ticket,
                registry=self.registry,
                symbol="BTCUSDT",
                candles=self.candles,
                copy=self.copy,
            )
        self.assertIsNone(session.open_position)
        with (
            patch("qrl.studio.tickets.get_binance_tick_size", return_value=0.01),
            self.assertRaisesRegex(InvariantViolationError, "instrument tick"),
        ):
            self.service.execute(
                {**ticket, "stop_price": 95.123},
                registry=self.registry,
                symbol="BTCUSDT",
                candles=self.candles,
                copy=self.copy,
            )
        self.assertIsNone(session.open_position)

    def test_paused_entries_and_stale_cursor_are_rejected(self):
        with self.assertRaises(InvariantViolationError):
            self.service.execute(
                self.ticket,
                registry=self.registry,
                symbol="US100.cash",
                candles=self.candles,
                copy=self.copy,
                entries_allowed=False,
            )
        self.registry.active_session().cursor_idx = 1
        self.candles.append(dict(self.candles[0]))
        with self.assertRaises(InvariantViolationError):
            self.execute(self.ticket)

    def test_scale_reverse_and_follower_failure_do_not_repeat_principal(self):
        self.copy.set_auto_mirror(True)
        self.copy.upsert_account({"account_id": "blocked", "label": "Blocked", "locked": True})
        opened = self.execute(self.ticket)
        self.assertTrue(
            any(
                r["account_id"] == "blocked" and r["status"] == "BLOCKED"
                for r in opened["copy_receipt"]["open"]["results"]
            )
        )
        scaled = self.execute(
            {**self.ticket, "request_id": "scale", "action": "scale", "fraction": 0.5}
        )
        self.assertEqual(scaled["open_position"]["qty"], 1)
        self.execute({**self.ticket, "request_id": "scale", "action": "scale", "fraction": 0.5})
        self.assertEqual(len(self.registry.active_session().trades), 1)
        with patch.object(self.copy, "fanout_order", side_effect=RuntimeError("fixture failure")):
            reverse = self.execute({**self.ticket, "request_id": "reverse", "action": "reverse"})
            self.assertEqual(reverse["open_position"]["side"], "short")
            self.assertEqual(reverse["copy_receipt"]["status"], "failed")
            self.execute({**self.ticket, "request_id": "reverse", "action": "reverse"})
        self.assertEqual(len(self.registry.active_session().trades), 2)

    def test_scale_requires_valid_quantity_increments(self):
        self.service.quantity_step = 1.0
        self.execute({**self.ticket, "qty": 1})
        scale = {**self.ticket, "request_id": "scale", "action": "scale", "fraction": 0.5}
        with self.assertRaises(InvariantViolationError):
            self.execute(scale)
        position = require_present(
            self.registry.active_session().open_position, "position required"
        )
        self.assertEqual(position.qty, 1)
        self.assertEqual(self.registry.active_session().trades, [])
        self.execute({**self.ticket, "request_id": "close", "action": "close"})
        self.execute({**self.ticket, "request_id": "two", "qty": 2})
        scaled = self.execute({**scale, "request_id": "whole-scale"})
        self.assertEqual(scaled["open_position"]["qty"], 1)

    def test_pending_move_and_brackets_use_current_quote(self):
        pending = {
            **self.ticket,
            "action": "pending",
            "order_type": "limit",
            "entry_price": 98,
            "stop_price": 93,
            "target_price": 108,
        }
        result = self.execute(pending)
        order_id = result["pending_orders"][0]["order_id"]
        move = {**self.ticket, "request_id": "move", "action": "move", "order_id": order_id}
        with self.assertRaises(InvariantViolationError):
            self.execute({**move, "trigger_price": 101})
        self.assertEqual(
            self.execute({**move, "trigger_price": 97})["pending_orders"][0]["trigger_price"], 97
        )
        self.execute({**self.ticket, "request_id": "open"})
        be = self.execute({**self.ticket, "request_id": "be", "action": "breakeven"})
        self.assertEqual(be["open_position"]["stop_price"], 100)
        with self.assertRaises(InvariantViolationError):
            self.execute(
                {**self.ticket, "request_id": "bad", "action": "brackets", "stop_price": 101}
            )

    def test_bracket_update_reports_copy_failure_without_repeating_principal(self):
        self.execute(self.ticket)
        change = {
            **self.ticket,
            "request_id": "bracket-change",
            "action": "brackets",
            "stop_price": 96,
        }
        with patch.object(self.copy, "update_source_brackets", side_effect=RuntimeError("fixture")):
            result = self.execute(change)
        self.assertEqual(result["copy_receipt"]["status"], "failed")
        self.assertEqual(result["open_position"]["stop_price"], 96)
        self.assertEqual(self.execute(change), result)

    def test_copy_ledger_survives_restart_and_marks_each_follower(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = StudioState(root)
            bind_fixture_feed(state.account_registry, self.candles)
            state.paper_tickets.quantity_step = 0.01
            store = state.feature_store
            self.assertIsNone(require_present(store, "fixture value is required").load_copy_state())
            self.assertEqual(
                require_present(store, "fixture value is required").list_copy_accounts(), []
            )
            with (
                require_present(state.paper_control_store, "fixture value is required").locked(
                    state.control_plane
                ),
                state.paper_tickets._copy_transaction() as commit,
            ):
                require_present(state.copy_trader, "fixture value is required").set_auto_mirror(
                    True
                )
                opened = state.paper_tickets.execute(
                    self.ticket,
                    registry=state.account_registry,
                    symbol="US100.cash",
                    candles=self.candles,
                    copy=state.copy_trader,
                )
                require_present(state.copy_trader, "fixture value is required").mark_source(
                    "acc_100k", price=102
                )
                commit()
            receipt = opened["copy_receipt"]["open"]
            self.assertEqual(receipt["filled_count"], 2)
            resumed = StudioState(root)
            self.assertTrue(
                require_present(
                    resumed.copy_trader, "fixture value is required"
                ).auto_mirror_enabled
            )
            self.assertEqual(
                len(
                    require_present(resumed.copy_trader, "fixture value is required").status()[
                        "open_positions"
                    ]
                ),
                2,
            )
            with (
                require_present(resumed.paper_control_store, "fixture value is required").locked(
                    resumed.control_plane
                ),
                resumed.paper_tickets._copy_transaction() as commit,
            ):
                closed = require_present(
                    resumed.copy_trader, "fixture value is required"
                ).close_source("acc_100k", price=103)
                commit()
            self.assertEqual(len(closed["results"]), 2)
            self.assertTrue(all(r["pnl_usd"] > 0 for r in closed["results"]))
            self.assertEqual(
                require_present(
                    StudioState(root).copy_trader, "fixture value is required"
                ).status()["open_positions"],
                [],
            )

    def test_store_backed_copy_rejects_direct_and_stale_mutations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, stale = StudioState(root), StudioState(root)
            fresh_store_manager = CopyTraderManager(ResearchFeatureStore(root))
            self.assertIsNone(
                require_present(first.feature_store, "fixture value is required").load_copy_state()
            )
            for manager in (first.copy_trader, stale.copy_trader, fresh_store_manager):
                before = require_present(manager, "fixture value is required").status()
                for mutation in cast(
                    tuple[Callable[[], object], ...],
                    (
                        lambda manager=manager: manager.upsert_account(
                            {"account_id": "new", "label": "New"}
                        ),
                        lambda manager=manager: manager.delete_account("follower_lucid_50k"),
                        lambda manager=manager: manager.close_source("acc_100k", price=100),
                        lambda manager=manager: manager.mark_source("acc_100k", price=100),
                        lambda manager=manager: manager.set_auto_mirror(True),
                        lambda manager=manager: manager.apply_group_preset("topstep_3x_50k"),
                        lambda manager=manager: manager.flatten_all(),
                        lambda manager=manager: manager.update_source_brackets(
                            "acc_100k", stop=95, target=110
                        ),
                        lambda manager=manager: manager.fanout_order(
                            symbol="US100.cash",
                            side="long",
                            qty=1,
                            entry_price=100,
                            stop_price=95,
                            target_price=110,
                        ),
                    ),
                ):
                    with self.assertRaises(InvariantViolationError):
                        mutation()
                self.assertEqual(
                    require_present(manager, "fixture value is required").status(), before
                )
            for name in ("save_copy_account", "save_copy_state", "delete_copy_account"):
                self.assertFalse(hasattr(first.feature_store, name))
            with self.assertRaises(InvariantViolationError):
                copy_trader._write_copy_database(
                    require_present(first.copy_trader, "fixture copy is required")
                )
            with (
                self.assertRaises(InvariantViolationError),
                first.paper_tickets._copy_transaction(),
            ):
                pass
            with require_present(first.paper_control_store, "fixture value is required").locked(
                first.control_plane
            ):
                with first.paper_tickets._copy_transaction() as commit:
                    require_present(first.copy_trader, "fixture value is required").upsert_account(
                        {"account_id": "new", "label": "New"}
                    )
                    require_present(first.copy_trader, "fixture value is required").set_auto_mirror(
                        True
                    )
                    first.paper_tickets.quantity_step = 0.01
                    bind_fixture_feed(first.account_registry, self.candles)
                    first.paper_tickets.execute(
                        self.ticket,
                        registry=first.account_registry,
                        symbol="US100.cash",
                        candles=self.candles,
                        copy=first.copy_trader,
                    )
                    commit()
                first.control_plane.pause()
            self.assertEqual(
                len(
                    require_present(first.copy_trader, "fixture value is required").status()[
                        "open_positions"
                    ]
                ),
                3,
            )
            for mutation in cast(
                tuple[Callable[[], object], ...],
                (
                    lambda: require_present(
                        stale.copy_trader, "fixture value is required"
                    ).close_source("acc_100k", price=100),
                    lambda: require_present(
                        stale.copy_trader, "fixture value is required"
                    ).upsert_account({"account_id": "new", "label": "Old"}),
                ),
            ):
                with self.assertRaises(InvariantViolationError):
                    mutation()
            with require_present(stale.paper_control_store, "fixture value is required").locked(
                stale.control_plane
            ):
                self.assertTrue(stale.control_plane.paused)
                with (
                    self.assertRaises(InvariantViolationError),
                    stale.paper_tickets._copy_transaction(),
                ):
                    pass
            with serve_studio(stale, host="127.0.0.1", port=0) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    for route, payload in (
                        ("/api/copy-trader/accounts", {"account_id": "new", "label": "Old"}),
                        ("/api/copy-trader/flatten", {}),
                    ):
                        request = Request(
                            f"http://127.0.0.1:{server.server_port}{route}",
                            data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        with self.assertRaises(HTTPError), urlopen(request, timeout=5):
                            pass
                finally:
                    server.shutdown()
                    thread.join(timeout=5)
            restarted = StudioState(root)
            self.assertTrue(restarted.control_plane.paused)
            self.assertEqual(
                len(
                    require_present(restarted.copy_trader, "fixture value is required").status()[
                        "open_positions"
                    ]
                ),
                3,
            )
            self.assertIn(
                "new",
                [
                    a["account_id"]
                    for a in require_present(
                        restarted.copy_trader, "fixture value is required"
                    ).list_accounts()
                ],
            )
            with (
                require_present(restarted.paper_control_store, "fixture value is required").locked(
                    restarted.control_plane
                ),
                restarted.paper_tickets._copy_transaction(),
            ):
                require_present(restarted.copy_trader, "fixture value is required").close_source(
                    "acc_100k", price=103
                )
                require_present(restarted.copy_trader, "fixture value is required").delete_account(
                    "new"
                )
            self.assertIn(
                "new",
                [
                    a["account_id"]
                    for a in require_present(
                        StudioState(root).copy_trader, "fixture value is required"
                    ).list_accounts()
                ],
            )
            self.assertEqual(
                len(
                    require_present(restarted.copy_trader, "fixture value is required").status()[
                        "open_positions"
                    ]
                ),
                3,
            )

    def test_copy_publish_failure_rolls_back_profiles_and_ledger(self):
        with TemporaryDirectory() as directory:
            state = StudioState(Path(directory))
            before = require_present(state.copy_trader, "fixture value is required").status()
            snapshot = copy_trader._copy_database_snapshot
            calls = 0

            def fail_after_writes(conn):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("fixture failure before commit")
                return snapshot(conn)

            with (
                require_present(state.paper_control_store, "fixture value is required").locked(
                    state.control_plane
                ),
                self.assertRaises(RuntimeError),
                patch.object(copy_trader, "_copy_database_snapshot", side_effect=fail_after_writes),
                state.paper_tickets._copy_transaction() as commit,
            ):
                require_present(state.copy_trader, "fixture value is required").upsert_account(
                    {"account_id": "new", "label": "New"}
                )
                commit()
            self.assertEqual(
                require_present(state.copy_trader, "fixture value is required").status(), before
            )
            self.assertIsNone(
                require_present(state.feature_store, "fixture value is required").load_copy_state()
            )
            self.assertEqual(
                require_present(
                    state.feature_store, "fixture value is required"
                ).list_copy_accounts(),
                [],
            )
            with self.assertRaises(InvariantViolationError):
                StudioState(Path(directory))

    def test_established_copy_ledger_loss_requires_recovery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = StudioState(root)
            with (
                require_present(state.paper_control_store, "fixture value is required").locked(
                    state.control_plane
                ),
                state.paper_tickets._copy_transaction() as commit,
            ):
                require_present(state.copy_trader, "fixture value is required").upsert_account(
                    {"account_id": "new", "label": "New"}
                )
                commit()
            provision = root / "logs/studio/paper/copy.provisioned.json"
            original = provision.read_bytes()
            provision.unlink()
            with self.assertRaises(InvariantViolationError):
                StudioState(root)

            provision.write_bytes(original)
            with duckdb.connect(
                str(require_present(state.feature_store, "fixture value is required").db_path)
            ) as conn:
                conn.execute("BEGIN TRANSACTION")
                conn.execute("DELETE FROM copy_state")
                conn.execute("DELETE FROM copy_accounts")
                conn.execute("COMMIT")
            with self.assertRaises(InvariantViolationError):
                StudioState(root)

    def test_http_copy_publish_failure_rolls_back_principal_and_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = StudioState(root)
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
                        **self.ticket,
                        "bar_idx": len(bars) - 1,
                        "quote_price": quote,
                        "entry_price": quote,
                        "stop_price": quote - 5,
                        "target_price": quote + 10,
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
                    self.assertEqual(
                        require_present(state.copy_trader, "fixture value is required").status()[
                            "open_positions"
                        ],
                        [],
                    )
                    opened = post("/api/trade/ticket", ticket)
                    self.assertEqual(opened["copy_receipt"]["open"]["filled_count"], 2)
                    self.assertEqual(
                        len(
                            require_present(
                                state.copy_trader, "fixture value is required"
                            ).status()["open_positions"]
                        ),
                        2,
                    )
                    self.assertEqual(post("/api/trade/ticket", ticket), opened)
                finally:
                    server.shutdown()
                    thread.join(timeout=5)
            restarted = StudioState(root)
            self.assertIsNotNone(restarted.paper_session.open_position)
            self.assertEqual(
                len(
                    require_present(restarted.copy_trader, "fixture value is required").status()[
                        "open_positions"
                    ]
                ),
                2,
            )
            with (
                require_present(restarted.paper_control_store, "fixture value is required").locked(
                    restarted.control_plane
                ),
                restarted.paper_tickets._copy_transaction() as commit,
            ):
                retry = restarted.paper_tickets.execute(
                    ticket,
                    registry=restarted.account_registry,
                    symbol="US100.cash",
                    candles=bars,
                    copy=restarted.copy_trader,
                )
                commit()
            self.assertEqual(retry, opened)

    def test_flatten_without_quote_stays_pending_until_completed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = StudioState(root)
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
                        **self.ticket,
                        "bar_idx": len(bars) - 1,
                        "quote_price": quote,
                        "entry_price": quote,
                        "stop_price": quote - 5,
                        "target_price": quote + 10,
                    }
                    post("/api/trade/ticket", ticket)
                    state.active_candles = []
                    with self.assertRaises(HTTPError) as failed:
                        post("/api/control/flatten", {})
                    result = json.load(failed.exception)
                    self.assertTrue(result["paused"])
                    self.assertTrue(result["flatten_deferred"])
                    self.assertFalse(state.control_plane.flattened)
                    self.assertIsNotNone(state.paper_session.open_position)
                    self.assertEqual(
                        len(
                            require_present(
                                state.copy_trader, "fixture value is required"
                            ).status()["open_positions"]
                        ),
                        2,
                    )
                    with self.assertRaises(HTTPError):
                        post("/api/control/resume", {})
                    state.active_candles = bars
                    with (
                        patch.object(
                            copy_trader, "_write_copy_database", side_effect=RuntimeError("fixture")
                        ),
                        self.assertRaises(HTTPError) as failed_commit,
                    ):
                        post("/api/control/flatten", {})
                    self.assertTrue(json.load(failed_commit.exception)["flatten_deferred"])
                    self.assertTrue(state.control_plane.flatten_pending)
                    self.assertFalse(state.control_plane.flattened)
                    self.assertIsNotNone(state.paper_session.open_position)
                    self.assertEqual(
                        len(
                            require_present(
                                state.copy_trader, "fixture value is required"
                            ).status()["open_positions"]
                        ),
                        2,
                    )
                    with self.assertRaises(HTTPError):
                        post("/api/control/resume", {})
                    self.assertTrue(post("/api/control/flatten", {})["flattened"])
                    self.assertIsNone(state.paper_session.open_position)
                    self.assertEqual(
                        require_present(state.copy_trader, "fixture value is required").status()[
                            "open_positions"
                        ],
                        [],
                    )
                    self.assertFalse(post("/api/control/resume", {})["paused"])
                finally:
                    server.shutdown()
                    thread.join(timeout=5)
            restarted = StudioState(root)
            self.assertFalse(restarted.control_plane.flatten_pending)
            self.assertIsNone(restarted.paper_session.open_position)

    def test_http_pause_and_flatten_control_paper_entries(self):
        with TemporaryDirectory() as directory:
            state = StudioState(Path(directory))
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
                    ticket = {
                        **self.ticket,
                        "bar_idx": len(bars) - 1,
                        "quote_price": quote,
                        "entry_price": quote,
                        "stop_price": quote - 5,
                        "target_price": quote + 10,
                    }
                    post("/api/copy-trader/settings", {"auto_mirror_enabled": True})
                    opened = post("/api/trade/ticket", ticket)
                    copy_request = {"account_id": "acc_100k", "symbol": "US100.cash"}
                    copied = post("/api/copy-trader/fanout", copy_request)
                    self.assertEqual(opened["copy_receipt"]["open"], copied)
                    self.assertEqual(
                        len(
                            require_present(
                                state.copy_trader, "fixture value is required"
                            ).status()["open_positions"]
                        ),
                        2,
                    )
                    self.assertEqual(copied, post("/api/copy-trader/fanout", copy_request))
                    self.assertTrue(all(r["role"] != "leader" for r in copied["results"]))
                    with self.assertRaises(HTTPError):
                        post("/api/trade/tick", {"price": 1, "timestamp": 1})
                    post("/api/control/pause", {})
                    with self.assertRaises(InvariantViolationError):
                        require_present(
                            state.copy_trader, "fixture value is required"
                        ).fanout_order(
                            symbol="US100.cash",
                            side="long",
                            qty=1,
                            entry_price=quote,
                            stop_price=quote - 5,
                            target_price=quote + 10,
                            source_account_id="acc_100k",
                        )
                    with self.assertRaises(HTTPError):
                        post("/api/trade/ticket", {**ticket, "request_id": "paused"})
                    with self.assertRaises(HTTPError):
                        post("/api/copy-trader/fanout", copy_request)
                    self.assertIsNotNone(state.paper_session.open_position)
                    post("/api/control/flatten", {})
                    self.assertIsNone(state.paper_session.open_position)
                    self.assertEqual(len(state.paper_session.trades), 1)
                    post("/api/control/resume", {})
                    post(
                        "/api/model-trader/attach",
                        {"mode": "paper_auto", "symbol": "US100.cash", "risk_per_trade_pct": 0.001},
                    )
                    with patch(
                        "qrl.studio.model_trader._compute_causal_bar_signal",
                        return_value=("long", 0.9, "fixture"),
                    ):
                        decision = post("/api/model-trader/step", {"bar_idx": len(bars) - 1})
                    self.assertTrue(decision["decision"]["executed"])
                    self.assertEqual(state.paper_session.instrument_symbol, "US100.cash")
                finally:
                    server.shutdown()
                    thread.join(timeout=5)
