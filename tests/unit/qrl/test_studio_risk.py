"""Check Studio risk inspection against the effective simulation policy."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import patch

import yaml
from omegaconf import OmegaConf
from qrl.studio.governance import inspect_risk_parity
from qrl.studio.replay import StudioAccountRegistry, StudioPaperSession
from qrl.studio.risk import StudioRiskLedger
from qrl.studio.server import _account_supports_paper_symbol

from artifacts.invariants import InvariantViolationError, require_present

ROOT = Path(__file__).resolve().parents[3]


class StudioRiskTests(TestCase):
    def test_market_support_respects_the_active_account_cost_policy(self):
        state: Any = SimpleNamespace(
            copy_recovery_required=False,
            paper_session=StudioPaperSession(risk_config=self.policy_config()),
        )
        self.assertFalse(_account_supports_paper_symbol(state, "yfinance", "^NDX"))
        self.assertTrue(_account_supports_paper_symbol(state, "demo", "US100.cash"))
        state.paper_session = StudioPaperSession()
        self.assertTrue(_account_supports_paper_symbol(state, "binance", "BTCUSDT"))
        state.copy_recovery_required = True
        self.assertFalse(_account_supports_paper_symbol(state, "binance", "BTCUSDT"))

    def policy_config(self, *, repeated: Any = False, mode: Any = "static") -> Any:
        cfg = OmegaConf.load(ROOT / "config/base/default.yaml")
        cfg.account.initial_balance = 200000
        cfg.ftmo.daily_loss_limit_pct = 0.03
        cfg.ftmo.max_loss_limit_initial_pct = 0.08
        cfg.ftmo.max_drawdown_mode = mode
        cfg.trading_policy.mode = "repeated_payout" if repeated else "legacy"
        cfg.trading_policy.repeated_payout.operating_balance = 200000
        cfg.trading_policy.repeated_payout.payout_target_balance = 220000
        return cfg

    def test_configured_ledger_matches_strict_engine_floors_and_session_reset(self):
        ledger = StudioRiskLedger(self.policy_config(mode="intraday_trailing"))
        ledger.advance(1, "day1", open_position=False)
        self.assertEqual(ledger.floors(), (194000, 184000))
        self.assertEqual(ledger.mark(-6000, 1), "")
        self.assertEqual(ledger.mark(-6001, 2), "daily")
        ledger.advance(3, "day2", open_position=False)
        self.assertEqual(ledger.mark(0, 3), "daily")
        self.assertEqual(len(ledger.events), 1)
        fresh = StudioRiskLedger(self.policy_config(mode="intraday_trailing"))
        fresh.advance(1, "day1", open_position=False)
        fresh.mark(10000, 1)
        self.assertEqual(fresh.floors()[1], 194000)
        self.assertEqual(fresh.mark(-6000, 2), "")
        self.assertEqual(fresh.mark(-6001, 3), "daily")
        self.assertTrue(fresh.breaches["maximum"])

    def test_configured_session_records_repeated_payouts_and_protects_limits(self):
        cfg = self.policy_config(repeated=True)
        cfg.costs.spread_us100 = 0
        cfg.costs.spread_us500 = 0
        cfg.costs.slippage_points = 0
        cfg.costs.commission_per_lot = 0
        registry = StudioAccountRegistry()
        registry.add_configured_policy(cfg)
        session = registry.active_session()
        self.assertIsNotNone(session.risk_ledger)
        for i in range(2):
            session.place_manual_order(
                side="long",
                bar_idx=i,
                entry_time=i + 1,
                entry_price=100,
                stop_price=99,
                target_price=220,
                qty=200,
            )
            snap = session.close_open_position(bar_idx=i, exit_time=i + 1, exit_price=200)
            self.assertEqual(snap["balance"], 200000)
        self.assertEqual(snap["account"]["payout_total_usd"], 40000)
        self.assertEqual(len(snap["account"]["risk_events"]), 2)
        with self.assertRaises(InvariantViolationError):
            session.configure_account(daily_loss_limit_usd=1)
        with self.assertRaises(InvariantViolationError):
            session.reset()
        with self.assertRaises(InvariantViolationError):
            session.configure_account(reset_session=True)
        cfg = self.policy_config()
        del cfg.ftmo.daily_loss_limit_pct
        with self.assertRaises(ValueError):
            StudioPaperSession(risk_config=cfg)

    def test_instrument_costs_and_point_value_cannot_be_weakened(self):
        cfg = self.policy_config()
        cfg.costs.spread_us100 = 2
        cfg.costs.slippage_points = 3
        cfg.costs.commission_per_lot = 4
        cfg.costs.point_value = 2
        cfg.account.contract_size = 3
        session = StudioPaperSession(risk_config=cfg)
        session.bind_instrument("US100.cash")
        with self.assertRaises(InvariantViolationError):
            session.set_cost_model()
        order: dict[str, Any] = dict(
            side="long",
            bar_idx=0,
            entry_time=1,
            entry_price=100,
            stop_price=95,
            target_price=110,
            qty=2,
        )
        with self.assertRaises(InvariantViolationError):
            session.place_manual_order(**order, point_value=1)
        session.place_manual_order(**order)
        snap = session.close_open_position(bar_idx=0, exit_time=2, exit_price=105)
        self.assertEqual(snap["account"]["realized_pnl_usd"], 60 - (8 + 8 * 6) * 2)

    def test_configured_breach_cannot_rewind_and_gap_entry_is_revalidated(self):
        cfg = self.policy_config()
        session = StudioPaperSession(risk_config=cfg)
        session.place_manual_order(
            side="long",
            bar_idx=0,
            entry_time=1,
            entry_price=10000,
            stop_price=9900,
            target_price=20000,
            qty=1,
        )
        bars = [
            {"time": 1, "open": 10000, "high": 10001, "low": 9999, "close": 10000},
            {"time": 2, "open": 1, "high": 2, "low": 1, "close": 1},
        ]
        self.assertTrue(session.step_to(bars, 1)["account"]["lockout_active"])
        with self.assertRaises(InvariantViolationError):
            session.step_to(bars, 0)
        self.assertTrue(session.snapshot()["account"]["lockout_active"])
        pending = StudioPaperSession(risk_config=cfg)
        pending.place_pending_order(
            side="long",
            order_type="stop",
            trigger_price=10000,
            stop_price=9900,
            target_price=20000,
            qty=1,
        )
        snap = pending.step_to(
            [{"time": 1, "open": 15000, "high": 15001, "low": 14999, "close": 15000}], 0
        )
        self.assertIsNone(snap["open_position"])
        self.assertEqual(snap["pending_orders"], [])
        self.assertEqual(snap["order_rejections"], [])
        self.assertEqual(snap["trades"][0]["entry_price"], 15000)
        self.assertEqual(snap["trades"][0]["exit_price"], 15000)
        self.assertEqual(snap["trades"][0]["exit_reason"], "risk_at_fill")

    def test_feed_update_requires_same_source_and_processes_every_bar(self):
        session = StudioPaperSession(risk_config=self.policy_config())
        bars = [
            {"time": 1, "open": 10000, "high": 10001, "low": 9999, "close": 10000},
            {"time": 2, "open": 1, "high": 2, "low": 1, "close": 1},
        ]
        identity = {
            "actual_source": "local_csv",
            "symbol": "US100.cash",
            "timeframe": "M1",
            "location": "data/bars.csv",
            "sha256": "first",
        }
        session.anchor_replay(bars, 0)
        session.bind_feed(identity)
        session.place_manual_order(
            side="long",
            bar_idx=0,
            entry_time=1,
            entry_price=10000,
            stop_price=9900,
            target_price=11000,
            qty=1,
        )
        with self.assertRaises(InvariantViolationError):
            session.advance_verified_feed(bars, {**identity, "location": "data/other.csv"})
        with self.assertRaises(InvariantViolationError):
            session.advance_verified_feed(bars[1:], {**identity, "sha256": "next"})
        session.advance_verified_feed(bars, {**identity, "sha256": "next"})
        self.assertTrue(session.lockout_active)
        self.assertEqual(
            require_present(session.feed_identity, "fixture value is required")["sha256"], "next"
        )

    def test_batched_feed_preserves_each_accounting_step(self):
        cfg = self.policy_config()
        identity = {
            "actual_source": "local_csv",
            "symbol": "US100.cash",
            "timeframe": "M1",
            "location": "fixture.csv",
            "sha256": "fixture",
        }
        bars = [
            {"time": i + 1, "open": 10000, "high": 10001, "low": 9999, "close": 10000}
            for i in range(40)
        ]
        bars.append({"time": 41, "open": 1, "high": 2, "low": 1, "close": 1})

        def replay(batch: Any) -> Any:
            session = StudioPaperSession(risk_config=cfg)
            session.anchor_replay(bars, 0)
            session.bind_feed(identity)
            session.place_manual_order(
                side="long",
                bar_idx=0,
                entry_time=1,
                entry_price=10000,
                stop_price=9900,
                target_price=11000,
                qty=1,
            )
            steps = []

            def record(previous, index):
                steps.append((previous, index))

            if batch:
                session.advance_verified_feed(bars, identity, record)
            else:
                for end in range(2, len(bars) + 1):
                    session.advance_verified_feed(bars[:end], identity, record)
            session.advance_verified_feed(bars, identity, record)
            return steps, session.snapshot()

        batched_steps, batched = replay(True)
        serial_steps, serial = replay(False)
        self.assertEqual(batched_steps, serial_steps)
        self.assertEqual([index for _, index in batched_steps], list(range(1, len(bars))))
        for key in ("balance", "open_position", "account"):
            self.assertEqual(batched[key], serial[key])
        self.assertTrue(batched["account"]["lockout_active"])
        self.assertTrue(batched["account"]["risk_events"])

    def test_legacy_and_repeated_policy(self) -> None:
        raw = yaml.safe_load((ROOT / "config/base/default.yaml").read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config/base/default.yaml"
            config.parent.mkdir(parents=True)
            raw["account"]["initial_balance"] = 200000
            raw["ftmo"]["daily_loss_limit_pct"] = 0.03
            raw["ftmo"]["max_loss_limit_initial_pct"] = 0.08
            raw["trading_policy"]["mode"] = "legacy"
            config.write_text(yaml.safe_dump(raw))
            result = inspect_risk_parity(root)
            limits = {item["name"]: item for item in result["limits"]}
            self.assertEqual(limits["Daily loss"]["usd"], 6000)
            self.assertEqual(limits["Maximum loss"]["usd"], 16000)
            self.assertIsNone(result["runtime"]["daily_breach_latched"])
            self.assertIsNone(result["runtime"]["maximum_breach_latched"])
            raw["trading_policy"]["mode"] = "repeated_payout"
            raw["trading_policy"]["repeated_payout"]["operating_balance"] = 200000
            raw["trading_policy"]["repeated_payout"]["payout_target_balance"] = 220000
            raw["trading_policy"]["repeated_payout"]["daily_loss_limit_pct"] = 0.04
            raw["trading_policy"]["repeated_payout"]["max_loss_limit_initial_pct"] = 0.09
            raw["trading_policy"]["repeated_payout"]["agent_risk_max_frac"] = 0.007
            config.write_text(yaml.safe_dump(raw))
            result = inspect_risk_parity(root)
            limits = {item["name"]: item for item in result["limits"]}
            self.assertEqual(limits["Daily loss"]["usd"], 8000)
            self.assertEqual(limits["Maximum loss"]["usd"], 18000)
            self.assertEqual(result["risk_per_trade_ceiling_usd"], 1400)
            self.assertEqual(result["policy_mode"], "repeated_payout")

    def test_bracket_risk_includes_execution_costs(self):
        cfg = self.policy_config()
        cfg.costs.spread_us100 = 2
        cfg.costs.slippage_points = 3
        cfg.costs.commission_per_lot = 4
        cfg.costs.point_value = 2
        cfg.account.contract_size = 3
        session = StudioPaperSession(risk_config=cfg)
        session.bind_instrument("US100.cash")
        session.place_manual_order(
            side="long",
            bar_idx=0,
            entry_time=1,
            entry_price=100,
            stop_price=95,
            target_price=110,
            qty=2,
        )
        ledger = require_present(session.risk_ledger, "configured ledger required")
        with patch.object(ledger, "permits_stop_risk", return_value=True) as permits:
            session.update_open_brackets(stop_price=94)
        permits.assert_called_once_with(6 * 2 * 6 + (8 + 8 * 6) * 2)

    def test_pending_gap_rechecks_risk_after_recording_the_fill(self):
        session = StudioPaperSession(risk_config=self.policy_config())
        session.bind_instrument("US100.cash")
        session.place_pending_order(
            side="long",
            order_type="stop",
            trigger_price=100,
            stop_price=95,
            target_price=110,
            qty=1,
        )
        ledger = require_present(session.risk_ledger, "configured ledger required")
        with patch.object(ledger, "permits_stop_risk", return_value=False):
            snap = session.step_to(
                [{"time": 1, "open": 102, "high": 103, "low": 101, "close": 102}], 0
            )
        self.assertIsNone(snap["open_position"])
        self.assertEqual(snap["trades"][0]["entry_price"], 102)
        self.assertEqual(snap["trades"][0]["exit_price"], 102)
        self.assertEqual(snap["trades"][0]["exit_reason"], "risk_at_fill")
        self.assertLess(snap["trades"][0]["pnl_usd"], 0)

    def test_bracket_cannot_cross_loss_floor_with_unrealized_profit(self):
        cfg = self.policy_config()
        cfg.costs.spread_us100 = 0
        cfg.costs.slippage_points = 0
        cfg.costs.commission_per_lot = 0
        session = StudioPaperSession(risk_config=cfg)
        session.bind_instrument("US100.cash")
        session.place_manual_order(
            side="long",
            bar_idx=0,
            entry_time=1,
            entry_price=100,
            stop_price=95,
            target_price=110,
            qty=2,
        )
        ledger = require_present(session.risk_ledger, "configured ledger required")
        with (
            patch.object(ledger, "permits_stop_risk", return_value=True),
            patch.object(ledger, "floors", return_value=(ledger.account.balance - 5, 0)),
            self.assertRaises(InvariantViolationError),
        ):
            session.update_open_brackets(stop_price=94)
