"""Deterministic paper replay event contracts."""

import unittest
from typing import Any, Literal

from qrl.studio.replay import StudioPaperSession

from artifacts.invariants import InvariantViolationError


def bar(time: Any, open_: Any, high: Any, low: Any, close: Any) -> Any:
    return {"time": time, "open": open_, "high": high, "low": low, "close": close}


def long_position(session: Any) -> Any:
    session.place_manual_order(
        side="long",
        bar_idx=0,
        entry_time=1,
        entry_price=100,
        stop_price=95,
        target_price=110,
        qty=4,
    )


class ReplayEventTests(unittest.TestCase):
    def test_repeat_is_noop_and_backward_seek_forks_then_replays(self):
        session = StudioPaperSession()
        long_position(session)
        bars = [bar(1, 100, 101, 99, 100), bar(2, 100, 112, 99, 110)]
        snapshot = session.step_to(bars, 1)
        self.assertEqual(len(snapshot["trades"]), 1)
        self.assertEqual(session.step_to(bars, 1), snapshot)
        rewound = session.step_to(bars, 0)
        self.assertEqual(rewound["trades"], [])
        replayed = session.step_to(bars, 1)
        self.assertEqual(replayed["replay_fork_count"], 1)
        self.assertEqual(
            {k: v for k, v in replayed.items() if k != "replay_fork_count"},
            {k: v for k, v in snapshot.items() if k != "replay_fork_count"},
        )
        self.assertEqual(len(session._replay_branches[0]["trades"]), 1)

    def test_gap_stop_fills_at_open_and_costs_are_charged_once(self):
        session = StudioPaperSession()
        session.set_cost_model(commission_per_unit=1, spread_points=0.5, slippage_points=0.5)
        long_position(session)
        snap = session.step_to([bar(1, 100, 101, 99, 100), bar(2, 90, 92, 88, 91)], 1)
        self.assertEqual(snap["trades"][0]["exit_price"], 90)
        self.assertEqual(snap["trades"][0]["pnl_usd"], -48)
        self.assertEqual(snap["balance"], 99952)

    def test_stop_precedes_target_and_trailing_uses_next_bar(self):
        session = StudioPaperSession()
        session.place_pending_order(
            side="long",
            order_type="limit",
            trigger_price=100,
            stop_price=95,
            target_price=110,
            qty=1,
            trailing_distance=3,
        )
        bars = [bar(1, 102, 103, 99, 101), bar(2, 101, 112, 96, 109)]
        snap = session.step_to(bars, 1)
        self.assertEqual(snap["trades"][0]["exit_reason"], "target")
        self.assertEqual(snap["trades"][0]["exit_price"], 110)
        other = StudioPaperSession()
        long_position(other)
        snap = other.step_to([bar(1, 100, 101, 99, 100), bar(2, 100, 112, 94, 105)], 1)
        self.assertEqual(snap["trades"][0]["exit_reason"], "stop")

    def test_pending_stop_gap_and_partial_cost_allocation(self):
        session = StudioPaperSession()
        session.set_cost_model(commission_per_unit=2)
        session.place_pending_order(
            side="long",
            order_type="stop",
            trigger_price=100,
            stop_price=90,
            target_price=120,
            qty=4,
        )
        snap = session.step_to([bar(1, 105, 108, 104, 106)], 0)
        self.assertEqual(snap["open_position"]["entry_price"], 105)
        snap = session.partial_close_open_position(
            fraction=0.5, bar_idx=0, exit_time=1, exit_price=110
        )
        self.assertEqual(snap["trades"][0]["pnl_usd"], 6)
        snap = session.close_open_position(bar_idx=0, exit_time=1, exit_price=110)
        self.assertEqual(snap["balance"], 100012)
        self.assertNotEqual(snap["trades"][0]["trade_id"], snap["trades"][1]["trade_id"])

    def test_gap_breach_latches_and_blocks_pending_entries(self):
        session = StudioPaperSession()
        session.configure_risk_rules(daily_loss_limit_usd=20)
        long_position(session)
        snap = session.step_to([bar(1, 100, 101, 99, 100), bar(2, 90, 92, 88, 91)], 1)
        self.assertEqual(snap["account"]["breach_type"], "daily_loss_limit")
        self.assertTrue(snap["account"]["lockout_active"])
        with self.assertRaises(InvariantViolationError):
            session.set_lockout(False)

    def test_intrabar_breach_precedes_distant_stop_even_if_close_recovers(self):
        session = StudioPaperSession()
        session.configure_risk_rules(daily_loss_limit_usd=12)
        long_position(session)
        snap = session.step_to([bar(1, 100, 101, 99, 100), bar(2, 100, 101, 94, 100)], 1)
        self.assertEqual(snap["account"]["breach_type"], "daily_loss_limit")
        self.assertEqual(snap["trades"][0]["exit_price"], 97)
        self.assertEqual(snap["trades"][0]["exit_reason"], "breach_daily_loss_limit")

    def test_stop_before_risk_floor_and_short_gap(self):
        session = StudioPaperSession()
        session.configure_risk_rules(daily_loss_limit_usd=30)
        long_position(session)
        snap = session.step_to([bar(1, 100, 101, 99, 100), bar(2, 100, 101, 90, 100)], 1)
        self.assertEqual(snap["trades"][0]["exit_price"], 95)
        self.assertEqual(snap["account"]["breach_type"], "")
        short = StudioPaperSession()
        short.place_manual_order(
            side="short",
            bar_idx=0,
            entry_time=1,
            entry_price=100,
            stop_price=105,
            target_price=90,
            qty=1,
        )
        snap = short.step_to([bar(1, 100, 101, 99, 100), bar(2, 110, 112, 108, 109)], 1)
        self.assertEqual(snap["trades"][0]["exit_price"], 110)

    def test_trailing_update_applies_after_close_and_changed_source_is_rejected(self):
        session = StudioPaperSession()
        session.place_pending_order(
            side="long",
            order_type="limit",
            trigger_price=100,
            stop_price=95,
            target_price=120,
            qty=1,
            trailing_distance=3,
        )
        bars = [bar(1, 102, 103, 99, 101), bar(2, 101, 109, 99, 108), bar(3, 108, 109, 104, 105)]
        snap = session.step_to(bars, 1)
        self.assertEqual(snap["open_position"]["stop_price"], 105)
        altered = [*bars]
        altered[1] = bar(2, 101, 109, 99, 107)
        with self.assertRaises(InvariantViolationError):
            session.step_to(altered, 2)
        snap = session.step_to(bars, 2)
        self.assertEqual(snap["trades"][0]["exit_price"], 105)

    def test_intrabar_entry_does_not_infer_target_before_entry(self):
        session = StudioPaperSession()
        session.place_pending_order(
            side="long",
            order_type="limit",
            trigger_price=100,
            stop_price=95,
            target_price=110,
            qty=1,
        )
        snap = session.step_to([bar(1, 105, 112, 99, 102)], 0)
        self.assertIsNotNone(snap["open_position"])
        self.assertEqual(snap["trades"], [])
        snap = session.step_to([bar(1, 105, 112, 99, 102), bar(2, 102, 111, 101, 110)], 1)
        self.assertEqual(snap["trades"][0]["exit_reason"], "target")

    def test_pending_gap_beyond_stop_closes_at_open_and_charges_costs(self):
        cases: tuple[tuple[Literal["long", "short"], int, int, int], ...] = (
            ("long", 95, 110, 90),
            ("short", 105, 90, 110),
        )
        for side, stop, target, opening in cases:
            with self.subTest(side=side):
                session = StudioPaperSession()
                session.set_cost_model(commission_per_unit=2)
                session.place_pending_order(
                    side=side,
                    order_type="limit",
                    trigger_price=100,
                    stop_price=stop,
                    target_price=target,
                    qty=1,
                )
                snap = session.step_to([bar(1, opening, opening + 1, opening - 1, opening)], 0)
                self.assertEqual(snap["pending_orders"], [])
                self.assertIsNone(snap["open_position"])
                self.assertEqual(snap["trades"][0]["exit_reason"], "stop")
                self.assertEqual(snap["trades"][0]["entry_price"], opening)
                self.assertEqual(snap["trades"][0]["exit_price"], opening)
                self.assertEqual(snap["trades"][0]["pnl_usd"], -2)
                self.assertEqual(session.order_rejections, [])
