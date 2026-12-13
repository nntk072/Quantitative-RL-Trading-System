"""Generator of the breach-handling fixture (D-8, the real ``TradingEnv._check_guardrails``).

On a golden-trace episodic environment, with an open long position or none, sets the account to
seeded states (equity, peak, session anchors, balance) and runs the real guardrail step with a
seeded fill quote and tick slippage. Records whether a breach was booked, its reason, the forced
close, the balance, the episode flags and the logged breach event. Regenerate with
``QRL_REGENERATE_BREACH_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_env

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "breach_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_BREACH_F64_FIXTURE"
SCENARIOS = 300


def _scenario(rng: random.Random, index: int) -> dict[str, Any]:
    env = _make_env(seed=42)
    env.step(1)
    if rng.random() < 0.3:
        env.position = None  # a breach with nothing open books no forced close
    initial = float(env.account.initial_balance)
    equity = initial * (1.0 + rng.uniform(-0.25, 0.10))
    peak = max(initial, equity) * (1.0 + rng.uniform(0.0, 0.08))
    session_equity = initial * (1.0 + rng.uniform(-0.08, 0.08))
    session_balance = initial * (1.0 + rng.uniform(-0.08, 0.08))
    balance = equity if rng.random() < 0.5 else initial * (1.0 + rng.uniform(-0.1, 0.1))
    acc = env.account
    acc.equity = equity
    acc.peak_equity = peak
    acc.session_start_equity = session_equity
    acc.session_start_balance = session_balance
    acc.balance = balance
    env.tick_fill_slippage_points = rng.choice([0.0, 5.0, 0.5])
    bid = 20000.0 + rng.uniform(-20.0, 20.0)
    ask = bid + 0.6
    guard = env.guardrails
    config = {
        "daily_loss_limit_pct": float(guard.daily_loss_limit_pct),
        "max_loss_limit_initial_pct": float(guard.max_loss_limit_initial_pct),
        "trailing_dd_limit": float(guard.trailing_dd_limit),
        "max_drawdown_mode": str(guard.max_drawdown_mode),
    }
    pos = env.position
    before = {
        "balance": float(acc.balance),
        "equity": float(equity),
        "peak": float(peak),
        "session_equity": float(session_equity),
        "session_balance": float(session_balance),
        "open": pos is not None,
        "entry_price": None if pos is None else float(pos.entry_price),
        "size": None if pos is None else float(pos.size),
    }
    n_breach_events = len(env.breach_events)
    result = env._check_guardrails(env._bar_time(env.step_idx), 0, bid, ask, fill_time=None)
    reason, session_blocked, done, truncated = result
    expected: dict[str, Any] = {
        "reason": reason,
        "session_blocked": bool(session_blocked),
        "done": bool(done),
        "truncated": bool(truncated),
        "closed": env.position is None and pos is not None,
        "balance_after": float(acc.balance),
    }
    if reason is not None:
        event = env.breach_events[-1]
        expected["event_equity"] = float(event["equity"])
        expected["event_reason"] = event["reason"]
        expected["breach_log_last"] = env.breach_log[-1]
        expected["events_added"] = len(env.breach_events) - n_breach_events
    if expected["closed"]:
        record = env.trade_log[-1]
        expected["close_type"] = record["type"]
        expected["close_reason"] = record["reason"]
        expected["close_price"] = float(record["price"])
        expected["close_pnl"] = float(record["pnl"])
    return {
        "name": f"breach_{index}",
        "config": config,
        "episodic": bool(env.episodic),
        "bid": bid,
        "ask": ask,
        "tick_fill_slippage_points": float(env.tick_fill_slippage_points),
        "before": before,
        "expected": expected,
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261213)
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._check_guardrails (episodic, golden trace)",
        "scenarios": [_scenario(rng, index) for index in range(SCENARIOS)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
