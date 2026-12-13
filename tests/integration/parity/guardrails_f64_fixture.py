"""Generator of the guardrail breach fixture (D-8, the real ``FTMOGuardrails.breach_reason``).

Seeded account states and guardrail configurations through the real ``AccountState`` and
``FTMOGuardrails``. The Rust port must return the same breach reason (or none) for each state.
Regenerate with ``QRL_REGENERATE_GUARDRAILS_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.account.account_state import AccountState
from trading.risk.contracts import RISK_DAILY_PNL_BASIS_SESSION_EQUITY
from trading.risk.guardrails import FTMOGuardrails

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "guardrails_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_GUARDRAILS_F64_FIXTURE"
CASES = 1500
MIDNIGHT = "ftmo_midnight_balance"


def _case(rng: random.Random, index: int) -> dict[str, Any]:
    initial = rng.choice([100_000.0, 10_000.0, 250.0])
    mode = rng.choice(["static", "eod", "intraday_trailing"])
    config: dict[str, Any] = {
        "daily_loss_limit_pct": rng.choice([0.05, 0.03, 0.0]),
        "max_loss_limit_initial_pct": rng.choice([0.10, 0.06, 0.0]),
        "trailing_dd_limit": rng.choice([0.0, 0.04, 0.08]),
        "max_drawdown_mode": mode,
    }
    peak = initial * (1.0 + rng.uniform(-0.02, 0.15))
    peak_eod = min(peak, initial * (1.0 + rng.uniform(-0.02, 0.15)))
    equity = initial * (1.0 + rng.uniform(-0.25, 0.12))
    session_equity = initial * (1.0 + rng.uniform(-0.08, 0.08))
    session_balance = initial * (1.0 + rng.uniform(-0.08, 0.08))
    basis = rng.choice([None, MIDNIGHT])
    payout = None if rng.random() < 0.6 else initial * rng.uniform(0.85, 1.05)
    account: dict[str, Any] = {
        "initial_balance": initial,
        "equity": equity,
        "peak_equity": max(peak, equity),
        "peak_eod_equity": max(peak_eod, initial * 0.0 + min(equity, peak_eod)),
        "session_start_equity": session_equity,
        "session_start_balance": session_balance,
        "payout_drawdown_floor": payout,
        "daily_loss": max(0.0, session_equity - equity),
        "daily_pnl_basis_override": basis,
    }
    guard = FTMOGuardrails(**config)
    acc = AccountState(initial_balance=initial)
    for name, value in account.items():
        if name == "daily_pnl_basis_override":
            acc.daily_pnl_basis_override = value
        else:
            setattr(acc, name, value)
    reason = guard.breach_reason(acc)
    return {
        "name": f"guardrail_{index}",
        "config": config,
        "account": account,
        "expected": {"reason": reason},
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261211)
    return {
        "version": 1,
        "source": "trading.risk.guardrails.FTMOGuardrails.breach_reason on trading.account.account_state.AccountState",
        "session_equity_basis": RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
        "midnight_basis": MIDNIGHT,
        "cases": [_case(rng, index) for index in range(CASES)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
