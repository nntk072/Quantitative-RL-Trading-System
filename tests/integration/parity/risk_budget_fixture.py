"""Generator of the dynamic risk budget fixture (D-8, the real budget and per-trade guardrail functions).

The approved dollar budget of a trade in the default (dynamic, non-payout) mode is the least of the
requested equity-times-fraction budget, the configured per-trade loss, and the guardrail's per-trade
limit. Seeded settings run through ``risk_budget_from_equity`` and ``FTMOGuardrails.risk_per_trade_limit_for``
on a real ``AccountState``. Regenerate with ``QRL_REGENERATE_RISK_BUDGET_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.account.account_state import AccountState
from trading.risk.budget import risk_budget_from_equity
from trading.risk.guardrails import FTMOGuardrails

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "risk_budget_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_RISK_BUDGET_F64_FIXTURE"
CASES = 1500


def build_document() -> dict[str, Any]:
    rng = random.Random(20261219)
    cases: list[dict[str, Any]] = []
    for index in range(CASES):
        equity = rng.uniform(0.0, 500_000.0)
        frac = rng.uniform(0.0, 0.02)
        max_loss = rng.choice([0.0, 50.0, 100.0, 250.0, 1000.0])
        pct = rng.choice([0.005, 0.01, 0.02])
        mode = rng.choice(["percent_equity", "fixed_usd"])
        guard = FTMOGuardrails(risk_per_trade_limit_pct=pct, limit_value_mode=mode)
        account = AccountState(initial_balance=100_000.0)
        account.equity = equity
        requested = risk_budget_from_equity(equity, frac)
        guard_limit = guard.risk_per_trade_limit_for(account)
        approved = min(requested, max(0.0, max_loss), guard_limit)
        cases.append(
            {
                "name": f"budget_{index}",
                "equity": equity,
                "risk_frac": frac,
                "max_loss_per_trade_usd": max_loss,
                "risk_per_trade_limit_pct": pct,
                "limit_value_mode": mode,
                "expected": {
                    "requested": requested,
                    "guard_limit": guard_limit,
                    "approved": approved,
                },
            }
        )
    return {
        "version": 1,
        "source": "trading.risk.budget.risk_budget_from_equity and FTMOGuardrails.risk_per_trade_limit_for",
        "cases": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
