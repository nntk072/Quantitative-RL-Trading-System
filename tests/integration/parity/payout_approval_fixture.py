"""Generator of the repeated-payout risk approval fixture (D-8, the real ``approve_dynamic_risk``).

Seeded equity, risk fractions, policy fraction, daily and account capacities, and the execution reserve,
through ``trading.risk.budget.approve_dynamic_risk``. Negative capacities and reserves are included.
Regenerate with ``QRL_REGENERATE_PAYOUT_APPROVAL_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.risk.budget import approve_dynamic_risk

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "payout_approval_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_PAYOUT_APPROVAL_F64_FIXTURE"
CASES = 1500


def build_document() -> dict[str, Any]:
    rng = random.Random(20261221)
    cases: list[dict[str, Any]] = []
    for index in range(CASES):
        equity = rng.uniform(-5_000.0, 300_000.0)
        frac = rng.uniform(-0.01, 0.03)
        max_frac = rng.uniform(0.0, 0.03)
        daily = rng.uniform(-2_000.0, 20_000.0)
        account = rng.uniform(-2_000.0, 20_000.0)
        reserve = rng.uniform(-50.0, 500.0)
        d = approve_dynamic_risk(
            equity=equity,
            risk_frac=frac,
            max_agent_risk_frac=max_frac,
            daily_capacity=daily,
            account_capacity=account,
            execution_reserve_usd=reserve,
        )
        cases.append(
            {
                "name": f"approval_{index}",
                "equity": equity,
                "risk_frac": frac,
                "max_agent_risk_frac": max_frac,
                "daily_capacity": daily,
                "account_capacity": account,
                "execution_reserve_usd": reserve,
                "expected": {
                    "requested": d.requested_usd,
                    "approved": d.approved_usd,
                    "policy_cap": d.policy_cap_usd,
                    "reserve": d.execution_reserve_usd,
                },
            }
        )
    return {"version": 1, "source": "trading.risk.budget.approve_dynamic_risk", "cases": cases}


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
