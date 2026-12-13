"""Generator of the day-reset fixture (D-8, the real ``AccountState.reset_daily``).

The step calls ``reset_daily`` when the Prague day changes (FTMO basis) or the session changes, and
refuses the day change while a position is open (``FTMOMidnightSnapshotUnavailable``). This fixture
pins the reset itself on seeded accounts. Regenerate with ``QRL_REGENERATE_DAY_RESET_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.account.account_state import AccountState

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "day_reset_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_DAY_RESET_F64_FIXTURE"
CASES = 500


def build_document() -> dict[str, Any]:
    rng = random.Random(20261216)
    cases = []
    for index in range(CASES):
        initial = rng.choice([100_000.0, 10_000.0])
        account = AccountState(initial_balance=initial)
        account.balance = initial * (1.0 + rng.uniform(-0.2, 0.2))
        account.equity = account.balance + rng.uniform(-0.1, 0.1) * initial
        account.daily_loss = rng.uniform(0.0, 0.05) * initial
        before = {
            "balance": account.balance,
            "equity": account.equity,
            "daily_loss": account.daily_loss,
        }
        account.reset_daily()
        cases.append(
            {
                "name": f"day_reset_{index}",
                "before": before,
                "expected": {
                    "session_start_balance": account.session_start_balance,
                    "session_start_equity": account.session_start_equity,
                    "daily_loss": account.daily_loss,
                },
            }
        )
    return {
        "version": 1,
        "source": "trading.account.account_state.AccountState.reset_daily",
        "cases": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
