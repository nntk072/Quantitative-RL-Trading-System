"""Generator of the risk budget modes fixture (D-8, the real ``TradingEnv._risk_budget_usd``).

The three sizing modes of the environment: fixed (the fixed dollar risk), dollar-band (the normalised
action in the configured range times the band ceiling), and dynamic (equity times the fraction). Each
case sets the environment's mode and parameters and calls the real method. Regenerate with
``QRL_REGENERATE_RISK_MODES_F64_FIXTURE=1``.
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
    / "risk_modes_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_RISK_MODES_F64_FIXTURE"
CASES = 900


def build_document() -> dict[str, Any]:
    rng = random.Random(20261220)
    env = _make_env(seed=42)
    cases: list[dict[str, Any]] = []
    for index in range(CASES):
        mode = rng.choice(["fixed", "dollar_band", "dynamic"])
        equity = rng.uniform(1_000.0, 300_000.0)
        frac = rng.uniform(-0.5, 1.5)
        fixed_risk = rng.choice([50.0, 100.0, 250.0])
        band_max = rng.choice([100.0, 500.0, 1000.0])
        low = rng.choice([0.0, -0.2, 0.1])
        high = low + rng.choice([0.5, 1.0, 2.0])
        env.risk_mode = mode
        env.fixed_risk_usd = fixed_risk
        env.risk_band_max_usd = band_max
        env.risk_frac_range = (low, high)
        env.account.equity = equity
        value = float(env._risk_budget_usd(frac))
        cases.append(
            {
                "name": f"mode_{index}",
                "mode": mode,
                "equity": equity,
                "risk_frac": frac,
                "fixed_risk_usd": fixed_risk,
                "risk_band_max_usd": band_max,
                "risk_frac_range": [low, high],
                "expected": value,
            }
        )
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._risk_budget_usd (fixed, dollar_band, dynamic)",
        "cases": cases,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
