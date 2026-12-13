"""One long episode through the native single environment matches the Python reference (B7).

Scope: a seeded 600-bar walk episode (one entry, then holds, with the protective levels of the case), replayed
step by step. The native ``TradingEnvironment`` must reproduce the reference's per-step termination, reward, final equity
and the reference ledger. This is not the full training window and does not go through the ``TradingEnv`` facade
(the facade switch is NATIVE-ENVIRONMENT work). The test is skipped unless ``qrl_native`` is importable.
"""

from __future__ import annotations

from typing import Any

import pytest

qrl_native = pytest.importorskip("qrl_native")
if not hasattr(qrl_native, "TradingEnvironment"):
    pytest.skip("qrl_native lacks TradingEnvironment", allow_module_level=True)

from tests.unit.native_environment import env_differential_cases as cases  # noqa: E402
from tests.unit.native_environment.reference_env_oracle import run_reference  # noqa: E402

EPISODE_BARS = 600
TOLERANCE = 1e-9


def _case() -> dict[Any, Any]:
    return cases._walk_case("integration_full_episode", cases._spec(), 11, EPISODE_BARS, None, 1)


def test_native_episode_matches_the_reference_step_by_step() -> None:
    case = _case()
    want = run_reference(case)
    env = qrl_native.TradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        case["session_ids"],
        "full",
        case.get("day_ids"),
    )
    env.reset(case["seed"])
    last = None
    for record in want["records"]:
        action = case["actions"][record["action_index"]]
        if record["status"] == "refused":
            with pytest.raises((RuntimeError, ValueError)):
                env.step(action)
            continue
        last = env.step(action)
        assert last["terminated"] is record["terminated"], f"step {record['action_index']}"
        assert last["truncated"] is record["truncated"], f"step {record['action_index']}"
        assert last["reward"] == pytest.approx(record["reward"], abs=TOLERANCE), (
            f"step {record['action_index']}"
        )
    assert last is not None
    assert last["equity_cents"] == want["final_equity_cents"]
    assert env.ledger() == want["expected_ledger"]
