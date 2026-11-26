"""Live differential of the PyO3 environment binding against the Python reference (NATIVE-ENVIRONMENT).

Runs every fixed-seed case through ``qrl_native.TradingEnvironment`` in-process and compares each
observation, reward, equity, refusal and the final ledger with ``run_reference``. Skipped unless the
extension module is importable, for example after ``cargo build -p qrl-native`` with the built
library copied to a directory on ``PYTHONPATH``. The extension is not installed into the project
environment by this test.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.native_environment.env_differential_cases import build_cases
from tests.unit.native_environment.reference_env_oracle import run_reference

qrl_native = pytest.importorskip("qrl_native")

OBSERVATION_TOLERANCE = 1e-6
REWARD_TOLERANCE = 1e-12


def _close(got: float, want: float, tolerance: float) -> bool:
    return abs(got - want) <= tolerance * abs(want) + 1e-15


def _assert_observation(got: dict[str, Any], want: dict[str, Any]) -> None:
    assert got["decision_index"] == want["decision_index"]
    assert len(got["seq"]) == len(want["seq"])
    for a, b in zip(got["seq"], want["seq"], strict=True):
        assert _close(a, b, OBSERVATION_TOLERANCE)
    assert got["seq_mask"] == want["seq_mask"]
    for a, b in zip(got["account"], want["account"], strict=True):
        assert _close(a, b, OBSERVATION_TOLERANCE)


@pytest.mark.parametrize("case", build_cases(), ids=lambda case: case["name"])
def test_binding_reproduces_reference_on_every_case(case: dict[str, Any]) -> None:
    want = run_reference(case)
    env = qrl_native.TradingEnvironment(
        case["spec"], case["bars"], case["features"], case["session_ids"]
    )
    _assert_observation(env.reset(case["seed"]), want["reset_observation"])
    for action, record in zip(case["actions"], want["records"], strict=True):
        if record["status"] == "refused":
            with pytest.raises((RuntimeError, ValueError)):
                env.step(action)
            continue
        got = env.step(action)
        assert got["equity_cents"] == record["equity_cents"]
        assert got["truncated"] is record["truncated"]
        assert got["terminated"] is False
        assert _close(got["reward"], record["reward"], REWARD_TOLERANCE)
        _assert_observation(got["observation"], record["observation"])
    assert env.ledger() == want["expected_ledger"]
