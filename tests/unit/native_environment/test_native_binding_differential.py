"""Live differential of the PyO3 environment binding against the Python reference (NATIVE-ENVIRONMENT).

Runs every fixed-seed case through ``qrl_native.TradingEnvironment`` in-process and compares each
observation, reward, reward component, breach, refusal and the final ledger with ``run_reference``.
Also covers snapshot and restore, repeated episodes and the diagnostics levels. Skipped unless the
extension module is importable, for example after ``maturin build`` with the wheel unpacked into a
directory on ``PYTHONPATH``. The extension is not installed into the project environment by this test.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.native_environment.env_differential_cases import build_cases
from tests.unit.native_environment.reference_env_oracle import run_reference

qrl_native = pytest.importorskip("qrl_native")

OBSERVATION_TOLERANCE = 1e-6
REWARD_TOLERANCE = 1e-12
CASES = build_cases()
REFUSED = (RuntimeError, ValueError)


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


def _assert_parts(got: dict[str, float], want: list[list[Any]]) -> None:
    assert list(got) == [name for name, _ in want]
    for name, value in want:
        assert _close(got[name], value, REWARD_TOLERANCE), name


def _make(case: dict[str, Any], diagnostics: str = "full") -> Any:
    return qrl_native.TradingEnvironment(
        case["spec"],
        case["bars"],
        case["features"],
        case["session_ids"],
        diagnostics,
        case.get("day_ids"),
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_binding_reproduces_reference_on_every_case(case: dict[str, Any]) -> None:
    want = run_reference(case)
    env = _make(case)
    _assert_observation(env.reset(case["seed"]), want["reset_observation"])
    for action, record in zip(case["actions"], want["records"], strict=True):
        if record["status"] == "refused":
            with pytest.raises(REFUSED):
                env.step(action)
            continue
        got = env.step(action)
        assert got["equity_cents"] == record["equity_cents"]
        assert got["truncated"] is record["truncated"]
        assert got["terminated"] is record["terminated"]
        assert got["breach"] == record["breach"]
        assert _close(got["reward"], record["reward"], REWARD_TOLERANCE)
        _assert_parts(got["reward_parts"], record["reward_parts"])
        _assert_observation(got["observation"], record["observation"])
    assert env.ledger() == want["expected_ledger"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_snapshot_restore_resumes_the_same_trajectory(case: dict[str, Any]) -> None:
    """Restoring a mid-episode snapshot and continuing gives the uninterrupted ledger and rewards."""
    uninterrupted = _make(case)
    uninterrupted.reset(case["seed"])
    split = len(case["actions"]) // 2
    expected_rewards: list[float] = []
    for action in case["actions"][:split]:
        try:
            expected_rewards.append(uninterrupted.step(action)["reward"])
        except REFUSED:
            continue
    snapshot = uninterrupted.snapshot()
    assert set(snapshot) >= {"semantics_version", "actions", "trajectory_digest", "seed"}
    resumed = qrl_native.TradingEnvironment.restore(
        case["spec"],
        case["bars"],
        case["features"],
        snapshot,
        case["session_ids"],
        "full",
        case.get("day_ids"),
    )
    assert resumed.position_lots == uninterrupted.position_lots
    for action in case["actions"][split:]:
        try:
            want = uninterrupted.step(action)
        except REFUSED:
            with pytest.raises(REFUSED):
                resumed.step(action)
            continue
        got = resumed.step(action)
        assert got["equity_cents"] == want["equity_cents"]
        assert got["reward"] == pytest.approx(want["reward"], abs=REWARD_TOLERANCE)
    assert resumed.ledger() == uninterrupted.ledger()


def test_restore_rejects_a_tampered_trajectory_digest() -> None:
    case = next(case for case in CASES if case["name"] == "long_round_trip_wide_target")
    env = _make(case)
    env.reset(case["seed"])
    for action in case["actions"][:3]:
        env.step(action)
    snapshot = env.snapshot()
    snapshot["trajectory_digest"] = (snapshot["trajectory_digest"] + 1) % (2**64)
    with pytest.raises(ValueError, match="trajectory differs"):
        qrl_native.TradingEnvironment.restore(
            case["spec"],
            case["bars"],
            case["features"],
            snapshot,
            case["session_ids"],
            "full",
            case.get("day_ids"),
        )


def _rewards_or_none(env: Any, actions: list[dict[str, Any]]) -> list[float | None]:
    out: list[float | None] = []
    for action in actions:
        try:
            out.append(env.step(action)["reward"])
        except REFUSED:
            out.append(None)
    return out


def test_repeated_episodes_are_independent_and_deterministic() -> None:
    case = next(case for case in CASES if case["name"] == "alternating_round_trips")
    env = _make(case)
    first = env.reset(case["seed"])
    rewards_a = _rewards_or_none(env, case["actions"])
    ledger_a = env.ledger()
    second = env.reset(case["seed"])
    rewards_b = _rewards_or_none(env, case["actions"])
    assert None not in rewards_a, "an entry decided while a position is open is held, not refused"
    assert first == second
    assert rewards_a == rewards_b
    assert env.ledger() == ledger_a, "a reset starts a new ledger for the new episode"


def test_diagnostics_levels_control_only_the_reported_components() -> None:
    case = next(case for case in CASES if case["name"] == "long_round_trip_wide_target")
    rewards: dict[str, list[float]] = {}
    for level in ("full", "standard", "benchmark"):
        env = _make(case, level)
        assert env.diagnostics == level
        env.reset(case["seed"])
        steps = [
            env.step(action) for action in case["actions"][:4]
        ]  # no refusals in the first four
        rewards[level] = [step["reward"] for step in steps]
        if level == "full":
            assert any(step["ledger_delta"] for step in steps)
            assert steps[0]["reward_parts"] == {"equity_growth": steps[0]["reward"]}
        if level == "standard":
            assert all(step["ledger_delta"] == [] for step in steps)
            assert steps[0]["reward_parts"]
        if level == "benchmark":
            assert all(step["ledger_delta"] == [] for step in steps)
            assert all(step["reward_parts"] == {} for step in steps)
        # The ledger is always retained, whatever the level.
        assert env.ledger()
    assert rewards["full"] == rewards["standard"] == rewards["benchmark"]


def test_unknown_diagnostics_level_is_refused() -> None:
    case = CASES[0]
    with pytest.raises(ValueError, match="diagnostics"):
        _make(case, "verbose")


# repeated_payout and survival are ported (D-75, D-79); eod_lock is the one feature the binding still refuses.
@pytest.mark.parametrize("feature", ["eod_lock"])
def test_a_spec_enabling_an_unported_feature_is_refused(feature: str) -> None:
    case = CASES[0]
    spec = dict(case["spec"]) | {feature: True}
    with pytest.raises(ValueError, match="not ported to the native environment"):
        qrl_native.TradingEnvironment(
            spec,
            case["bars"],
            case["features"],
            case["session_ids"],
            "full",
            case.get("day_ids"),
        )


def test_a_spec_with_the_unported_feature_disabled_is_accepted() -> None:
    case = CASES[0]
    spec = dict(case["spec"]) | {"eod_lock": False}
    qrl_native.TradingEnvironment(
        spec, case["bars"], case["features"], case["session_ids"], "full", case.get("day_ids")
    )
