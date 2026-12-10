"""Gymnasium and SB3 adapters over the native environment (NATIVE-ENVIRONMENT item 10, BATCHED-ENVIRONMENT
item 5). Skipped unless the extension module with the batch class is importable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gymnasium.vector import AutoresetMode
from numpy.typing import NDArray

from tests.unit.native_environment.env_differential_cases import build_cases
from tests.unit.native_environment.reference_env_oracle import run_reference

qrl_native = pytest.importorskip("qrl_native")
if not hasattr(qrl_native, "BatchTradingEnvironment"):
    pytest.skip("qrl_native lacks BatchTradingEnvironment", allow_module_level=True)

from simulation.environment.native_env_adapters import (  # noqa: E402
    NativeGymVectorEnv,
    NativeTradingEnv,
    NativeVecEnv,
    encode_intent,
    observation_dimension,
)

CASES = {case["name"]: case for case in build_cases()}
HOLD = {"kind": "hold"}


def _table(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Action table whose index ``i`` is the case's ``i``-th intent."""
    return [dict(action) for action in case["actions"]]


def _vec_table() -> list[dict[str, Any]]:
    return [
        HOLD,
        {"kind": "enter", "side": "buy", "lots": 1, "stop_ticks": 79_000, "target_ticks": 81_000},
        {"kind": "enter", "side": "sell", "lots": 2, "stop_ticks": 81_000, "target_ticks": 79_000},
    ]


def test_intents_encode_to_batch_rows() -> None:
    assert encode_intent(HOLD) == (0.0, 0.0, 0.0, 0.0)
    assert encode_intent(
        {"kind": "enter", "side": "sell", "lots": 2, "stop_ticks": 5, "target_ticks": 7}
    ) == (2.0, 2.0, 5.0, 7.0)
    with pytest.raises(ValueError, match="side"):
        encode_intent(
            {"kind": "enter", "side": "long", "lots": 1, "stop_ticks": 1, "target_ticks": 1}
        )
    with pytest.raises(ValueError, match="kind"):
        encode_intent({"kind": "close"})


def test_observation_dimension_counts_validity_channels() -> None:
    spec = CASES["hold_only"]["spec"]
    assert observation_dimension(spec) == 4 * 2 + 4 + 6
    validity = dict(spec, feature_validity_channels=True)
    assert observation_dimension(validity) == 4 * 4 + 4 + 6


@pytest.mark.parametrize(
    "name", ["long_round_trip_wide_target", "validity_channels_missing_values"]
)
def test_gymnasium_env_reproduces_the_reference_rewards_and_observations(name: str) -> None:
    case = CASES[name]
    want = run_reference(case)
    env = NativeTradingEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_table(case),
        session_ids=case["session_ids"],
    )
    observation, info = env.reset(seed=case["seed"])
    assert info["episode_seed"] == case["seed"]
    expected_reset = np.concatenate(
        [
            want["reset_observation"]["seq"],
            want["reset_observation"]["seq_mask"],
            want["reset_observation"]["account"],
        ]
    )
    np.testing.assert_allclose(observation, expected_reset, rtol=1e-6, atol=1e-7)
    for index, record in enumerate(want["records"]):
        if record["status"] == "refused":
            continue
        observation, reward, terminated, truncated, info = env.step(index)
        assert reward == pytest.approx(record["reward"], abs=1e-12)
        assert terminated is record["terminated"]
        assert truncated is record["truncated"]
        # The adapter reports cents; the oracle record is in money units (1/100 cent).
        assert round(info["equity_cents"] * 100) == record["equity_cents"]
        assert observation.shape == (observation_dimension(case["spec"]),)
    env.close()


def test_gymnasium_env_passes_the_gymnasium_env_checker() -> None:
    from gymnasium.utils.env_checker import check_env

    case = CASES["long_round_trip_wide_target"]
    env = NativeTradingEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_vec_table(),
    )
    check_env(env, skip_render_check=True)
    env.close()


def test_breach_reaches_the_gymnasium_info_and_refuses_later_steps() -> None:
    case = CASES["breach_trailing_dd_terminates"]
    env = NativeTradingEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_table(case),
    )
    env.reset(seed=case["seed"])
    env.step(0)
    # The breach is judged on the decision bar's close, one step after the bar-2 transition: one hold first.
    env.step(1)
    _, reward, terminated, truncated, info = env.step(1)
    assert terminated is True
    assert truncated is False
    assert info["breach"] == "trailing_dd"
    assert reward == pytest.approx(-10.0)
    with pytest.raises(RuntimeError, match="terminated"):
        env.step(2)


def _single_reference(
    case: dict[str, Any], seed: int, actions: list[int]
) -> list[tuple[float, bool, bool, NDArray[np.float32]]]:
    env = NativeTradingEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_vec_table(),
    )
    env.reset(seed=seed)
    rows = []
    for action in actions:
        observation, reward, terminated, truncated, _ = env.step(action)
        rows.append((reward, terminated, truncated, observation))
    env.close()
    return rows


def test_vec_env_rows_equal_single_environments_with_auto_reset() -> None:
    case = CASES["long_round_trip_wide_target"]
    count = 3
    base_seed = 7
    vec = NativeVecEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_vec_table(),
        count=count,
        threads=2,
        base_seed=base_seed,
    )
    observations = vec.reset()
    assert observations.shape == (count, observation_dimension(case["spec"]))
    rng = np.random.default_rng(20260101)
    steps = len(case["bars"]) - 1
    script = rng.integers(0, 3, size=(steps, count))
    stride = 1_000_003
    for row in range(count):
        seed = base_seed + row * stride
        expected = _single_reference(case, seed, [int(a) for a in script[:, row]])
        vec_rewards = []
        for step in range(steps):
            vec.step_async(script[step])
            observations, rewards, dones, infos = vec.step_wait()
            vec_rewards.append((rewards[row], dones[row]))
            if step == steps - 1:
                assert dones[row], "the last bar truncates the episode"
                assert infos[row]["TimeLimit.truncated"] is True
                np.testing.assert_allclose(
                    infos[row]["terminal_observation"], expected[-1][3], rtol=1e-6, atol=1e-7
                )
        for step, (reward, _, _, _) in enumerate(expected):
            assert vec_rewards[step][0] == pytest.approx(reward, abs=1e-12), (row, step)
        # Reset the whole batch before the next row so every row starts from its own seed.
        vec.reset()
    vec.close()


def test_vec_env_reports_breach_as_termination_not_time_limit() -> None:
    case = CASES["breach_trailing_dd_terminates"]
    vec = NativeVecEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_table(case),
        count=2,
        threads=1,
        base_seed=0,
    )
    vec.reset()
    vec.step_async(np.array([0, 0]))
    vec.step_wait()
    vec.step_async(np.array([1, 0]))
    vec.step_wait()
    vec.step_async(np.array([1, 0]))
    _, rewards, dones, infos = vec.step_wait()
    # Both rows run the same tape and breach on the same bar: a termination, not a time limit.
    assert dones.all()
    for row in range(2):
        assert infos[row]["breach"] == "trailing_dd"
        assert infos[row]["TimeLimit.truncated"] is False
        assert rewards[row] == pytest.approx(-10.0)
    vec.close()


def test_vec_env_rejects_a_step_without_actions_and_failed_status() -> None:
    case = CASES["long_round_trip_wide_target"]
    vec = NativeVecEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_vec_table(),
        count=1,
    )
    with pytest.raises(RuntimeError, match="before step_async"):
        vec.step_wait()
    with pytest.raises(RuntimeError, match="failed during step"):
        NativeVecEnv._require([3], "step")
    with pytest.raises(RuntimeError, match="refused reset"):
        NativeVecEnv._require([2], "reset")
    vec.close()


def test_sb3_ppo_trains_on_the_native_vec_env() -> None:
    from stable_baselines3 import PPO

    case = CASES["long_round_trip_wide_target"]
    vec = NativeVecEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_vec_table(),
        count=2,
        threads=1,
        base_seed=3,
    )
    model = PPO(
        "MlpPolicy", vec, n_steps=8, batch_size=8, n_epochs=1, seed=0, device="cpu", verbose=0
    )
    model.learn(total_timesteps=32)
    vec.close()


def _vector_env(case: dict[str, Any], count: int, base_seed: int = 0) -> Any:
    return NativeGymVectorEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_vec_table(),
        count=count,
        threads=2,
        base_seed=base_seed,
    )


def test_gym_vector_env_has_the_gymnasium_vector_contract() -> None:
    case = CASES["long_round_trip_wide_target"]
    env = _vector_env(case, count=3)
    dimension = observation_dimension(case["spec"])
    assert env.num_envs == 3
    assert env.metadata["autoreset_mode"] is AutoresetMode.SAME_STEP
    assert env.single_observation_space.shape == (dimension,)
    assert env.observation_space.shape == (3, dimension)
    assert env.single_action_space.n == 3
    assert env.action_space.nvec.tolist() == [3, 3, 3]
    observations, info = env.reset(seed=5)
    assert observations.shape == (3, dimension)
    assert info == {}
    observations, rewards, terminations, truncations, infos = env.step(np.array([0, 1, 2]))
    assert observations.shape == (3, dimension)
    assert rewards.shape == (3,) and rewards.dtype == np.float64
    assert terminations.dtype == np.bool_ and truncations.dtype == np.bool_
    assert infos["action_refused"].shape == (3,)
    env.close()


def test_gym_vector_rejects_wrong_action_shape_and_range() -> None:
    case = CASES["long_round_trip_wide_target"]
    env = _vector_env(case, count=2)
    env.reset(seed=1)
    with pytest.raises(ValueError, match="expected 2 actions"):
        env.step(np.array([0, 0, 0]))
    with pytest.raises(ValueError, match="outside the action table"):
        env.step(np.array([0, 3]))
    env.close()


def test_gym_vector_rows_equal_single_environments_with_same_step_autoreset() -> None:
    case = CASES["long_round_trip_wide_target"]
    count = 3
    base_seed = 7
    env = _vector_env(case, count=count, base_seed=base_seed)
    env.reset(seed=base_seed)
    rng = np.random.default_rng(20260102)
    steps = len(case["bars"]) - 1
    script = rng.integers(0, 3, size=(steps, count))
    stride = 1_000_003
    rewards_by_row: list[list[float]] = [[] for _ in range(count)]
    for step in range(steps):
        _, rewards, terminations, truncations, infos = env.step(script[step])
        assert not np.any(terminations & truncations)
        for row in range(count):
            rewards_by_row[row].append(float(rewards[row]))
        if step == steps - 1:
            assert truncations.all(), "the last bar truncates every row"
            assert not terminations.any()
            assert infos["_final_obs"].all()
    for row in range(count):
        seed = base_seed + row * stride
        expected = _single_reference(case, seed, [int(a) for a in script[:, row]])
        for step, (reward, _, _, _) in enumerate(expected):
            assert rewards_by_row[row][step] == pytest.approx(reward, abs=1e-12), (row, step)
    env.close()


def test_gym_vector_final_observation_and_the_new_episode_match_single_environments() -> None:
    case = CASES["long_round_trip_wide_target"]
    count = 2
    base_seed = 11
    stride = 1_000_003
    env = _vector_env(case, count=count, base_seed=base_seed)
    env.reset(seed=base_seed)
    steps = len(case["bars"]) - 1
    script = np.zeros((steps, count), dtype=np.int64)
    for step in range(steps):
        observations, _, _, _, infos = env.step(script[step])
    for row in range(count):
        expected = _single_reference(case, base_seed + row * stride, [0] * steps)
        np.testing.assert_allclose(infos["final_obs"][row], expected[-1][3], rtol=1e-6, atol=1e-7)
    # After the auto-reset each row runs the episode of its next seed (episode count 1).
    fresh = NativeTradingEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_vec_table(),
    )
    for row in range(count):
        first, _ = fresh.reset(seed=base_seed + row * stride + 1)
        np.testing.assert_allclose(observations[row], first, rtol=1e-6, atol=1e-7)
    fresh.close()
    env.close()


def test_gym_vector_reports_breach_as_termination_not_truncation() -> None:
    case = CASES["breach_trailing_dd_terminates"]
    env = NativeGymVectorEnv(
        spec=case["spec"],
        bars=case["bars"],
        features=case["features"],
        action_table=_table(case),
        count=2,
        threads=1,
        base_seed=0,
    )
    env.reset()
    env.step(np.array([0, 0]))
    env.step(np.array([1, 0]))
    _, rewards, terminations, truncations, infos = env.step(np.array([1, 0]))
    assert terminations.all()
    assert not truncations.any()
    assert list(infos["breach"]) == ["trailing_dd", "trailing_dd"]
    np.testing.assert_allclose(rewards, [-10.0, -10.0])
    env.close()
