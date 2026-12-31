"""Agent construction rejects incompatible action and observation contracts."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from gymnasium import Env, spaces
from omegaconf import OmegaConf

from learning.rl.agent import _FastSerialVecEnv, build_agent


def _environment(
    *, setup: bool = False, geometry: bool = False, regime: bool = False
) -> SimpleNamespace:
    observations: dict[str, spaces.Space[Any]] = {
        "seq": spaces.Box(-1, 1, (4, 3), dtype=np.float32),
        "account": spaces.Box(-1, 1, (2,), dtype=np.float32),
    }
    if regime:
        observations["regime"] = spaces.Box(-1, 1, (2,), dtype=np.float32)
    return SimpleNamespace(
        observation_space=spaces.Dict(observations),
        action_space=spaces.Box(-1, 1, (2,), dtype=np.float32),
        trade_setup_actions=setup,
        candidate_geometry_actions=geometry,
    )


@pytest.mark.parametrize(
    "setup, geometry, regime, distribution, algo, arch, message",
    [
        (True, False, False, "trade_setup_hybrid_v1", "sac", "tcn", "require PPO"),
        (True, False, False, "clamped_diagonal_gaussian", "ppo", "tcn", "masked trade-setup"),
        (False, False, False, "trade_setup_hybrid_v1", "ppo", "tcn", "requires trade setup"),
        (
            False,
            True,
            False,
            "clamped_diagonal_gaussian",
            "ppo",
            "tcn",
            "candidate_geometry_actions requires",
        ),
        (
            True,
            False,
            False,
            "trade_setup_candidate_geometry_v1",
            "ppo",
            "tcn",
            "candidate_geometry_actions=true",
        ),
        (False, False, True, "clamped_diagonal_gaussian", "ppo", "tcn", "regime observation"),
        (
            False,
            False,
            False,
            "clamped_diagonal_gaussian",
            "ppo",
            "tcn_regime",
            "regime observation",
        ),
        (False, False, False, "clamped_diagonal_gaussian", "ppo", "mtf", "mtf=True"),
    ],
)
def test_agent_rejects_mismatched_environment_contracts(
    setup: bool, geometry: bool, regime: bool, distribution: str, algo: str, arch: str, message: str
) -> None:
    cfg = OmegaConf.create(
        {"env": {"reward_mode": "dsr"}, "ppo": {"policy_distribution": distribution}}
    )
    with pytest.raises(ValueError, match=message):
        build_agent(
            _environment(setup=setup, geometry=geometry, regime=regime), cfg, algo=algo, arch=arch
        )


class _OneStepEnv(Env[Any, Any]):
    observation_space = spaces.Box(-10, 10, (1,), dtype=np.float32)
    action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        return np.array([0], dtype=np.float32), {"reset": True}

    def step(self, action):
        return np.array([1], dtype=np.float32), 2.0, False, True, {"action": int(action)}


def test_serial_vec_env_preserves_terminal_observation_on_truncation() -> None:
    env = _FastSerialVecEnv([_OneStepEnv])
    env.reset()
    observations, rewards, dones, infos = env.step(np.array([1]))
    np.testing.assert_array_equal(observations, [[0]])
    np.testing.assert_array_equal(rewards, [2])
    assert dones.tolist() == [True]
    assert infos[0]["TimeLimit.truncated"] is True
    np.testing.assert_array_equal(infos[0]["terminal_observation"], [1])
    assert env.reset_infos == [{"reset": True}]
    env.close()


@pytest.mark.parametrize(
    "algo, settings, message",
    [
        (
            "ppo",
            {"ppo": {"gamma": 1, "gae_lambda": 1, "skip_zero_reward_updates": True}},
            "sparse and terminal",
        ),
        ("sac", {"sac": {"gamma": 0.9}}, "SAC gamma=1"),
        ("unknown", {}, "unsupported for algo"),
    ],
)
def test_survival_objective_rejects_incompatible_learning_settings(algo, settings, message) -> None:
    from learning.rl.agent import _validate_survival_objective_config

    cfg = OmegaConf.create({"env": {"reward_mode": "survival"}, **settings})
    with pytest.raises(ValueError, match=message):
        _validate_survival_objective_config(cfg, algo)


def test_periodic_checkpoint_latches_budget_and_fold_termination(tmp_path, monkeypatch) -> None:
    from learning.rl.callbacks import PeriodicCheckpointCallback

    writes = []
    monkeypatch.setattr(
        "learning.rl.callbacks.write_fit_stop_latch",
        lambda path, **kwargs: writes.append((path, kwargs)),
    )
    callback = PeriodicCheckpointCallback(
        save_freq=10,
        save_path=tmp_path / "fold",
        checkpoint_identity={
            "studio_scope": "test",
            "requested_transitions": 20,
            "phase": "walk_forward_fold",
        },
        verbose=0,
    )
    callback.num_timesteps = 19
    callback._on_rollout_end()
    assert writes == []
    callback.num_timesteps = 20
    callback._on_rollout_end()
    callback._save_pending = True
    callback._on_training_end()
    assert not callback._save_pending
    assert writes == [
        (
            tmp_path / "fold" / "fit_end_latch.json",
            {"reason": "training_budget_collected", "timestep": 20},
        ),
        (tmp_path / "fold" / "fit_end_latch.json", {"reason": "training_ended", "timestep": 20}),
    ]
    callback.checkpoint_identity = {"studio_scope": "test", "requested_transitions": 20}
    assert callback._fit_latch_path() == tmp_path / "fit_end_latch.json"


def test_early_abort_marks_invalid_episode_values() -> None:
    from learning.rl.callbacks import EarlyAbortCallback

    callback = EarlyAbortCallback(min_timesteps=0)
    callback._note_episode({"end_equity": "invalid", "reward_sum": float("inf")})
    assert callback._nonfinite
    assert len(callback._episodes) == 1
    assert not callback._on_step()
    assert callback.reason is not None


def test_resumable_checkpoint_rejects_non_rollout_boundaries(tmp_path, monkeypatch) -> None:
    from learning.rl.callbacks import PeriodicCheckpointCallback

    monkeypatch.setattr("learning.rl.callbacks.collection_steps", lambda _model: 4)
    callback = PeriodicCheckpointCallback(
        save_freq=10,
        save_path=tmp_path,
        checkpoint_identity={"studio_scope": "test", "requested_transitions": 20},
        verbose=0,
    )
    model = SimpleNamespace(num_timesteps=7)
    callback.init_callback(model)  # type: ignore[arg-type]
    callback.num_timesteps = 7
    with pytest.raises(ValueError, match="updated rollout"):
        callback._save()
    model.num_timesteps = 20
    callback.num_timesteps = 20
    with pytest.raises(ValueError, match="updated rollout"):
        callback._save()


def test_checkpoint_collection_steps_requires_step_frequency() -> None:
    from learning.rl.checkpoint_runtime import collection_steps

    assert collection_steps(SimpleNamespace(n_steps=8, n_envs=3)) == 24
    assert collection_steps(SimpleNamespace(train_freq=2, n_envs=3)) == 6
    frequency = SimpleNamespace(unit=SimpleNamespace(value="step"), frequency=4)
    assert collection_steps(SimpleNamespace(train_freq=frequency, n_envs=3)) == 12
    frequency.unit.value = "episode"
    with pytest.raises(ValueError, match="step frequency"):
        collection_steps(SimpleNamespace(train_freq=frequency, n_envs=3))


@pytest.mark.parametrize(
    "payload",
    [b"\xff", b"{", b"{}", b'{"__qrl_payload_schema__":"sb3-training-runtime-json-v1","state":{}}'],
)
def test_checkpoint_runtime_rejects_malformed_payload(tmp_path, payload: bytes) -> None:
    import hashlib

    from learning.rl.checkpoint_runtime import load_training_runtime

    path = tmp_path / "runtime.json"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="unsupported schema"):
        load_training_runtime(path, expected_sha256=hashlib.sha256(payload).hexdigest())
    with pytest.raises(ValueError, match="differs from its receipt"):
        load_training_runtime(path, expected_sha256="0" * 64)


def test_runtime_restore_rejects_incomplete_callback_and_replay_state() -> None:
    from learning.rl.checkpoint_runtime import RUNTIME_STATE_SCHEMA, restore_training_runtime

    model = SimpleNamespace(
        get_env=lambda: SimpleNamespace(envs=[object()], num_envs=1),
        num_timesteps=4,
        device="cpu",
        replay_buffer=None,
    )
    state = {
        "schema": RUNTIME_STATE_SCHEMA,
        "environment_states": [{}],
        "last_obs": {},
        "last_episode_starts": [False],
        "rng": {},
        "num_timesteps": 4,
        "device": "cpu",
        "callback_states": [],
    }
    with pytest.raises(ValueError, match="missing callback states"):
        restore_training_runtime(model, {**state, "callback_states": None})
    with pytest.raises(ValueError, match="replay buffer does not match"):
        restore_training_runtime(model, {**state, "replay_buffer": {}})
    model.replay_buffer = object()
    with pytest.raises(ValueError, match="replay state is invalid"):
        restore_training_runtime(model, {**state, "replay_buffer": []})


def test_callback_restore_rejects_mismatched_identity_and_values() -> None:
    from stable_baselines3.common.callbacks import BaseCallback

    from learning.rl.checkpoint_runtime import capture_callback_states, restore_callback_states

    class Callback(BaseCallback):
        def _on_step(self) -> bool:
            return True

    callback = Callback()
    states = capture_callback_states([callback])
    with pytest.raises(ValueError, match="count differs"):
        restore_callback_states([], states)
    with pytest.raises(ValueError, match="order or type differs"):
        restore_callback_states([callback], [{**states[0], "index": 1}])
    with pytest.raises(ValueError, match="no values mapping"):
        restore_callback_states([callback], [{**states[0], "values": None}])


def test_pending_runtime_restoration_preserves_callback_root_forms() -> None:
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList

    from learning.rl.checkpoint_runtime import (
        TrainingRuntimeRestoreCallback,
        callbacks_with_restored_runtime,
        capture_callback_states,
    )

    class Callback(BaseCallback):
        def _on_step(self) -> bool:
            return True

    callback = Callback()
    model = SimpleNamespace()
    assert callbacks_with_restored_runtime(callback, model) is callback
    assert model._checkpoint_callback_root is callback
    states = capture_callback_states([callback])
    for root in ([callback], CallbackList([callback]), callback):
        model._pending_training_callback_states = states
        result = callbacks_with_restored_runtime(root, model)
        assert result[0] is callback
        assert isinstance(result[-1], TrainingRuntimeRestoreCallback)
        assert model._checkpoint_callback_root is result
        assert not hasattr(model, "_pending_training_callback_states")


def test_callback_capture_rejects_uncopyable_state() -> None:
    from learning.rl.checkpoint_runtime import capture_callback_states

    class Uncopyable:
        def __deepcopy__(self, _memo: dict[int, Any]) -> Any:
            raise RuntimeError("cannot copy")

    callback = SimpleNamespace(on_step=lambda: None, state=Uncopyable())
    with pytest.raises(TypeError, match="state cannot be checkpointed"):
        capture_callback_states(callback)
