"""The rollout buffer stores each observation with one copy."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.buffers import DictRolloutBuffer

from learning.rl.rollout_buffer import (
    DeviceDictRolloutBuffer,
    install_pinned_rollout_obs,
    install_single_copy_add,
)


def _space() -> spaces.Dict:
    return spaces.Dict(
        {
            "seq": spaces.Box(-np.inf, np.inf, (4, 3), dtype=np.float32),
            "account": spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32),
        }
    )


def test_single_copy_add_matches_sb3_and_keeps_source() -> None:
    obs_space = _space()
    action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    reference = DictRolloutBuffer(4, obs_space, action_space, device="cpu", n_envs=2)
    updated = DictRolloutBuffer(4, obs_space, action_space, device="cpu", n_envs=2)
    install_single_copy_add(updated)

    seq_arr = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    seq = np.ascontiguousarray(seq_arr[:, ::-1, :])  # non-contiguous window
    obs = {"seq": seq, "account": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)}
    action = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
    reward = np.array([0.5, -0.5], dtype=np.float32)
    starts = np.array([1.0, 0.0], dtype=np.float32)
    value = torch.tensor([[1.5], [2.5]])
    log_prob = torch.tensor([-0.25, -0.75])
    source = obs["seq"].copy()

    reference.add(obs, action, reward, starts, value, log_prob)
    updated.add(obs, action, reward, starts, value, log_prob)

    assert np.array_equal(updated.observations["seq"][0], reference.observations["seq"][0])
    assert np.array_equal(updated.observations["account"][0], reference.observations["account"][0])
    assert np.array_equal(updated.actions[0], reference.actions[0])
    assert np.array_equal(updated.rewards[0], reference.rewards[0])
    assert np.array_equal(updated.values[0], reference.values[0])
    assert np.array_equal(updated.log_probs[0], reference.log_probs[0])
    assert np.array_equal(obs["seq"], source)
    assert updated.pos == 1


def test_device_rollout_buffer_matches_sb3_minibatches_and_resets() -> None:
    obs_space = _space()
    action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    reference = DictRolloutBuffer(4, obs_space, action_space, device="cpu", n_envs=2)
    staged = DeviceDictRolloutBuffer(4, obs_space, action_space, device="cpu", n_envs=2)
    rng = np.random.default_rng(17)

    for key in reference.observations:
        reference.observations[key][:] = rng.standard_normal(
            reference.observations[key].shape, dtype=np.float32
        )
        staged.observations[key][:] = reference.observations[key]
    for name in ("actions", "values", "log_probs", "advantages", "returns"):
        target = getattr(reference, name)
        target[:] = rng.standard_normal(target.shape, dtype=np.float32)
        getattr(staged, name)[:] = target
    for buffer in (reference, staged):
        buffer.pos = buffer.buffer_size
        buffer.full = True

    np.random.seed(314)
    reference_batches = list(reference.get(batch_size=5))
    np.random.seed(314)
    staged_batches = list(staged.get(batch_size=5))

    assert len(reference_batches) == len(staged_batches)
    for reference_batch, staged_batch in zip(reference_batches, staged_batches, strict=True):
        for field in (
            "observations",
            "actions",
            "old_values",
            "old_log_prob",
            "advantages",
            "returns",
        ):
            reference_value = getattr(reference_batch, field)
            staged_value = getattr(staged_batch, field)
            if isinstance(reference_value, dict):
                assert reference_value.keys() == staged_value.keys()
                for key in reference_value:
                    assert torch.equal(reference_value[key], staged_value[key])
            else:
                assert torch.equal(reference_value, staged_value)

    assert staged._device_rollout
    staged.reset()
    assert staged._device_rollout == {}
    assert not staged.generator_ready


def test_install_pinned_rollout_obs_and_stage_to_device() -> None:
    obs_space = _space()
    action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    staged = DeviceDictRolloutBuffer(2, obs_space, action_space, device="cpu", n_envs=2)
    staged.observations["seq"][:] = 1.0
    staged.observations["account"][:] = 2.0
    staged.actions[:] = 0.5
    staged.values[:] = 1.0
    staged.log_probs[:] = -0.5
    staged.advantages[:] = 0.25
    staged.returns[:] = 1.25
    staged.pos = staged.buffer_size
    staged.full = True

    tensors = staged.stage_to_device()
    assert set(tensors) >= {
        "observation:seq",
        "observation:account",
        "actions",
        "log_probs",
        "advantages",
        "returns",
    }
    assert tensors["observation:seq"].shape == (4, 4, 3)

    called: list[str] = []

    class _FakeModel:
        device = torch.device("cpu")

        def collect_rollouts(self, *args: object, **kwargs: object) -> str:
            called.append("collect")
            return "ok"

    model = _FakeModel()
    install_pinned_rollout_obs(model)
    # Re-installing is idempotent
    install_pinned_rollout_obs(model)
    assert model.collect_rollouts() == "ok"
    assert called == ["collect"]
    assert not hasattr(model, "_pinned_rollout_obs")


def test_install_pinned_rollout_obs_cuda_staging(monkeypatch: object) -> None:
    from typing import Any

    import pytest
    import stable_baselines3.common.on_policy_algorithm as opa

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    orig_empty = torch.empty

    def _cpu_empty(*size: Any, **kwargs: Any) -> torch.Tensor:
        kwargs.pop("pin_memory", None)
        kwargs.pop("device", None)
        return orig_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    obs = {"seq": np.ones((2, 4, 3), dtype=np.float32)}

    class _FakeCudaModel:
        device = torch.device("cuda")

        def collect_rollouts(self) -> tuple[Any, Any, tuple[Any, Any]]:
            cuda_out = opa.obs_as_tensor(obs, torch.device("cuda"))  # type: ignore[attr-defined]
            cuda_out2 = opa.obs_as_tensor(obs, torch.device("cuda"))  # type: ignore[attr-defined]
            cpu_out = opa.obs_as_tensor(obs, torch.device("cpu"))  # type: ignore[attr-defined]
            arr_out = opa.obs_as_tensor(obs["seq"], torch.device("cpu"))  # type: ignore[attr-defined]
            return cuda_out, cuda_out2, (cpu_out, arr_out)

    model = _FakeCudaModel()
    install_pinned_rollout_obs(model)
    assert getattr(model, "_pinned_rollout_obs", False) is True
    out1, out2, (cpu_out, arr_out) = model.collect_rollouts()
    assert isinstance(out1, dict) and torch.equal(out1["seq"], torch.ones(2, 4, 3))
    assert isinstance(out2, dict) and out2["seq"] is out1["seq"]
    assert isinstance(cpu_out, dict) and torch.equal(cpu_out["seq"], torch.ones(2, 4, 3))
    assert torch.equal(arr_out, torch.ones(2, 4, 3))

    # Also exercise DeviceDictRolloutBuffer._stage_array_to_device CUDA pinned pool path.
    obs_space = _space()
    action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    staged = DeviceDictRolloutBuffer(2, obs_space, action_space, device="cpu", n_envs=2)
    staged.observations["seq"][:] = 1.0
    staged.observations["account"][:] = 2.0
    staged.actions[:] = 0.5
    staged.values[:] = 1.0
    staged.log_probs[:] = -0.5
    staged.advantages[:] = 0.25
    staged.returns[:] = 1.25
    staged.pos = staged.buffer_size
    staged.full = True
    staged.device = torch.device("cuda")
    first_cuda = staged.stage_to_device()
    second_cuda = staged.stage_to_device()
    assert first_cuda["observation:seq"] is second_cuda["observation:seq"]
    assert torch.equal(second_cuda["observation:seq"], torch.ones(4, 4, 3))
