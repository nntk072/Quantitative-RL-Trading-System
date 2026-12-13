"""Exercise PPO CUDA-graph construction and minibatch math on CPU with fake CUDA APIs."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from learning.rl.update_graph import _StepGraph


class _FakeStream:
    def __init__(self) -> None:
        self.waited_for: list[Any] = []

    def wait_stream(self, stream: Any) -> None:
        self.waited_for.append(stream)


class _FakeGraph:
    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.optimizer: torch.optim.Optimizer = torch.optim.SGD(self.parameters(), lr=0.0)
        self.device = torch.device("cpu")
        self.reset_mode_prior_stats = Mock()
        self.evaluate_calls = 0

    def evaluate_actions(
        self, observations: dict[str, torch.Tensor], actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.evaluate_calls += 1
        values = self.weight * observations["x"]
        log_prob = -torch.square(actions - self.weight)
        entropy = torch.full_like(log_prob, 0.25)
        return values, log_prob, entropy


def _sample() -> SimpleNamespace:
    return SimpleNamespace(
        observations={"x": torch.tensor([1.0, 2.0])},
        actions=torch.tensor([0.0, 0.0]),
        old_log_prob=torch.tensor([-0.2, -0.1]),
        advantages=torch.tensor([1.0, -1.0]),
        returns=torch.tensor([0.5, 1.5]),
    )


def test_step_graph_captures_cpu_math_and_restores_capture_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    side_stream = _FakeStream()
    current_stream = _FakeStream()
    graph = _FakeGraph()
    synchronizations: list[None] = []
    stale_capture_modes: list[bool] = []
    monkeypatch.setattr(torch.cuda, "Stream", lambda: side_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda _graph, **_kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronizations.append(None))
    monkeypatch.setattr(
        torch.autograd.graph,
        "set_override_stale_capture_stream",
        stale_capture_modes.append,
        raising=False,
    )
    policy = _Policy()
    model = SimpleNamespace(
        policy=policy,
        normalize_advantage=True,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=1.0,
    )
    sample = _sample()

    step = _StepGraph(model, sample)
    step.clip.fill_(0.2)
    step._step()

    values = sample.observations["x"] * policy.weight
    log_prob = -torch.square(sample.actions - policy.weight)
    entropy = torch.full_like(log_prob, 0.25)
    advantages = (sample.advantages - sample.advantages.mean()) / (sample.advantages.std() + 1e-8)
    ratio = torch.exp(log_prob - sample.old_log_prob)
    policy_loss = -torch.minimum(
        advantages * ratio,
        advantages * torch.clamp(ratio, 1 - step.clip, 1 + step.clip),
    ).mean()
    clip_fraction = torch.mean((torch.abs(ratio - 1) > step.clip).float())
    value_loss = torch.nn.functional.mse_loss(sample.returns, values)
    entropy_loss = -entropy.mean()
    expected_stats = torch.stack((policy_loss, value_loss, entropy_loss, clip_fraction))
    log_ratio = log_prob - sample.old_log_prob
    expected_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)

    assert torch.allclose(step.stats, expected_stats)
    assert torch.allclose(step.kl, expected_kl)
    assert torch.allclose(step.loss, policy_loss + 0.01 * entropy_loss + 0.5 * value_loss)
    assert not step.bad.item()
    assert policy.evaluate_calls == 5  # three warmups, capture, and the direct math check
    policy.reset_mode_prior_stats.assert_called_once_with()
    assert stale_capture_modes == [True, False]
    assert side_stream.waited_for == [current_stream]
    assert current_stream.waited_for == [side_stream]
    assert synchronizations == [None]

    rollout_tensors = {
        "observation:x": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "actions": torch.tensor([0.0, 0.0, 0.1, 0.2]),
        "log_probs": torch.tensor([-0.2, -0.1, -0.3, -0.4]),
        "advantages": torch.tensor([1.0, -1.0, 0.5, -0.5]),
        "returns": torch.tensor([0.5, 1.5, 1.0, 2.0]),
    }
    indexed_step = _StepGraph(model, sample, rollout_tensors=rollout_tensors, batch_size=2)
    indexed_step.load_rollout(rollout_tensors)
    indexed_step.run_indexed(torch.tensor([0, 2]))
    assert graph.replays == 1
    assert torch.equal(indexed_step.batch_indices, torch.tensor([0, 2]))

    stats_total = torch.zeros(4)
    kl_epoch = torch.zeros(())
    step.run(sample, stats_total, kl_epoch)
    assert graph.replays == 2
    assert torch.allclose(stats_total, step.stats)
    assert torch.allclose(kl_epoch, step.kl)


def test_install_graphed_update_indexed_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from learning.rl import update_graph as ug

    side_stream = _FakeStream()
    current_stream = _FakeStream()
    graph = _FakeGraph()
    monkeypatch.setattr(torch.cuda, "Stream", lambda: side_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda _graph, **_kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.autograd.graph,
        "set_override_stale_capture_stream",
        lambda _flag: None,
        raising=False,
    )

    orig_as_tensor = torch.as_tensor
    monkeypatch.setattr(
        torch,
        "as_tensor",
        lambda data, dtype=None, device=None: orig_as_tensor(data, dtype=dtype),
    )

    class _IndexedPolicy(_Policy):
        trade_setup_mask_key = "x"
        log_std = torch.nn.Parameter(torch.zeros(1))

        def set_training_mode(self, _mode: bool) -> None:
            pass

        def validate_rollout_masks(self, _obs: dict[str, torch.Tensor]) -> None:
            pass

    policy = _IndexedPolicy()
    policy.optimizer.param_groups[0]["capturable"] = True
    policy.optimizer.state[policy.weight] = {"step": torch.tensor(1.0)}
    rollout_tensors = {
        "observation:x": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "actions": torch.tensor([0.0, 0.0, 0.1, 0.2]),
        "log_probs": torch.tensor([-0.2, -0.1, -0.3, -0.4]),
        "advantages": torch.tensor([1.0, -1.0, 0.5, -0.5]),
        "returns": torch.tensor([0.5, 1.5, 1.0, 2.0]),
    }

    class _FakeBuffer:
        buffer_size = 2
        n_envs = 2
        values = np.array([[0.5, 1.0], [1.5, 2.0]], dtype=np.float32)
        returns = np.array([[0.5, 1.5], [1.0, 2.0]], dtype=np.float32)

        def stage_to_device(self) -> dict[str, torch.Tensor]:
            return rollout_tensors

    recorded: dict[str, Any] = {}
    fallback_calls: list[None] = []

    model = SimpleNamespace(
        policy=policy,
        rollout_buffer=_FakeBuffer(),
        batch_size=2,
        n_epochs=2,
        normalize_advantage=True,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=1.0,
        _n_updates=0,
        _current_progress_remaining=1.0,
        lr_schedule=lambda _p: 3e-4,
        clip_range=lambda _p: 0.2,
        _update_learning_rate=lambda _opt: None,
        logger=SimpleNamespace(record=lambda k, v, **_kw: recorded.setdefault(k, v)),
        train=lambda: fallback_calls.append(None),
    )

    # First verify _graph_supported returns False on CPU and falls back.
    assert not ug._graph_supported(model)
    ug.install_graphed_update(model)
    model.train()
    assert len(fallback_calls) == 1

    # Now enable _graph_supported and run two updates (capture + load_rollout).
    monkeypatch.setattr(ug, "_graph_supported", lambda _m: True)
    model.train()
    model.train()
    assert model._n_updates == 4
    assert "train/loss" in recorded
    assert "train/std" in recorded
