from __future__ import annotations

from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from learning.rl import agent


def test_reapply_run_device_policy_leaves_cpu_policy_unchanged(monkeypatch) -> None:
    calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        agent,
        "configure_accelerator_for_training",
        lambda device, *, cudnn_benchmark: calls.append((device, cudnn_benchmark)),
    )
    model = SimpleNamespace(device=torch.device("cpu"))
    cfg = OmegaConf.create({"compute": {"cudnn_benchmark": True, "autocast_dtype": "auto"}})

    assert agent.reapply_run_device_policy(model, cfg) is model
    assert calls == [(torch.device("cpu"), True)]


def test_reapply_run_device_policy_passes_run_cudnn_setting(monkeypatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(
        agent,
        "configure_accelerator_for_training",
        lambda device, *, cudnn_benchmark: calls.append(cudnn_benchmark),
    )
    model = SimpleNamespace(device=torch.device("cpu"))

    agent.reapply_run_device_policy(
        model, OmegaConf.create({"compute": {"cudnn_benchmark": False}})
    )
    agent.reapply_run_device_policy(model, OmegaConf.create({}))

    assert calls == [False, True]
