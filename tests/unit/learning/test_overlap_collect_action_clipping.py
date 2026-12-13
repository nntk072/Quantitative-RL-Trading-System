from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from gymnasium import spaces

from learning.rl.overlap_collect import OverlapCollector


def test_overlap_collector_stores_raw_action_and_steps_environment_with_clipped_action() -> None:
    raw_action = np.asarray([[1.4, -1.6]], dtype=np.float32)

    class Policy:
        _collecting_rollout = False

        def set_training_mode(self, _training: bool) -> None:
            pass

        def __call__(self, _observation: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                torch.as_tensor(raw_action),
                torch.zeros(1),
                torch.zeros(1),
            )

        def predict_values(self, _observation: torch.Tensor) -> torch.Tensor:
            return torch.zeros(1)

    class Buffer:
        def __init__(self) -> None:
            self.actions: list[np.ndarray[Any, Any]] = []

        def reset(self) -> None:
            pass

        def add(self, _obs: Any, actions: np.ndarray[Any, Any], *_args: Any) -> None:
            self.actions.append(np.array(actions, copy=True))

        def compute_returns_and_advantage(self, **_kwargs: Any) -> None:
            pass

    class Environment:
        num_envs = 1

        def __init__(self) -> None:
            self.actions: list[np.ndarray[Any, Any]] = []

        def step(
            self, actions: np.ndarray[Any, Any]
        ) -> tuple[
            np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], list[dict[str, Any]]
        ]:
            self.actions.append(np.array(actions, copy=True))
            return (
                np.zeros((1, 2), dtype=np.float32),
                np.zeros(1, dtype=np.float32),
                np.zeros(1, dtype=bool),
                [{}],
            )

    class Callback:
        def update_locals(self, _locals: dict[str, Any]) -> None:
            pass

        def on_step(self) -> bool:
            return True

    model = SimpleNamespace(
        action_space=spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
        device=torch.device("cpu"),
        gamma=0.99,
        num_timesteps=0,
        _update_info_buffer=lambda _infos, _dones: None,
    )
    buffer = Buffer()
    environment = Environment()
    collector = OverlapCollector.__new__(OverlapCollector)
    collector.model = model
    collector.snapshot_policy = Policy()
    collector.device = torch.device("cpu")
    collector._obs = np.zeros((1, 2), dtype=np.float32)
    collector._starts = np.ones(1, dtype=bool)

    assert collector._collect(environment, Callback(), buffer, n_steps=1)

    np.testing.assert_array_equal(buffer.actions[0], raw_action)
    np.testing.assert_array_equal(environment.actions[0], [[1.0, -1.0]])
