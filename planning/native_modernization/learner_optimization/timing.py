"""LEARNER-OPTIMIZATION: timed PPO update steps, with dispersion, on the device the caller selects.

The timing covers ``learn`` on a fixed-seed synthetic environment, so the workload is the same on every
run. Device placement is the caller's choice: CPU smoke runs on the login host are not timed results;
the GPU timings run inside an allocation through the resource operator.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

SEED = 20260101


def _cartpole_env() -> Any:
    import gymnasium as gym

    return gym.make("CartPole-v1")


def time_update_steps(transitions: int, reps: int, device: str = "cpu") -> dict[str, Any]:
    """Time PPO learning over ``transitions`` steps, ``reps`` times, and summarise the samples.

    Args:
        transitions: Environment steps per repetition; at least one update.
        reps: Repetitions; at least one.
        device: Torch device name, for example ``cpu`` or ``cuda:0``.

    Returns:
        The device, the transitions, every sample in seconds, and the summary (p50, p95, mean, std).

    Raises:
        ValueError: If ``transitions`` or ``reps`` is not positive.
    """
    if transitions < 1 or reps < 1:
        raise ValueError("transitions and reps must be positive")
    from stable_baselines3 import PPO

    samples: list[float] = []
    for rep in range(reps):
        env = _cartpole_env()
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=256,
            batch_size=64,
            n_epochs=4,
            device=device,
            verbose=0,
            seed=SEED + rep,
        )
        start = time.perf_counter()
        model.learn(total_timesteps=transitions)
        samples.append(time.perf_counter() - start)
    values = np.asarray(samples, dtype=float)
    return {
        "device": device,
        "transitions": transitions,
        "samples_seconds": samples,
        "summary": {
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        },
    }
