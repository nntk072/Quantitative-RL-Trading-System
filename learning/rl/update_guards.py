"""Guards applied around the PPO update after a rollout is collected.

PPO normalizes advantages per minibatch. When every reward in a rollout is zero, as after a
latched risk breach in a non-episodic training split, the advantages are critic residuals with
no reward signal, and normalization rescales them to unit size. The actor then takes full-size
steps on noise. ``install_zero_reward_update_skip`` skips the update for such rollouts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def rollout_has_reward_signal(rollout_buffer: Any) -> bool:
    """Return whether any reward in the collected rollout is nonzero.

    Args:
        rollout_buffer: SB3 rollout buffer whose ``rewards`` is a NumPy array or tensor.

    Returns:
        ``True`` when at least one stored reward is nonzero.
    """
    rewards = rollout_buffer.rewards
    if isinstance(rewards, torch.Tensor):
        return bool(torch.any(rewards != 0).item())
    return bool(np.any(np.asarray(rewards) != 0))


def install_zero_reward_update_skip(model: Any) -> None:
    """Skip ``model.train`` for rollouts whose rewards are all zero.

    The count of skipped updates is kept on ``model._zero_reward_updates_skipped`` and logged as
    ``train/zero_reward_updates_skipped``.

    Args:
        model: PPO model to patch in place.
    """
    original_train = model.train
    model._zero_reward_updates_skipped = 0

    def _train() -> None:
        """Run the original update unless the rollout carries no reward signal."""
        if not rollout_has_reward_signal(model.rollout_buffer):
            model._zero_reward_updates_skipped += 1
            model.logger.record(
                "train/zero_reward_updates_skipped", model._zero_reward_updates_skipped
            )
            return
        original_train()

    model.train = _train


__all__ = ["install_zero_reward_update_skip", "rollout_has_reward_signal"]
