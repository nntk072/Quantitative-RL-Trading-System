"""Distribution strategy-alignment reward.

Event-based, never continuous: rewards the *entry* transition only when the
distribution leg is already past the opposing-gap failure and the trade
points with that leg. A break of structure is not required.
"""

from __future__ import annotations


class DistributionReward:
    """Reward a single position-entry event under the distribution setup chain.

    Args:
        entry_bonus: Positive bonus for an entry on a distribution bar after the gap failed.
        sweep_penalty: Negative reward for an entry that is not on that bar.
        distribution_bonus: Positive bonus for an entry during the distribution phase.
    """

    #: Keyword inputs this reward consumes (for CompositeReward filtering).
    required_inputs: tuple[str, ...] = (
        "position_changed",
        "direction",
        "distribution_after_ifvg",
        "distribution_phase",
    )

    def __init__(
        self,
        entry_bonus: float,
        sweep_penalty: float,
        distribution_bonus: float,
    ) -> None:
        """Store the reward weights.

        Args:
            entry_bonus: Reward added when the entry follows a failed opposing gap.
            sweep_penalty: Penalty subtracted when it does not.
            distribution_bonus: Extra reward when the entry is in the distribution phase.
        """
        self.entry_bonus = float(entry_bonus)
        self.sweep_penalty = float(sweep_penalty)
        self.distribution_bonus = float(distribution_bonus)

    def reset(self) -> None:
        """Reset per-episode state (no-op: the reward is stateless)."""

    def __call__(
        self,
        *,
        position_changed: bool,
        direction: int,
        distribution_after_ifvg: bool,
        distribution_phase: bool,
    ) -> float:
        """Compute the entry-event reward for the current step.

        Only a position transition (``position_changed`` and a non-zero ``direction``) earns
        anything. The entry is consistent when the open is on a distribution bar after the
        opposing gap failed.

        Args:
            position_changed: Whether the position changed on this step.
            direction: Signed trade direction: ``1`` long, ``-1`` short, ``0`` none.
            distribution_after_ifvg: Whether the open follows a failed opposing gap.
            distribution_phase: Whether the bar is in the distribution phase.

        Returns:
            ``entry_bonus`` or minus ``sweep_penalty``, plus ``distribution_bonus`` in the
            distribution phase; ``0.0`` without a transition.
        """
        if not position_changed or direction == 0:
            return 0.0

        reward = 0.0
        if distribution_after_ifvg:
            reward += self.entry_bonus
        else:
            reward -= self.sweep_penalty
        if distribution_phase:
            reward += self.distribution_bonus
        return reward
