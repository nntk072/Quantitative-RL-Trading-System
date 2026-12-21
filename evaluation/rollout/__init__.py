"""Policy rollouts and backend-neutral episode evaluation."""

from .baseline_signal_actions import discrete_actions_for_position_targets
from .episode_rollout import run_episode
from .random_eligible_setup import (
    AlwaysNoTradePolicy,
    AlwaysNoTradeRolloutModel,
    RandomEligibleSetupPolicy,
    RandomEligibleSetupRolloutModel,
)
from .sampled_episodes import evaluate_sampled_episodes, summarize_episodes
from .structure_priority_setup import (
    StructurePrioritySetupPolicy,
    StructurePrioritySetupRolloutModel,
)
from .technical_rule_setup import TechnicalRuleSetupPolicy, TechnicalRuleSetupRolloutModel
from .trained_policy_rollout import evaluate_model, evaluate_provider, make_action_fn

__all__ = [
    "RandomEligibleSetupPolicy",
    "RandomEligibleSetupRolloutModel",
    "AlwaysNoTradePolicy",
    "AlwaysNoTradeRolloutModel",
    "StructurePrioritySetupPolicy",
    "StructurePrioritySetupRolloutModel",
    "TechnicalRuleSetupPolicy",
    "TechnicalRuleSetupRolloutModel",
    "evaluate_model",
    "evaluate_sampled_episodes",
    "summarize_episodes",
    "evaluate_provider",
    "make_action_fn",
    "run_episode",
    "discrete_actions_for_position_targets",
]
