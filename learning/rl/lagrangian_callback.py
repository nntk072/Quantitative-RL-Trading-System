"""Lagrangian risk-cost dual update callback for SB3 PPO."""

from __future__ import annotations

import logging
from typing import Any, cast

import numpy as np

try:
    from stable_baselines3.common.callbacks import BaseCallback as _Base
except ImportError:
    _Base = object  # type: ignore[assignment,misc]
    _SB3_AVAILABLE = False
else:
    _SB3_AVAILABLE = True

log = logging.getLogger("learning.rl.callbacks")

if _SB3_AVAILABLE:

    class LagrangianRiskCallback(_Base):
        """Primal-dual PPO penalty on account risk costs.

        Each step subtracts ``lambda * cost`` from the reward, in place on the rollout's reward
        array. The cost of a step is the largest of three terms: the daily cost normalized to
        ``max_loss_limit_usd``, the max-loss cost, and, when ``trailing_dd_limit_usd`` is positive,
        the trailing cost normalized the same way. A breach flag in the constraints counts as a
        cost of 1.0. Costs are summed per episode with a per-step discount of
        ``cost_discount_gamma``. At rollout end, if any episodes completed, ``lambda`` moves by
        ``dual_learning_rate * (mean completed cost - episode_cost_budget)`` and is clipped to
        ``[0, lambda_max]``.

        The environment's hard account guardrails are unchanged. This is a learning objective, not
        a risk guarantee.
        """

        #: Version of the persisted constrained-RL state. Bump it when ``_config_state`` changes.
        _STATE_VERSION = 3

        def __init__(
            self,
            *,
            episode_cost_budget: float = 1.0,
            dual_learning_rate: float = 0.1,
            lambda_initial: float = 0.0,
            lambda_max: float = 100.0,
            gamma: float = 0.99,
            cost_discount_gamma: float | None = None,
            daily_loss_limit_usd: float = 5_000.0,
            max_loss_limit_usd: float = 10_000.0,
            trailing_dd_limit_usd: float = 0.0,
            verbose: int = 0,
        ) -> None:
            """Validate the settings and initialize the multiplier and episode accumulators.

            Args:
                episode_cost_budget: Target mean cost per completed episode, in units of
                    ``max_loss_limit_usd``. Must be nonnegative.
                dual_learning_rate: Step size of the multiplier update. Must be positive.
                lambda_initial: Starting multiplier, within ``[0, lambda_max]``.
                lambda_max: Upper bound on the multiplier. Must be positive.
                gamma: PPO discount factor, in ``(0, 1]``.
                cost_discount_gamma: Per-step discount applied to the episode cost accumulator,
                    in ``(0, 1]``. None uses ``gamma``.
                daily_loss_limit_usd: Daily loss limit in USD. Used to normalize the daily cost.
                    Must be nonnegative.
                max_loss_limit_usd: Maximum-loss limit in USD. The unit in which every cost is
                    expressed. Must be positive.
                trailing_dd_limit_usd: Trailing drawdown limit in USD. Must be nonnegative. Zero
                    disables the trailing cost term.
                verbose: SB3 verbosity level.

            Raises:
                ValueError: If any setting is not finite, a bound or sign check fails, or
                    ``lambda_initial`` lies outside ``[0, lambda_max]``.
            """
            super().__init__(verbose=verbose)
            cost_gamma = gamma if cost_discount_gamma is None else cost_discount_gamma
            configured_values = np.asarray(
                [
                    episode_cost_budget,
                    dual_learning_rate,
                    lambda_initial,
                    lambda_max,
                    gamma,
                    cost_gamma,
                    daily_loss_limit_usd,
                    max_loss_limit_usd,
                    trailing_dd_limit_usd,
                ],
                dtype=np.float64,
            )
            if not np.isfinite(configured_values).all():
                raise ValueError("Lagrangian PPO settings must all be finite")
            if episode_cost_budget < 0.0:
                raise ValueError("episode_cost_budget must be nonnegative")
            if dual_learning_rate <= 0.0:
                raise ValueError("dual_learning_rate must be positive")
            if not 0.0 < gamma <= 1.0 or not 0.0 < cost_gamma <= 1.0:
                raise ValueError("PPO gamma and cost_discount_gamma must be in (0, 1]")
            if daily_loss_limit_usd < 0.0 or max_loss_limit_usd <= 0.0:
                raise ValueError("Q5 loss limits must be nonnegative and max loss positive")
            if trailing_dd_limit_usd < 0.0:
                raise ValueError("Q5 trailing limit must be nonnegative")
            if lambda_initial < 0.0 or lambda_max <= 0.0 or lambda_initial > lambda_max:
                raise ValueError("Lagrange multiplier bounds are invalid")
            self.episode_cost_budget = float(episode_cost_budget)
            self.dual_learning_rate = float(dual_learning_rate)
            self.lambda_initial = float(lambda_initial)
            self.lambda_max = float(lambda_max)
            self.gamma = float(gamma)
            self.cost_discount_gamma = float(cost_gamma)
            self.daily_loss_limit_usd = float(daily_loss_limit_usd)
            self.max_loss_limit_usd = float(max_loss_limit_usd)
            self.trailing_dd_limit_usd = float(trailing_dd_limit_usd)
            self.lagrange_multiplier = self.lambda_initial
            self._episode_costs: np.ndarray[Any, Any] = np.zeros(0, dtype=np.float64)
            self._episode_cost_discounts: np.ndarray[Any, Any] = np.ones(0, dtype=np.float64)
            self._completed_costs: list[float] = []
            self._rollout_environment_reward = 0.0
            self._rollout_penalty = 0.0
            self._rollout_transitions = 0
            self._dual_updates = 0

        def _config_state(self) -> dict[str, float | int]:
            """Return the settings that a resumed checkpoint must match exactly.

            Returns:
                Mapping of the version and every configured setting, keyed by name.
            """
            return {
                "version": self._STATE_VERSION,
                "episode_cost_budget": self.episode_cost_budget,
                "dual_learning_rate": self.dual_learning_rate,
                "lambda_initial": self.lambda_initial,
                "lambda_max": self.lambda_max,
                "gamma": self.gamma,
                "cost_discount_gamma": self.cost_discount_gamma,
                "daily_loss_limit_usd": self.daily_loss_limit_usd,
                "max_loss_limit_usd": self.max_loss_limit_usd,
                "trailing_dd_limit_usd": self.trailing_dd_limit_usd,
            }

        def _persist_state(self) -> None:
            """Write the settings, multiplier, and dual-update count to ``model._constrained_rl_state``.

            The attribute is replaced in place on the model, so ``_on_training_start`` can restore it
            from a saved checkpoint.
            """
            cast(Any, self.model)._constrained_rl_state = {
                **self._config_state(),
                "lagrange_multiplier": self.lagrange_multiplier,
                "dual_updates": self._dual_updates,
            }

        def _on_training_start(self) -> None:
            """Restore the multiplier from a resumed checkpoint and size the episode accumulators.

            Raises:
                ValueError: If a saved setting differs from this callback's configuration, or the
                    saved multiplier lies outside ``[0, lambda_max]``.
            """
            state = getattr(self.model, "_constrained_rl_state", None)
            if state is not None:
                expected = self._config_state()
                for key, value in expected.items():
                    if state.get(key) != value:
                        raise ValueError(
                            f"checkpoint constrained-RL setting {key!r} differs from config"
                        )
                self.lagrange_multiplier = float(state["lagrange_multiplier"])
                self._dual_updates = int(state.get("dual_updates", 0))
                if not 0.0 <= self.lagrange_multiplier <= self.lambda_max:
                    raise ValueError("checkpoint Lagrange multiplier is outside configured bounds")
            self._episode_costs = np.zeros(int(self.model.n_envs), dtype=np.float64)
            self._episode_cost_discounts = np.ones(int(self.model.n_envs), dtype=np.float64)
            self._persist_state()

        def _episode_cost(self, info: Any) -> float:
            """Return one environment step's risk cost, in units of ``max_loss_limit_usd``.

            Args:
                info: Step info dict. Its ``constraints`` entry supplies ``daily_cost``,
                    ``max_loss_cost``, ``trailing_cost``, and the breach flags. Anything that is
                    not a dict, or whose ``constraints`` is not a dict, costs 0.0.

            Returns:
                The largest of the normalized daily, max-loss, and (when enabled) trailing costs,
                and 1.0 when any breach flag is set. Never negative.
            """
            if not isinstance(info, dict):
                return 0.0
            constraints = info.get("constraints", {})
            if not isinstance(constraints, dict):
                return 0.0
            daily_cost = max(0.0, float(constraints.get("daily_cost", 0.0)))
            max_loss_cost = max(0.0, float(constraints.get("max_loss_cost", 0.0)))
            trailing_cost = max(0.0, float(constraints.get("trailing_cost", 0.0)))
            costs = [
                daily_cost * self.daily_loss_limit_usd / self.max_loss_limit_usd,
                max_loss_cost,
            ]
            if self.trailing_dd_limit_usd > 0.0:
                costs.append(trailing_cost * self.trailing_dd_limit_usd / self.max_loss_limit_usd)
            breached = any(
                bool(constraints.get(key, False))
                for key in ("daily_breach", "max_loss_breach", "trailing_breach")
            )
            return max([*costs, float(breached)], default=0.0)

        def _on_step(self) -> bool:
            """Apply the penalty to this step's rewards and accumulate the episode costs.

            Modifies the ``rewards`` array from SB3's ``locals`` in place. Environment reward is
            logged before the penalty is applied.

            Returns:
                Always True, so training continues.

            Raises:
                RuntimeError: If the callback did not receive VecEnv step data, or the batch size
                    differs from the size set at training start.
            """
            rewards = self.locals.get("rewards")
            dones = self.locals.get("dones")
            infos = self.locals.get("infos")
            if not isinstance(rewards, np.ndarray) or dones is None or infos is None:
                raise RuntimeError("Lagrangian PPO callback did not receive VecEnv step data")
            if len(rewards) != len(self._episode_costs) or len(infos) != len(rewards):
                raise RuntimeError("Lagrangian PPO callback environment batch size changed")

            self._rollout_environment_reward += float(np.sum(rewards))
            costs = np.asarray([self._episode_cost(info) for info in infos], dtype=np.float64)
            penalties = self.lagrange_multiplier * costs
            rewards -= penalties.astype(rewards.dtype, copy=False)
            self._rollout_penalty += float(np.sum(penalties))
            self._rollout_transitions += int(len(rewards))

            done_values = np.asarray(dones, dtype=bool)
            self._episode_costs += self._episode_cost_discounts * costs
            self._episode_cost_discounts *= self.cost_discount_gamma
            for index, done in enumerate(done_values):
                if done:
                    self._completed_costs.append(float(self._episode_costs[index]))
                    self._episode_costs[index] = 0.0
                    self._episode_cost_discounts[index] = 1.0
            return True

        def _on_rollout_end(self) -> None:
            """Log rollout statistics, update the multiplier from completed episodes, and persist.

            The multiplier changes only when at least one episode completed during the rollout.
            The rollout accumulators are reset afterward.
            """
            model: Any = self.model
            steps = max(1, self._rollout_transitions)
            model.logger.record(
                "constrained_rl/environment_reward_mean",
                self._rollout_environment_reward / steps,
            )
            model.logger.record("constrained_rl/penalty_sum", self._rollout_penalty)
            model.logger.record("constrained_rl/lambda", self.lagrange_multiplier)
            model.logger.record("constrained_rl/completed_episodes", len(self._completed_costs))
            if self._completed_costs:
                observed_cost = float(np.mean(self._completed_costs))
                self.lagrange_multiplier = float(
                    np.clip(
                        self.lagrange_multiplier
                        + self.dual_learning_rate * (observed_cost - self.episode_cost_budget),
                        0.0,
                        self.lambda_max,
                    )
                )
                self._dual_updates += 1
                model.logger.record("constrained_rl/mean_completed_episode_cost", observed_cost)
                model.logger.record("constrained_rl/dual_updates", self._dual_updates)
                self._completed_costs.clear()
            self._persist_state()
            self._rollout_environment_reward = 0.0
            self._rollout_penalty = 0.0
            self._rollout_transitions = 0
else:

    class LagrangianRiskCallback:  # type: ignore[no-redef]
        """Stub that rejects construction when stable-baselines3 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Raise ImportError, because the callback needs stable-baselines3.

            Args:
                *args: Positional callback configuration, ignored by this stub.
                **kwargs: Named callback configuration, ignored by this stub.

            Raises:
                ImportError: Always.
            """
            del args, kwargs
            raise ImportError("stable-baselines3 is required for LagrangianRiskCallback")
