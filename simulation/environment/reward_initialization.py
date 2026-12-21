"""Focused simulation initialization service."""

from __future__ import annotations

from typing import Any

from .mixin_base import RuntimeMixinBase
from .rewards import (
    DSRReward,
    EquityDeltaReward,
    EquityLogGrowthDrawdownReward,
    EquityLogGrowthReward,
    PnLReward,
    RMultipleReward,
    SurvivalReward,
)
from .sweep_reward import CompositeReward, SweepConfirmationReward


class RewardInitializationMixin(RuntimeMixinBase):
    """Initialize configured reward calculators and per-episode reward state."""

    def _initialize_reward_runtime(
        self,
        trader_actions: bool | None,
        strategy_actions: bool,
        use_sweep_reward: bool,
        strategy_reward: Any,
        dsr_eta: float,
        sweep_alpha: float,
        sweep_beta: float,
        sweep_hold_bars: int,
        dsr_weight: float,
        sweep_weight: float,
        strategy_weight: float,
        equity_log_growth_scale: float,
        equity_log_growth_peak_dd_weight: float,
        equity_log_growth_daily_dd_weight: float,
        equity_log_growth_daily_room_weight: float,
        equity_log_growth_max_loss_room_weight: float,
        equity_log_growth_daily_room_start: float,
        equity_log_growth_daily_room_end: float,
        equity_log_growth_max_loss_room_start: float,
        equity_log_growth_max_loss_room_end: float,
        equity_log_growth_entry_friction_weight: float,
        equity_log_growth_entry_friction_free: int,
        equity_log_growth_realized_r_weight: float,
        equity_log_growth_breach_penalty: float,
    ) -> bool:
        """Select and build the reward function for the configured ``reward_mode``.

        ``survival`` uses the survival reward and ignores portfolio and strategy shaping. The
        equity reward modes (``equity_delta_r``, ``equity_log_growth``,
        ``equity_log_growth_drawdown``) cannot be combined with sweep or strategy shaping.
        Sweep or strategy shaping builds a composite reward (with zero DSR and sweep weights in
        ``pnl`` mode); ``rr`` uses a plain R-multiple reward, ``pnl`` a PnL reward, and anything
        else DSR. All modes use a ``-10.0`` breach penalty except the drawdown reward, which takes
        ``equity_log_growth_breach_penalty``.

        Args:
            trader_actions: Overrides ``strategy_actions`` when not ``None``.
            strategy_actions: Whether the strategy action schema is active.
            use_sweep_reward: Add the sweep-confirmation reward.
            strategy_reward: Optional per-strategy alignment reward; ``None`` disables it.
            dsr_eta: Adaptation rate of the differential Sharpe estimates.
            sweep_alpha: Weight of the sweep confirmation score.
            sweep_beta: Weight of the sweep time-decay penalty.
            sweep_hold_bars: Bars a swept level must hold to count as confirmed.
            dsr_weight: Weight of the DSR term in the composite reward.
            sweep_weight: Weight of the sweep term in the composite reward.
            strategy_weight: Weight of the strategy alignment term.
            equity_log_growth_scale: Scale of the equity log-growth reward.
            equity_log_growth_peak_dd_weight: Penalty per peak drawdown percentage point.
            equity_log_growth_daily_dd_weight: Penalty per daily drawdown percentage point.
            equity_log_growth_daily_room_weight: Penalty weight for increases of the daily-loss room potential; zero disables it.
            equity_log_growth_max_loss_room_weight: Penalty weight for increases of the maximum-loss room potential; zero disables it.
            equity_log_growth_daily_room_start: Fraction of the daily-loss limit that may be used before the daily room penalty starts.
            equity_log_growth_daily_room_end: Fraction of the daily-loss limit at which the daily room potential reaches one.
            equity_log_growth_max_loss_room_start: Fraction of the maximum-loss limit that may be used before the max-loss room penalty starts.
            equity_log_growth_max_loss_room_end: Fraction of the maximum-loss limit at which the max-loss room potential reaches one.
            equity_log_growth_entry_friction_weight: Reward penalty per entry ordinal above the free entries within one session; zero disables entry friction.
            equity_log_growth_entry_friction_free: Number of entries per session that carry no entry friction.
            equity_log_growth_realized_r_weight: Nonnegative weight on the net R multiple realized on the step a trade closes; zero disables the term.
            equity_log_growth_breach_penalty: Negative penalty for a new hard risk event.

        Returns:
            The effective strategy-actions flag: ``trader_actions`` when given, else ``strategy_actions``.

        Raises:
            ValueError: If ``reward_mode='pnl'`` is combined with ``use_sweep_reward``, an equity
                reward mode is combined with sweep or strategy shaping, or ``equity_delta_r`` is used
                without fixed risk sizing and a positive ``fixed_risk_usd``.
        """
        _strategy_actions = (
            bool(trader_actions) if trader_actions is not None else bool(strategy_actions)
        )

        # CompositeReward zeroes both dsr and sweep weights in pnl mode, so sweep
        # inputs would drop the realized-PnL term entirely. Refuse the combination
        # instead of training on a signal that is only strategy shaping.
        if self.reward_mode == "pnl" and use_sweep_reward:
            raise ValueError(
                "reward_mode='pnl' is incompatible with use_sweep_reward=True: the "
                "composite reward would drop the PnL term. Use reward_mode='dsr' for "
                "sweep reward."
            )

        # Existing portfolio reward modes use the same finite breach penalty in
        # training and evaluation. Survival mode replaces it at the resolved
        # episode boundary with a binary path outcome.
        self.reward_fn: (
            DSRReward
            | CompositeReward
            | PnLReward
            | RMultipleReward
            | EquityDeltaReward
            | EquityLogGrowthDrawdownReward
            | EquityLogGrowthReward
            | SurvivalReward
        )
        breach_penalty = -10.0
        if self.reward_mode == "survival":
            # Survival is a path-feasibility objective. Do not initialize
            # portfolio or strategy shaping rewards that this mode must ignore.
            self.reward_fn = SurvivalReward()
            return _strategy_actions

        if self.reward_mode in (
            "equity_delta_r",
            "equity_log_growth",
            "equity_log_growth_drawdown",
        ) and (use_sweep_reward or strategy_reward is not None):
            raise ValueError(
                f"reward_mode={self.reward_mode!r} cannot be combined with sweep or "
                "strategy reward shaping"
            )
        if self.reward_mode == "equity_delta_r":
            if self.risk_mode != "fixed" or self.fixed_risk_usd <= 0.0:
                raise ValueError(
                    "reward_mode='equity_delta_r' requires risk_mode='fixed' and fixed_risk_usd > 0"
                )
            self.reward_fn = EquityDeltaReward(self.fixed_risk_usd, breach_penalty=breach_penalty)
            self.dsr_reward = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)
        elif self.reward_mode == "equity_log_growth":
            self.reward_fn = EquityLogGrowthReward(
                scale=equity_log_growth_scale, breach_penalty=breach_penalty
            )
            self.dsr_reward = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)
        elif self.reward_mode == "equity_log_growth_drawdown":
            self.reward_fn = EquityLogGrowthDrawdownReward(
                scale=equity_log_growth_scale,
                peak_drawdown_weight=equity_log_growth_peak_dd_weight,
                daily_drawdown_weight=equity_log_growth_daily_dd_weight,
                daily_room_weight=equity_log_growth_daily_room_weight,
                max_loss_room_weight=equity_log_growth_max_loss_room_weight,
                daily_room_start=equity_log_growth_daily_room_start,
                daily_room_end=equity_log_growth_daily_room_end,
                max_loss_room_start=equity_log_growth_max_loss_room_start,
                max_loss_room_end=equity_log_growth_max_loss_room_end,
                entry_friction_weight=equity_log_growth_entry_friction_weight,
                entry_friction_free=equity_log_growth_entry_friction_free,
                realized_r_weight=equity_log_growth_realized_r_weight,
                breach_penalty=equity_log_growth_breach_penalty,
            )
            self.dsr_reward = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)
        else:
            self.reward_fn = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)
        base_pnl = (
            PnLReward(soft_loss_frac=0.01, dsr_weight=0.0, breach_penalty=breach_penalty)
            if self.reward_mode in ("pnl", "rr")
            else None
        )
        if self.reward_mode in (
            "equity_delta_r",
            "equity_log_growth",
            "equity_log_growth_drawdown",
        ):
            pass
        elif (
            use_sweep_reward
            or (_strategy_actions and strategy_reward is not None)
            or (self.reward_mode == "pnl" and strategy_reward is not None)
        ):
            sweep_reward = SweepConfirmationReward(
                alpha=sweep_alpha, beta=sweep_beta, hold_bars=sweep_hold_bars
            )
            self.reward_fn = CompositeReward(
                sweep_reward=sweep_reward,
                dsr_weight=0.0 if self.reward_mode == "pnl" else dsr_weight,
                sweep_weight=0.0 if self.reward_mode == "pnl" else sweep_weight,
                strategy_reward=strategy_reward,
                strategy_weight=strategy_weight,
                base_reward=base_pnl,
            )
            self.dsr_reward = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)
        elif self.reward_mode == "rr":
            # R-multiple objective. Only a plain RMultipleReward: no sweep or
            # strategy shaping, so the agent is scored purely on cumulative R.
            self.reward_fn = RMultipleReward(breach_penalty=breach_penalty)
            self.dsr_reward = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)
        elif self.reward_mode == "pnl":
            self.reward_fn = PnLReward(
                soft_loss_frac=0.01, dsr_weight=0.0, breach_penalty=breach_penalty
            )
            self.dsr_reward = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)
        else:
            self.reward_fn = DSRReward(eta=dsr_eta, breach_penalty=breach_penalty)

        return _strategy_actions


__all__ = ["RewardInitializationMixin"]
