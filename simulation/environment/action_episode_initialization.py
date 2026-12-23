"""Focused simulation initialization service."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from gymnasium import spaces

from decisioning.actions import (
    ActionSchema,
    DiscreteActionSchema,
    build_action_schema,
    build_direction_action_schema,
    build_discrete_trading_action_schema,
)
from decisioning.observations import requires_normalized_account_observation
from decisioning.trade_setup import (
    TradeSetupActionSchema,
    build_trade_setup_action_schema,
)

from .mixin_base import RuntimeMixinBase


class ActionEpisodeInitializationMixin(RuntimeMixinBase):
    """Initialize action schemas and episode-level transition contracts."""

    action_space: Any
    entry_rules_active: bool

    def _initialize_action_and_episode_contracts(
        self,
        continuous_actions: bool,
        max_risk_frac: float,
        use_vae: bool,
        vae: Any,
        pre_ny_by_date: dict[Any, np.ndarray[Any, Any]] | None,
        pre_ny_data: pd.DataFrame | None,
        fill_latency_bars: int,
        max_episode_steps: int | None,
        normalize_account: bool,
        agent_entry_execution: bool,
        limit_order_max_offset_atr: float,
        limit_order_max_ttl_bars: int,
        limit_order_require_trade_through: bool,
        direction_only_actions: bool,
    ) -> None:
        """Build the action schema and space and validate episode-level contracts.

        Selection order: direction-only actions, trade-setup actions, strategy actions, a
        single continuous coordinate in ``[-1, 1]`` (``-1`` max short, ``+1`` max long, ``0`` hold),
        then the 20-way discrete space (``0`` hold, ``1``-``9`` enter long, ``10``-``18`` enter short,
        ``19`` exit).

        Strategy actions are a Box in ``[-1, 1]`` with no free long/short dimension. PPO's
        unsquashed Gaussian mean sits near 0, and a ``[0, 1]`` box would clip the deterministic
        mean to 0 (always hold), so raw actions are mapped to the unit interval at decode as
        ``u = 0.5 * (clip(a, -1, 1) + 1)``. The default 5-D layout, where the strategy owns the
        side and exit mode is always the last dimension, is:

        - ``[0]`` entry intensity: hold only if the threshold is above 0 and ``u[0]`` is below it;
          with the default 0 threshold ``context_direction`` decides enter versus hold.
        - ``[1]`` stop distance ratio: 1.0 is at ``sl_reference``, below 1 tighter, above 1 wider
          (raw ``[-1, 1]`` mapped to ``[0, 2]``).
        - ``[2]`` ``risk_frac`` mapped into ``risk_frac_range``.
        - ``[3]`` target fraction among structural prices at least 1R away.
        - ``[4]`` exit mode: ``u >= 0.5`` is ``ema_21``, ``u < 0.5`` is structural.

        ``agent_direction_control=True`` prepends a signed direction conviction (``+1`` long to
        ``-1`` short; conviction within ``direction_override_threshold`` of neutral defers to
        ``strategy.context_direction``), giving 6-D. ``allow_agent_sl_mode=True`` inserts a stop-mode dimension before exit, giving
        ``[intensity, stop, risk, target, sl_mode, exit]`` (6-D) or
        ``[direction, intensity, stop, risk, target, sl_mode, exit]`` (7-D), so exit mode remains
        last.

        Args:
            continuous_actions: Use a single continuous coordinate when no other action mode applies.
            max_risk_frac: Maximum risk fraction; replaced by the policy's agent limit in
                repeated-payout mode.
            use_vae: Whether a VAE latent is appended to the observation.
            vae: Encoder whose parameters are frozen (``requires_grad`` disabled) when ``use_vae``.
            pre_ny_by_date: Per-date pre-NY input sequences for the VAE.
            pre_ny_data: Legacy row-aligned VAE inputs.
            fill_latency_bars: Whole-M1-bar delay for entry orders after the initial next-bar fill;
                ``0`` keeps the next-bar fill.
            max_episode_steps: Cap on episode length (truncation); ``None`` runs to data end.
            normalize_account: Rescale the account vector to be comparable with z-scored sequence features.
            agent_entry_execution: Whether the action schema includes market-versus-limit entry.
            limit_order_max_offset_atr: Maximum policy-selected limit distance in ATR units.
            limit_order_max_ttl_bars: Maximum lifetime of a policy-selected limit order in bars.
            limit_order_require_trade_through: Require quotes to trade through the limit to fill.
            direction_only_actions: Use the flat/long/short action contract.

        Raises:
            ValueError: If repeated-payout mode lacks a continuous risk coordinate, direction-only
                actions are combined with other modes, ``fill_latency_bars`` is not a non-negative
                integer, the observation schema requires ``normalize_account`` but it is false,
                ``use_vae`` lacks a VAE or pre-NY inputs, a limit-order setting is not finite
                positive (offset) or a positive integer (TTL), or ``agent_entry_execution`` is set
                without trade-setup actions.
        """
        self.continuous_actions = continuous_actions
        self.direction_only_actions = bool(direction_only_actions)
        # Session entry cap, open blackout and post-close cooldown apply to both the strategy
        # schema and the direction-only schema. ``self.strategy_actions`` was set earlier by
        # the strategy initialization; ``direction_only_actions`` arrives only here.
        self.entry_rules_active = bool(self.strategy_actions or self.direction_only_actions)
        self.max_risk_frac = (
            self.trading_policy.max_agent_risk_frac
            if self.repeated_payout_policy
            else max_risk_frac
        )
        if self.repeated_payout_policy and not (self.strategy_actions or self.continuous_actions):
            raise ValueError(
                "repeated-payout mode requires a continuous risk action coordinate "
                "(strategy_actions=true or continuous_actions=true)"
            )
        self.action_schema: ActionSchema | DiscreteActionSchema | TradeSetupActionSchema

        if self.direction_only_actions and (
            self.strategy_actions or self.trade_setup_actions or self.continuous_actions
        ):
            raise ValueError("direction_only_actions cannot be combined with other action modes")

        self.use_vae = use_vae
        self.vae = vae
        self.pre_ny_by_date: dict[Any, np.ndarray[Any, Any]] = (
            dict(pre_ny_by_date) if pre_ny_by_date is not None else {}
        )
        self.pre_ny_data = pre_ny_data  # legacy; prefer pre_ny_by_date
        # Entry-order decision-to-fill latency, expressed in whole M1 bars.
        # 0 = existing next-bar fill; 1 = one additional bar of delay.
        if isinstance(fill_latency_bars, bool):
            raise ValueError("fill_latency_bars must be a non-negative integer")
        try:
            latency_bars = int(fill_latency_bars)
        except (TypeError, ValueError) as exc:
            raise ValueError("fill_latency_bars must be a non-negative integer") from exc
        if latency_bars < 0 or latency_bars != fill_latency_bars:
            raise ValueError("fill_latency_bars must be a non-negative integer")
        self.fill_latency_bars = latency_bars

        # Hard cap on episode length. None → run to data end; int → truncate
        # at that step count (Gymnasium standard: truncated=True).
        self.max_episode_steps: int | None = (
            int(max_episode_steps) if max_episode_steps is not None else None
        )
        # Whether to rescale the account vector so its per-element magnitudes
        # are comparable with the z-scored seq features. See __init__ docstring.
        self.normalize_account = bool(normalize_account)
        if (
            requires_normalized_account_observation(self.observation_schema.version)
            and not self.normalize_account
        ):
            raise ValueError(f"{self.observation_schema.version} requires normalize_account=True")

        if use_vae:
            if vae is None:
                raise ValueError("vae must be provided when use_vae=True")
            if not self.pre_ny_by_date and pre_ny_data is None:
                raise ValueError(
                    "pre_ny_by_date (or legacy pre_ny_data) must be provided when use_vae=True"
                )
            for param in vae.parameters():
                param.requires_grad = False

        self.agent_entry_execution = bool(agent_entry_execution)
        self.limit_order_max_offset_atr = float(limit_order_max_offset_atr)
        if (
            not np.isfinite(self.limit_order_max_offset_atr)
            or self.limit_order_max_offset_atr <= 0.0
        ):
            raise ValueError("execution.limit_order_max_offset_atr must be finite and positive")
        if isinstance(limit_order_max_ttl_bars, bool):
            raise ValueError("execution.limit_order_max_ttl_bars must be a positive integer")
        try:
            ttl_bars = int(limit_order_max_ttl_bars)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "execution.limit_order_max_ttl_bars must be a positive integer"
            ) from exc
        if ttl_bars < 1 or ttl_bars != limit_order_max_ttl_bars:
            raise ValueError("execution.limit_order_max_ttl_bars must be a positive integer")
        self.limit_order_max_ttl_bars = ttl_bars
        self.limit_order_require_trade_through = bool(limit_order_require_trade_through)
        if self.agent_entry_execution and not self.trade_setup_actions:
            raise ValueError("env.agent_entry_execution requires env.trade_setup_actions=true")

        if self.direction_only_actions:
            self.action_schema = build_direction_action_schema()
            self.action_space = spaces.Discrete(self.action_schema.width)
        elif self.trade_setup_actions:
            self.action_schema = build_trade_setup_action_schema(
                has_sl_mode=self.allow_agent_sl_mode,
                has_tp_mode=self.allow_agent_tp_mode,
                has_multi_tp=self.allow_multi_tp,
                has_simplex=self.allow_multi_tp and self.allow_simplex,
                has_entry_execution=self.agent_entry_execution,
            )
            self.action_space = spaces.Box(
                low=np.full(self.action_schema.width, -1.0, dtype=np.float32),
                high=np.full(self.action_schema.width, 1.0, dtype=np.float32),
                dtype=np.float32,
            )
        elif self.strategy_actions:
            # PPO's unsquashed Gaussian mean sits near 0; a [0,1] box clipped the
            # deterministic mean to 0 (always hold). Raw actions in [-1, 1] are affine-mapped
            # to the unit interval at decode: u = 0.5 * (clip(a, -1, 1) + 1).
            self.action_schema = build_action_schema(
                has_direction=self.agent_direction_control,
                has_sl_mode=self.allow_agent_sl_mode,
                has_tp_mode=self.allow_agent_tp_mode,
                has_multi_tp=self.allow_multi_tp,
                has_simplex=self.allow_multi_tp and self.allow_simplex,
            )
            n_dims = self.action_schema.width
            self.action_space = spaces.Box(
                low=np.full(n_dims, -1.0, dtype=np.float32),
                high=np.full(n_dims, 1.0, dtype=np.float32),
                dtype=np.float32,
            )
        elif continuous_actions:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(20)
            self.action_schema = build_discrete_trading_action_schema(20)


__all__ = ["ActionEpisodeInitializationMixin"]
