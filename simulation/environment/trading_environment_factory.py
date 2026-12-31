"""Build simulation environments from resolved domain configuration."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from decisioning.observations import OBSERVATION_SCHEMA_REPEATED_PAYOUT
from market_data.loading.ticks import TickBook
from market_data.news.guard import news_guard_config
from simulation.environment.distribution_reward import DistributionReward
from simulation.environment.entries.execution import FuturesPendingOrderContext
from simulation.environment.env import TradingEnv
from simulation.environment.futures_execution import FuturesVerifiedOrderInput
from simulation.environment.po3_reward import PO3Reward
from trading.execution import (
    CostModel,
    FuturesExecutionProfile,
    min_sl_points_floor,
    validate_execution_asset_class,
)
from trading.policy import resolve_trading_policy
from trading.strategies import (
    BaselineStrategy,
    DistributionStrategy,
    PO3IFVGStrategy,
    TradingStrategy,
)


def strategy_risk_ranges(cfg: Any) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the risk-fraction and reward-to-risk ranges for ``TradingEnv``.

    Repeated payouts own the risk range ``(0, max_agent_risk_frac)`` and read ``rr_range`` from
    the strategy config (default ``[1.0, 5.0]``). Direction-only actions pin both ranges to the
    configured defaults. Strategy actions read both ranges from ``strategy.risk``. Otherwise the
    ranges are half to double the default risk fraction and half to 1.5 times the default ratio.

    Args:
        cfg: Resolved run configuration.

    Returns:
        ``((risk_frac_low, risk_frac_high), (rr_low, rr_high))``.
    """
    policy = resolve_trading_policy(cfg)
    if policy.repeated_payout:
        rr_block = (
            getattr(cfg, "strategy", {}).get("risk", {})
            if hasattr(getattr(cfg, "strategy", {}), "get")
            else {}
        )
        rr = list(rr_block.get("rr_range", [1.0, 5.0]))
        return (0.0, policy.max_agent_risk_frac), (float(rr[0]), float(rr[1]))
    if bool(cfg.env.get("direction_only_actions", False)):
        risk = float(cfg.risk.default_risk_frac)
        rr_ratio = float(cfg.risk.rr_ratio_default)
        return (risk, risk), (rr_ratio, rr_ratio)
    if bool(cfg.env.get("strategy_actions", False)):
        risk_cfg = getattr(cfg, "strategy", None)
        risk_block = risk_cfg.get("risk", {}) if risk_cfg is not None else {}
        rfr = list(risk_block.get("risk_frac_range", [0.005, 0.01]))
        rr = list(risk_block.get("rr_range", [1.0, 5.0]))
        return (float(rfr[0]), float(rfr[1])), (float(rr[0]), float(rr[1]))
    return (
        (cfg.risk.default_risk_frac * 0.5, cfg.risk.default_risk_frac * 2.0),
        (cfg.risk.rr_ratio_default * 0.5, cfg.risk.rr_ratio_default * 1.5),
    )


def max_loss_per_trade(cfg: Any) -> float:
    """Return the static per-trade sizing ceiling in account currency.

    Percentages of current equity are enforced at runtime, not here.

    Args:
        cfg: Resolved run configuration.
        futures_execution_profile: Validated futures account and fill profile, when configured.

    Returns:
        ``operating_balance * max_agent_risk_frac`` for repeated payouts; otherwise the smaller of
        ``ftmo.risk_per_trade_limit`` and ``ftmo.risk_sizing_limit_usd``.
    """
    policy = resolve_trading_policy(cfg)
    if policy.repeated_payout:
        return policy.operating_balance * policy.max_agent_risk_frac
    hard_limit = float(cfg.ftmo.risk_per_trade_limit)
    sizing_limit = float(cfg.ftmo.get("risk_sizing_limit_usd", hard_limit))
    return min(hard_limit, sizing_limit)


def guardrail_kwargs(cfg: Any) -> dict[str, Any]:
    """Resolve policy-specific hard and soft guardrail settings.

    Args:
        cfg: Resolved run configuration.

    Returns:
        Keyword arguments for the guardrail constructor.

    Raises:
        ValueError: If repeated payouts are active and the maximum-loss percentage is missing.
    """
    policy = resolve_trading_policy(cfg)
    if policy.repeated_payout:
        if policy.max_loss_limit_initial_pct is None:
            raise ValueError("maximum-loss percentage is required for repeated payouts")
        return {
            "max_room_risk_frac": float(cfg.ftmo.get("max_room_risk_frac", 0.0)),
            "max_drawdown_mode": str(cfg.ftmo.get("max_drawdown_mode", "static")),
            "risk_per_trade_limit": policy.operating_balance * policy.max_agent_risk_frac,
            "trailing_dd_limit": 0.0,
            "soft_trailing_dd_limit": 0.0,
            "limit_value_mode": "percent_equity",
            "risk_per_trade_limit_pct": policy.max_agent_risk_frac,
            "daily_loss_limit_pct": policy.daily_loss_limit_pct,
            "soft_daily_loss_limit_pct": 0.0,
            "max_loss_limit_initial_pct": float(policy.max_loss_limit_initial_pct),
            "soft_max_loss_limit_initial_pct": 0.0,
        }
    return {
        "max_room_risk_frac": float(cfg.ftmo.get("max_room_risk_frac", 0.0)),
        "max_drawdown_mode": str(cfg.ftmo.get("max_drawdown_mode", "static")),
        "limit_value_mode": str(cfg.ftmo.get("limit_value_mode", "fixed_usd")),
        "risk_per_trade_limit": float(cfg.ftmo.risk_per_trade_limit),
        "trailing_dd_limit": float(cfg.ftmo.get("trailing_dd_limit", 0.0)),
        "soft_trailing_dd_limit": float(cfg.ftmo.get("soft_trailing_dd_limit", 0.0)),
        "risk_per_trade_limit_pct": float(cfg.ftmo.get("risk_per_trade_limit_pct", 0.01)),
        "daily_loss_limit_pct": float(cfg.ftmo.get("daily_loss_limit_pct", 0.05)),
        "soft_daily_loss_limit_pct": float(cfg.ftmo.get("soft_daily_loss_limit_pct", 0.05)),
        "max_loss_limit_initial_pct": float(cfg.ftmo.get("max_loss_limit_initial_pct", 0.10)),
        "soft_max_loss_limit_initial_pct": float(
            cfg.ftmo.get("soft_max_loss_limit_initial_pct", 0.10)
        ),
    }


def eval_guardrail_kwargs(cfg: Any) -> dict[str, float]:
    """Resolve percentage-based daily and maximum-loss rules for evaluation.

    Trailing-drawdown limits are disabled for evaluation.

    Args:
        cfg: Resolved run configuration.

    Returns:
        Guardrail keyword arguments with both trailing-drawdown limits set to ``0.0``.
    """
    kwargs = guardrail_kwargs(cfg)
    kwargs["trailing_dd_limit"] = 0.0
    kwargs["soft_trailing_dd_limit"] = 0.0
    return kwargs


def max_episode_steps(cfg: Any) -> int | None:
    """Parse ``env.max_episode_steps``.

    Args:
        cfg: Resolved run configuration.

    Returns:
        The step cap, or ``None`` (full-split episode) for a missing value, YAML ``null`` or an
        empty, ``null`` or ``none`` string.
    """
    raw = cfg.env.get("max_episode_steps", None)
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() in ("", "null", "none"):
        return None
    return int(raw)


def reset_start_mode(cfg: Any, *, episodic: bool) -> str:
    """Resolve ``env.reset_start_mode`` for one environment build.

    Random session starts apply only to episodic (risk-terminated training) envs.
    Non-episodic builds, which include every evaluation replay, always start at the first bar.

    Args:
        cfg: Run configuration, as a mapping or OmegaConf node with an ``env`` block.
        episodic: Whether the env being built terminates episodes on account failure.

    Returns:
        ``"first_bar"`` or ``"random_session"``.
    """
    env_cfg = cfg.get("env") or {}
    configured = str(env_cfg.get("reset_start_mode") or "first_bar")
    return configured if episodic else "first_bar"


def strategy_from_cfg(cfg: Any) -> tuple[Any, Any, float]:
    """Build ``(strategy, strategy_reward, strategy_weight)`` from the merged config.

    The baseline keeps the no-op strategy and no alignment reward unless ``env.strategy_actions``
    is explicitly enabled by a variant config. An unknown strategy name falls back to the
    baseline with zero weight. The strategy receives the structural minimum reward-to-risk
    (first ``rr_range`` value, when structural exits are on) and the setup stop ATR bounds.

    Args:
        cfg: Resolved run configuration.

    Returns:
        The strategy, its optional alignment reward, and the reward weight.

    Raises:
        ValueError: If the previous-session premium/discount gate is on while its feature is off.
    """
    strat_cfg = getattr(cfg, "strategy", None)
    if strat_cfg is None or not bool(cfg.env.get("strategy_actions", False)):
        return BaselineStrategy(), None, 0.0

    name = str(strat_cfg.get("name", "baseline"))
    manipulation_filter = str(strat_cfg.get("manipulation_filter", "against"))
    enforce_gate = bool(strat_cfg.get("entry", {}).get("enforce_gate", False))
    reward_cfg = strat_cfg.get("reward", {})
    weight = float(reward_cfg.get("strategy_weight", 0.0)) if reward_cfg else 0.0

    reward: PO3Reward | DistributionReward | None = None
    strategy: TradingStrategy
    if name == "po3_ifvg":
        ifvg_cfg = strat_cfg.get("ifvg", {}) or {}
        strategy = PO3IFVGStrategy(
            enforce_gate=enforce_gate,
            require_price_retest=bool(ifvg_cfg.get("require_price_retest", True)),
            entry_mode=str(strat_cfg.get("entry", {}).get("mode", "legacy")),
            candidate_max_age_bars=int(cfg.env.get("candidate_max_age_bars", 5)),
            variant_id=str(strat_cfg.get("variant_id", "po3_ifvg_legacy")),
        )
        strategy.manipulation_filter = manipulation_filter
        reward = PO3Reward(
            entry_bonus=float(reward_cfg.get("entry_bonus", 0.01)),
            manipulation_penalty=float(reward_cfg.get("manipulation_penalty", 0.02)),
            invalid_ifvg_penalty=float(reward_cfg.get("invalid_ifvg_penalty", 0.01)),
            distribution_bonus=float(reward_cfg.get("distribution_bonus", 0.005)),
            sweep_penalty=float(reward_cfg.get("sweep_penalty", 0.02)),
        )
    elif name == "distribution":
        previous_session_pd_gate = bool(
            strat_cfg.get("entry", {}).get("previous_session_pd_gate", False)
        )
        if previous_session_pd_gate and not bool(
            cfg.features.get("include_previous_session_pd", False)
        ):
            raise ValueError(
                "strategy.entry.previous_session_pd_gate requires "
                "features.include_previous_session_pd=true"
            )
        strategy = DistributionStrategy(
            enforce_gate=enforce_gate,
            entry_mode=str(strat_cfg.get("entry", {}).get("mode", "legacy")),
            candidate_max_age_bars=int(cfg.env.get("candidate_max_age_bars", 5)),
            previous_session_pd_gate=previous_session_pd_gate,
            variant_id=str(strat_cfg.get("variant_id", "distribution_legacy")),
        )
        strategy.manipulation_filter = manipulation_filter
        reward_cfg = strat_cfg.get("reward", {}) or {}
        reward = DistributionReward(
            entry_bonus=float(reward_cfg.get("entry_bonus", 0.01)),
            sweep_penalty=float(reward_cfg.get("sweep_penalty", 0.02)),
            distribution_bonus=float(reward_cfg.get("distribution_bonus", 0.005)),
        )
    else:
        strategy = BaselineStrategy()
        reward = None
        weight = 0.0
    risk_cfg = strat_cfg.get("risk", {}) or {}
    if bool(risk_cfg.get("structural_exits", False)):
        strategy.min_reward_risk = float(risk_cfg["rr_range"][0])
    strategy.min_stop_setup_atr_mult = float(risk_cfg.get("min_stop_setup_atr_mult", 0.0))
    strategy.max_stop_setup_atr_mult = float(risk_cfg.get("max_stop_setup_atr_mult", 0.0))
    return strategy, reward, weight


def build_eval_common(
    cfg: Any,
    args: Any | None = None,
    env_vae: Any | None = None,
    pre_ny_by_date: dict[Any, Any] | None = None,
    arch: str | None = None,
    tick_fill_slippage_points: float | None = None,
) -> tuple[dict[str, Any], Any, Any, float, bool]:
    """Return the environment keyword arguments shared by the in-loop dashboard slice and the final eval.

    Args:
        cfg: Resolved run configuration.
        args: Parsed command-line arguments; ``algo``, ``reward``, ``use_vae`` and ``seed`` are read when given.
        env_vae: VAE passed to the environment when ``args.use_vae`` is set.
        pre_ny_by_date: Pre-NY inputs keyed by date.
        arch: Model architecture name, used to decide on multi-window observations.
        tick_fill_slippage_points: Market-fill slippage override; defaults to
            ``costs.slippage_points``. Explicit zero preserves a zero-slippage replay.

    Returns:
        ``(eval_common, strategy, strategy_reward, strategy_weight, strategy_actions)``.
    """
    asset_class = validate_execution_asset_class(str(cfg.data.get("asset_class", "non_futures")))
    strategy, strategy_reward, strategy_weight = strategy_from_cfg(cfg)
    strategy_actions = bool(cfg.env.get("strategy_actions", False))
    sl_buffer_pts = float(cfg.env.get("sl_buffer_pts", 0.0))
    risk_frac_range, rr_ratio_range = strategy_risk_ranges(cfg)
    policy = resolve_trading_policy(cfg)
    resolved_cost_model = cost_model(cfg)
    resolved_market_slippage = (
        resolved_cost_model.slippage_points
        if tick_fill_slippage_points is None
        else float(tick_fill_slippage_points)
    )
    use_mtf, mtf_windows = mtf_settings(cfg, arch)
    observation_schema_version = (
        OBSERVATION_SCHEMA_REPEATED_PAYOUT
        if policy.repeated_payout
        else str(cfg.env.get("observation_schema_version", "account-state-v1"))
    )
    eval_common = {
        "obs_window": cfg.env.obs_window,
        "initial_balance": cfg.account.initial_balance,
        "cost_model": resolved_cost_model,
        "asset_class": asset_class,
        "guardrail_kwargs": eval_guardrail_kwargs(cfg),
        "risk_frac_range": risk_frac_range,
        "rr_ratio_range": rr_ratio_range,
        "sl_mode": str(cfg.risk.get("sl_mode", "fixed")),
        "tp_mode": str(cfg.risk.get("tp_mode", "fixed")),
        "tp_reference": str(cfg.risk.get("tp_reference", "structural")),
        "swing_buffer_pts": cfg.risk.swing_buffer_pts,
        "contract_size": cfg.account.contract_size,
        "min_lot": float(cfg.risk.min_lot),
        "max_lot": float(cfg.risk.max_lot),
        "lot_step": float(cfg.risk.get("lot_step", 0.01)),
        "max_loss_per_trade_usd": max_loss_per_trade(cfg),
        "dsr_eta": cfg.env.reward_dsr_eta,
        "continuous_actions": (args.algo == "sac") if args is not None else False,
        "use_sweep_reward": (args.reward == "sweep") if args is not None else False,
        "block_overnight": bool(cfg.env.get("block_overnight", True)),
        "eod_risk": dict(cfg.env.get("eod_risk", {})),
        "use_vae": getattr(args, "use_vae", False) if args is not None else False,
        "vae": env_vae,
        "strategy": strategy,
        "strategy_actions": strategy_actions,
        "direction_only_actions": bool(cfg.env.get("direction_only_actions", False)),
        "direction_only_stop_atr_mult": float(cfg.env.get("direction_only_stop_atr_mult", 1.0)),
        "trade_setup_actions": bool(cfg.env.get("trade_setup_actions", False)),
        "trade_setup_candidate_timeframes": tuple(
            cfg.env.get(
                "trade_setup_candidate_timeframes",
                ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"),
            )
        ),
        "trade_pattern_filter": bool(cfg.env.get("trade_pattern_filter", False)),
        "allowed_trade_patterns": tuple(cfg.env.get("allowed_trade_patterns", ()) or ()),
        "completed_htf_history_enabled": bool(cfg.env.get("completed_htf_history_enabled", True)),
        "candidate_geometry_actions": bool(cfg.env.get("candidate_geometry_actions", False)),
        "agent_entry_execution": bool(cfg.env.get("agent_entry_execution", False)),
        "entry_state_machine": bool(cfg.env.get("entry_state_machine", False)),
        "candidate_max_age_bars": int(cfg.env.get("candidate_max_age_bars", 5)),
        "arm_requires_retest": bool(cfg.env.get("arm_requires_retest", False)),
        "entry_state_observation": bool(cfg.env.get("entry_state_observation", True)),
        "strict_research_eligibility": bool(cfg.env.get("strict_research_eligibility", False)),
        "strategy_reward": strategy_reward,
        "strategy_weight": strategy_weight,
        "sl_buffer_pts": sl_buffer_pts,
        "pre_ny_by_date": pre_ny_by_date,
        "min_sl_atr_mult": float(cfg.risk.get("min_sl_atr_mult", 0.5)),
        "min_sl_points": configured_min_sl_points(cfg),
        "max_entries_per_session": int(cfg.env.get("max_entries_per_session", 0)),
        "open_manipulation_bars": int(cfg.env.get("open_manipulation_bars", 10)),
        "entry_cooldown_bars": int(cfg.env.get("entry_cooldown_bars", 0)),
        "entry_budget_observation": bool(cfg.env.get("entry_budget_observation", False)),
        "reward_mode": str(cfg.env.get("reward_mode", "dsr")),
        "equity_log_growth_scale": float(cfg.env.get("equity_log_growth_scale", 100.0)),
        "equity_log_growth_peak_dd_weight": float(
            cfg.env.get("equity_log_growth_peak_dd_weight", 0.5)
        ),
        "equity_log_growth_daily_dd_weight": float(
            cfg.env.get("equity_log_growth_daily_dd_weight", 1.0)
        ),
        "equity_log_growth_daily_room_weight": float(
            cfg.env.get("equity_log_growth_daily_room_weight", 0.0)
        ),
        "equity_log_growth_max_loss_room_weight": float(
            cfg.env.get("equity_log_growth_max_loss_room_weight", 0.0)
        ),
        "equity_log_growth_daily_room_start": float(
            cfg.env.get("equity_log_growth_daily_room_start", 0.5)
        ),
        "equity_log_growth_daily_room_end": float(
            cfg.env.get("equity_log_growth_daily_room_end", 0.8)
        ),
        "equity_log_growth_max_loss_room_start": float(
            cfg.env.get("equity_log_growth_max_loss_room_start", 0.5)
        ),
        "equity_log_growth_max_loss_room_end": float(
            cfg.env.get("equity_log_growth_max_loss_room_end", 0.8)
        ),
        "equity_log_growth_entry_friction_weight": float(
            cfg.env.get("equity_log_growth_entry_friction_weight", 0.0)
        ),
        "equity_log_growth_entry_friction_free": int(
            cfg.env.get("equity_log_growth_entry_friction_free", 2)
        ),
        "equity_log_growth_realized_r_weight": float(
            cfg.env.get("equity_log_growth_realized_r_weight", 0.0)
        ),
        "equity_log_growth_breach_penalty": float(
            cfg.env.get("equity_log_growth_breach_penalty", -10.0)
        ),
        "fixed_risk_usd": float(cfg.env.get("fixed_risk_usd", 0.0)),
        "risk_band_max_usd": float(cfg.env.get("risk_band_max_usd", 0.0)),
        "risk_band_hold_below_usd": float(cfg.env.get("risk_band_hold_below_usd", 0.0)),
        "risk_mode": str(cfg.env.get("risk_mode", "dynamic")),
        "observation_schema_version": observation_schema_version,
        "observation_age_scale_bars": float(cfg.env.get("observation_age_scale_bars", 60.0)),
        "reachable_r_validity_mask": bool(cfg.env.get("reachable_r_validity_mask", False)),
        "feature_validity_channels": bool(cfg.env.get("feature_validity_channels", False)),
        "entry_intensity_threshold": float(cfg.env.get("entry_intensity_threshold", 0.0)),
        "peak_trailing_dd_limit": float(cfg.env.get("peak_trailing_dd_limit", 0.0)),
        "agent_direction_control": bool(cfg.env.get("agent_direction_control", False)),
        "direction_override_threshold": float(cfg.env.get("direction_override_threshold", 0.0)),
        "fill_delay_ms": fill_delay_ms(cfg),
        "randomized_fill_latency_ms": randomized_fill_latency_ms(cfg),
        "tick_fill_slippage_points": float(resolved_market_slippage),
        "tick_execution_required": tick_execution_required(cfg),
        "max_tick_quote_wait_ms": max_tick_quote_wait_ms(cfg),
        "news_guard": news_guard_config(cfg.execution.get("news_spike_guard")),
        "server_side_protective_orders": bool(
            cfg.execution.get("server_side_protective_orders", False)
        ),
        "execution_seed": (
            int(args.seed) if args is not None and getattr(args, "seed", None) is not None else None
        ),
        "allow_multi_tp": bool(cfg.env.get("allow_multi_tp", False)),
        "allow_simplex": bool(cfg.env.get("allow_simplex", True)),
        "allow_ema_exit": bool(cfg.env.get("allow_ema_exit", True)),
        "ema_runner_fraction": float(cfg.env.get("ema_runner_fraction", 0.0)),
        "allow_agent_tp_mode": bool(cfg.env.get("allow_agent_tp_mode", False)),
        "allow_agent_sl_mode": bool(cfg.env.get("allow_agent_sl_mode", True)),
        "sl_mode_defer_threshold": float(cfg.env.get("sl_mode_defer_threshold", 0.1)),
        "tp_mode_defer_threshold": float(cfg.env.get("tp_mode_defer_threshold", 0.1)),
        "tp_breakeven_alpha": float(cfg.env.get("tp_breakeven_alpha", 0.5)),
        "risk_floor": float(cfg.env.get("risk_floor", 0.0005)),
        "mtf": use_mtf,
        "mtf_windows": mtf_windows,
        "regime_observation": regime_observation_enabled(cfg),
        "target_timeframes": tuple(
            str(tf) for tf in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"])
        ),
        "scheduled_session_closes": scheduled_session_closes(cfg),
        "session_start": str(cfg.session.get("start", "08:30")),
        "session_end": str(cfg.session.get("end", "15:00")),
        "session_timezone": str(cfg.session.get("tz", "America/Chicago")),
        "source_clock_model": str(cfg.data.get("timestamp_clock", "native")),
        "trading_policy": policy.to_dict(),
        "fill_latency_bars": fill_latency_bars(cfg),
        "limit_order_max_offset_atr": float(cfg.execution.get("limit_order_max_offset_atr", 1.0)),
        "limit_order_max_ttl_bars": int(cfg.execution.get("limit_order_max_ttl_bars", 60)),
        "limit_order_require_trade_through": bool(
            cfg.execution.get("limit_order_require_trade_through", False)
        ),
    }
    return eval_common, strategy, strategy_reward, strategy_weight, strategy_actions


def fill_delay_ms(cfg: Any) -> int:
    """Return the milliseconds between the crossing tick and the SL/TP fill.

    Args:
        cfg: Resolved run configuration.

    Returns:
        ``execution.fill_delay_ms``; ``0`` when the section is absent or unreadable.
    """
    execution = cfg.get("execution") if hasattr(cfg, "get") else None
    if execution is None:
        return 0
    try:
        return int(execution.get("fill_delay_ms", 0))
    except Exception:
        return 0


def fill_latency_bars(cfg: Any) -> int:
    """Return the whole M1 bars added after the existing next-bar entry fill.

    Args:
        cfg: Resolved run configuration.

    Returns:
        A non-negative whole-bar entry latency; ``0`` when the section is absent.

    Raises:
        ValueError: If the value is boolean, not an integer, or negative.
    """
    execution = cfg.get("execution") if hasattr(cfg, "get") else None
    if execution is None:
        return 0
    value = execution.get("fill_latency_bars", 0)
    if isinstance(value, bool):
        raise ValueError("execution.fill_latency_bars must be a non-negative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("execution.fill_latency_bars must be a non-negative integer") from exc
    if parsed < 0 or parsed != value:
        raise ValueError("execution.fill_latency_bars must be a non-negative integer")
    return parsed


def randomized_fill_latency_ms(cfg: Any) -> float:
    """Return the maximum exclusive randomized tick latency; zero means immediate tick.

    Args:
        cfg: Resolved run configuration.

    Returns:
        ``execution.randomized_fill_latency_ms``; ``0.0`` when absent or unreadable.
    """
    execution = cfg.get("execution") if hasattr(cfg, "get") else None
    if execution is None:
        return 0.0
    try:
        return float(execution.get("randomized_fill_latency_ms", 0.0))
    except Exception:
        return 0.0


def tick_execution_required(cfg: Any) -> bool:
    """Return whether the effective config forbids candle-priced execution fills.

    Args:
        cfg: Resolved run configuration.

    Returns:
        ``costs.use_tick_execution``; ``False`` when absent.
    """
    costs = cfg.get("costs", {}) if hasattr(cfg, "get") else {}
    return bool(costs.get("use_tick_execution", False)) if hasattr(costs, "get") else False


def regime_observation_enabled(cfg: Any) -> bool:
    """Resolve the opt-in D1 branch and require its train-only source scaling.

    Args:
        cfg: Resolved run configuration.

    Returns:
        ``env.regime_observation``.

    Raises:
        ValueError: If the branch is enabled but ``features.normalize_d1_technical_on_source`` is off.
    """
    env_cfg = cfg.get("env", {}) if hasattr(cfg, "get") else {}
    enabled = bool(env_cfg.get("regime_observation", False)) if hasattr(env_cfg, "get") else False
    features_cfg = cfg.get("features", {}) if hasattr(cfg, "get") else {}
    source_normalized = (
        bool(features_cfg.get("normalize_d1_technical_on_source", False))
        if hasattr(features_cfg, "get")
        else False
    )
    if enabled and not source_normalized:
        raise ValueError(
            "env.regime_observation requires features.normalize_d1_technical_on_source=true"
        )
    return enabled


def max_tick_quote_wait_ms(cfg: Any) -> int:
    """Return the maximum permitted delay from sampled arrival to the next tick quote.

    Args:
        cfg: Resolved run configuration.

    Returns:
        ``execution.max_tick_quote_wait_ms`` in milliseconds; ``60000`` when absent or unreadable.
    """
    execution = cfg.get("execution") if hasattr(cfg, "get") else None
    if execution is None:
        return 60_000
    try:
        return int(execution.get("max_tick_quote_wait_ms", 60_000))
    except Exception:
        return 60_000


def mtf_settings(cfg: Any, arch: str | None) -> tuple[bool, dict[str, int]]:
    """Decide whether multi-window observations apply and resolve the window lengths.

    Args:
        cfg: Resolved run configuration.
        arch: Architecture name; read from ``agent.arch`` (default ``tcn``) when ``None``.

    Returns:
        ``(use_mtf, windows)``: whether the architecture consumes multi-window input, and the
        default higher-timeframe windows overridden by ``encoder.windows``.
    """
    from simulation.environment.observations.schema import DEFAULT_HTF_WINDOWS

    chosen = arch
    if chosen is None:
        agent = cfg.get("agent") if hasattr(cfg, "get") else None
        chosen = str(agent.get("arch", "tcn")) if agent is not None else "tcn"
    windows = dict(DEFAULT_HTF_WINDOWS)
    encoder = cfg.get("encoder") if hasattr(cfg, "get") else None
    raw = encoder.get("windows") if encoder is not None and hasattr(encoder, "get") else None
    if raw:
        for key, value in dict(raw).items():
            windows[str(key)] = int(value)
    mtf_architectures = {
        "mtf",
        "mtf_empty_stream_masked_v1",
        "mtf_reasoning",
        "mtf_shared_tcn_reasoning",
        "mtf_m1_tcn_htf_lite_reasoning",
        "mtf_m1_tcn_htf_snapshot_reasoning",
    }
    return str(chosen) in mtf_architectures, windows


def scheduled_session_closes(cfg: Any) -> dict[str, str]:
    """Read the configured market-data session calendar.

    Args:
        cfg: Resolved run configuration.

    Returns:
        Scheduled close time of day by timeframe.
    """
    from market_data.transforms import scheduled_session_close_map

    return scheduled_session_close_map(cfg)


def cost_model(
    cfg: Any,
    *,
    futures_execution_profile: FuturesExecutionProfile | None = None,
) -> CostModel:
    """Build the broker ``CostModel`` from ``costs.*``.

    Spreads come from the primary-symbol key (``spread_us500`` for US500, otherwise
    ``spread_us100``); slippage is quoted in price points. Without this the environment would
    keep its default cost model and the configured slippage would never reach fills.

    Args:
        cfg: Resolved run configuration.
        futures_execution_profile: Validated futures account and fill profile, when configured.

    Returns:
        The cost model.
    """
    asset_class = (
        str(cfg.data.get("asset_class", "non_futures"))
        if hasattr(cfg, "data") and hasattr(cfg.data, "get")
        else "non_futures"
    )
    validate_execution_asset_class(asset_class, futures_execution_profile=futures_execution_profile)
    costs = cfg.get("costs", {}) if hasattr(cfg, "get") else {}
    if costs is None:
        costs = {}
    get = costs.get if hasattr(costs, "get") else lambda _k, _d=None: _d
    primary = str(cfg.data.primary) if hasattr(cfg, "data") else "US100.cash"
    spread_key = "spread_us500" if "US500" in primary else "spread_us100"
    return CostModel(
        spread_points=float(get(spread_key, 0.6)),
        slippage_points=float(get("slippage_points", 0.0)),
        commission_per_lot=float(get("commission_per_lot", 0.0)),
        point_value=float(get("point_value", 1.0)),
        point_size=float(get("point_size", 0.01)),
    )


def configured_min_sl_points(
    cfg: Any,
    *,
    futures_execution_profile: FuturesExecutionProfile | None = None,
) -> float:
    """Return the run's absolute minimum structural stop distance in price points.

    The cost model is built only when ``risk.min_sl_cost_mult`` is set.

    Args:
        cfg: Resolved project configuration.
        futures_execution_profile: Validated futures account and fill profile, when configured.

    Returns:
        ``risk.min_sl_points``, raised to the cost multiple when that is configured.
    """
    if not cfg.risk.get("min_sl_cost_mult"):
        return float(cfg.risk.get("min_sl_points", 0.0))
    return min_sl_points_floor(
        cfg.risk, cost_model(cfg, futures_execution_profile=futures_execution_profile)
    )


def make_env(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    cfg: Any,
    *,
    algo: str,
    reward: str,
    episodic: bool = True,
    use_vae: bool = False,
    vae: Any | None = None,
    pre_ny_by_date: dict[Any, Any] | None = None,
    obs_features_mmap: str | None = None,
    tickbook: TickBook | None = None,
    arch: str | None = None,
    futures_admission_provider: Callable[
        [FuturesPendingOrderContext],
        FuturesVerifiedOrderInput | None,
    ]
    | None = None,
    futures_execution_profile: FuturesExecutionProfile | None = None,
) -> TradingEnv:
    """Construct a configured trading environment and its feature/observation adapters.

    Args:
        bars: Market bars used by the simulation.
        features: Causal feature frame aligned with bars.
        cfg: Resolved run configuration.
        algo: Learning algorithm name used to select policy settings.
        reward: Reward implementation to construct.
        episodic: Whether episode boundaries reset account state.
        use_vae: Enable the configured VAE observation path.
        vae: Optional fitted VAE used by that path.
        pre_ny_by_date: Optional per-session pre-market context.
        obs_features_mmap: Optional memory-mapped observation feature file.
        tickbook: Optional tick-level execution data.
        arch: Optional encoder architecture identifier.
        futures_admission_provider: Optional per-entry source of exact order, account policy and
            verified futures identities. Required for futures admission.
        futures_execution_profile: Exact instrument, mapping, account and simulator fill profile.
            Required to construct a futures environment.

    Returns:
        Configured Gymnasium trading environment.
    """
    asset_class = validate_execution_asset_class(
        str(cfg.data.get("asset_class", "non_futures")),
        futures_execution_profile=futures_execution_profile,
    )
    continuous_actions = algo == "sac"
    use_sweep_reward = reward == "sweep"
    use_mtf, mtf_windows = mtf_settings(cfg, arch)
    strategy, strategy_reward, strategy_weight = strategy_from_cfg(cfg)
    risk_frac_range, rr_ratio_range = strategy_risk_ranges(cfg)
    policy = resolve_trading_policy(cfg)
    observation_schema_version = (
        OBSERVATION_SCHEMA_REPEATED_PAYOUT
        if policy.repeated_payout
        else str(cfg.env.get("observation_schema_version", "account-state-v1"))
    )
    configured_tickbook = (
        tickbook
        if (
            tick_execution_required(cfg)
            or randomized_fill_latency_ms(cfg) > 0.0
            or bool(cfg.env.get("agent_entry_execution", False))
        )
        else None
    )
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=cfg.env.obs_window,
        initial_balance=cfg.account.initial_balance,
        cost_model=cost_model(cfg, futures_execution_profile=futures_execution_profile),
        guardrail_kwargs=guardrail_kwargs(cfg),
        risk_frac_range=risk_frac_range,
        rr_ratio_range=rr_ratio_range,
        swing_buffer_pts=cfg.risk.swing_buffer_pts,
        sl_mode=str(cfg.risk.get("sl_mode", "fixed")),
        tp_mode=str(cfg.risk.get("tp_mode", "fixed")),
        tp_reference=str(cfg.risk.get("tp_reference", "structural")),
        contract_size=cfg.account.contract_size,
        max_loss_per_trade_usd=max_loss_per_trade(cfg),
        lot_step=float(cfg.risk.get("lot_step", 0.01)),
        reset_start_mode=reset_start_mode(cfg, episodic=episodic),
        dsr_eta=cfg.env.reward_dsr_eta,
        # The step cap bounds training episodes only; evaluation covers the whole split.
        max_episode_steps=max_episode_steps(cfg) if episodic else None,
        episodic=episodic,
        continuous_actions=continuous_actions,
        use_sweep_reward=use_sweep_reward,
        strategy=strategy,
        strategy_actions=bool(cfg.env.get("strategy_actions", False)),
        trade_setup_actions=bool(cfg.env.get("trade_setup_actions", False)),
        trade_setup_candidate_timeframes=tuple(
            cfg.env.get(
                "trade_setup_candidate_timeframes",
                ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"),
            )
        ),
        trade_pattern_filter=bool(cfg.env.get("trade_pattern_filter", False)),
        allowed_trade_patterns=tuple(cfg.env.get("allowed_trade_patterns", ()) or ()),
        completed_htf_history_enabled=bool(cfg.env.get("completed_htf_history_enabled", True)),
        candidate_geometry_actions=bool(cfg.env.get("candidate_geometry_actions", False)),
        native_candidate_observation=bool(cfg.env.get("native_candidate_observation", False)),
        agent_entry_execution=bool(cfg.env.get("agent_entry_execution", False)),
        entry_state_machine=bool(cfg.env.get("entry_state_machine", False)),
        candidate_max_age_bars=int(cfg.env.get("candidate_max_age_bars", 5)),
        arm_requires_retest=bool(cfg.env.get("arm_requires_retest", False)),
        entry_state_observation=bool(cfg.env.get("entry_state_observation", True)),
        observation_schema_version=observation_schema_version,
        observation_age_scale_bars=float(cfg.env.get("observation_age_scale_bars", 60.0)),
        reachable_r_validity_mask=bool(cfg.env.get("reachable_r_validity_mask", False)),
        feature_validity_channels=bool(cfg.env.get("feature_validity_channels", False)),
        observation_feature_allowlist=cfg.env.get("observation_feature_allowlist"),
        strict_research_eligibility=bool(cfg.env.get("strict_research_eligibility", False)),
        sl_buffer_pts=float(cfg.env.get("sl_buffer_pts", 0.0)),
        strategy_reward=strategy_reward,
        strategy_weight=strategy_weight,
        block_overnight=bool(cfg.env.get("block_overnight", True)),
        native_environment=bool(cfg.env.get("native_environment", False)),
        eod_risk=dict(cfg.env.get("eod_risk", {})),
        asset_class=asset_class,
        futures_admission_provider=futures_admission_provider,
        futures_execution_profile=futures_execution_profile,
        instrument_symbol=str(cfg.data.primary),
        min_sl_atr_mult=float(cfg.risk.get("min_sl_atr_mult", 0.5)),
        min_sl_points=configured_min_sl_points(
            cfg, futures_execution_profile=futures_execution_profile
        ),
        max_entries_per_session=int(cfg.env.get("max_entries_per_session", 0)),
        open_manipulation_bars=int(cfg.env.get("open_manipulation_bars", 10)),
        entry_cooldown_bars=int(cfg.env.get("entry_cooldown_bars", 0)),
        entry_budget_observation=bool(cfg.env.get("entry_budget_observation", False)),
        # Only training episodes may drop the cap; evaluation envs are not episodic.
        uncapped_session_fraction=(
            float(cfg.env.get("uncapped_session_fraction", 0.0)) if episodic else 0.0
        ),
        reward_mode=str(cfg.env.get("reward_mode", "dsr")),
        equity_log_growth_scale=float(cfg.env.get("equity_log_growth_scale", 100.0)),
        equity_log_growth_peak_dd_weight=float(
            cfg.env.get("equity_log_growth_peak_dd_weight", 0.5)
        ),
        equity_log_growth_daily_dd_weight=float(
            cfg.env.get("equity_log_growth_daily_dd_weight", 1.0)
        ),
        equity_log_growth_daily_room_weight=float(
            cfg.env.get("equity_log_growth_daily_room_weight", 0.0)
        ),
        equity_log_growth_max_loss_room_weight=float(
            cfg.env.get("equity_log_growth_max_loss_room_weight", 0.0)
        ),
        equity_log_growth_daily_room_start=float(
            cfg.env.get("equity_log_growth_daily_room_start", 0.5)
        ),
        equity_log_growth_daily_room_end=float(
            cfg.env.get("equity_log_growth_daily_room_end", 0.8)
        ),
        equity_log_growth_max_loss_room_start=float(
            cfg.env.get("equity_log_growth_max_loss_room_start", 0.5)
        ),
        equity_log_growth_max_loss_room_end=float(
            cfg.env.get("equity_log_growth_max_loss_room_end", 0.8)
        ),
        equity_log_growth_entry_friction_weight=float(
            cfg.env.get("equity_log_growth_entry_friction_weight", 0.0)
        ),
        equity_log_growth_entry_friction_free=int(
            cfg.env.get("equity_log_growth_entry_friction_free", 2)
        ),
        equity_log_growth_realized_r_weight=float(
            cfg.env.get("equity_log_growth_realized_r_weight", 0.0)
        ),
        equity_log_growth_breach_penalty=float(
            cfg.env.get("equity_log_growth_breach_penalty", -10.0)
        ),
        fixed_risk_usd=float(cfg.env.get("fixed_risk_usd", 0.0)),
        risk_band_max_usd=float(cfg.env.get("risk_band_max_usd", 0.0)),
        risk_band_hold_below_usd=float(cfg.env.get("risk_band_hold_below_usd", 0.0)),
        risk_mode=str(cfg.env.get("risk_mode", "dynamic")),
        entry_intensity_threshold=float(cfg.env.get("entry_intensity_threshold", 0.0)),
        peak_trailing_dd_limit=float(cfg.env.get("peak_trailing_dd_limit", 0.0)),
        agent_direction_control=bool(cfg.env.get("agent_direction_control", False)),
        direction_override_threshold=float(cfg.env.get("direction_override_threshold", 0.0)),
        direction_only_actions=bool(cfg.env.get("direction_only_actions", False)),
        direction_only_stop_atr_mult=float(cfg.env.get("direction_only_stop_atr_mult", 1.0)),
        allow_agent_sl_mode=bool(cfg.env.get("allow_agent_sl_mode", True)),
        sl_mode_defer_threshold=float(cfg.env.get("sl_mode_defer_threshold", 0.1)),
        allow_agent_tp_mode=bool(cfg.env.get("allow_agent_tp_mode", False)),
        tp_mode_defer_threshold=float(cfg.env.get("tp_mode_defer_threshold", 0.1)),
        allow_multi_tp=bool(cfg.env.get("allow_multi_tp", False)),
        allow_simplex=bool(cfg.env.get("allow_simplex", True)),
        allow_ema_exit=bool(cfg.env.get("allow_ema_exit", True)),
        ema_runner_fraction=float(cfg.env.get("ema_runner_fraction", 0.0)),
        tp_breakeven_alpha=float(cfg.env.get("tp_breakeven_alpha", 0.5)),
        risk_floor=float(cfg.env.get("risk_floor", 0.0005)),
        tickbook=configured_tickbook,
        tick_execution_required=tick_execution_required(cfg),
        fill_delay_ms=fill_delay_ms(cfg),
        randomized_fill_latency_ms=randomized_fill_latency_ms(cfg),
        max_tick_quote_wait_ms=max_tick_quote_wait_ms(cfg),
        news_guard=news_guard_config(cfg.execution.get("news_spike_guard")),
        server_side_protective_orders=bool(
            cfg.execution.get("server_side_protective_orders", False)
        ),
        tick_fill_slippage_points=cost_model(cfg).slippage_points,
        use_vae=use_vae,
        vae=vae,
        pre_ny_by_date=pre_ny_by_date,
        obs_features_mmap=obs_features_mmap,
        mtf=use_mtf,
        mtf_windows=mtf_windows,
        regime_observation=regime_observation_enabled(cfg),
        target_timeframes=tuple(
            str(tf) for tf in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"])
        ),
        scheduled_session_closes=scheduled_session_closes(cfg),
        session_start=str(cfg.session.get("start", "08:30")),
        session_end=str(cfg.session.get("end", "15:00")),
        session_timezone=str(cfg.session.get("tz", "America/Chicago")),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        trading_policy=policy.to_dict(),
        fill_latency_bars=fill_latency_bars(cfg),
        limit_order_max_offset_atr=float(cfg.execution.get("limit_order_max_offset_atr", 1.0)),
        limit_order_max_ttl_bars=int(cfg.execution.get("limit_order_max_ttl_bars", 60)),
        limit_order_require_trade_through=bool(
            cfg.execution.get("limit_order_require_trade_through", False)
        ),
    )
