"""Lightweight constructor for a bundle-backed trading environment."""

from __future__ import annotations

from typing import Any

from omegaconf import OmegaConf

from decisioning.observations import OBSERVATION_SCHEMA_REPEATED_PAYOUT
from market_data.news.guard import news_guard_config
from trading.execution import CostModel, min_sl_points_floor, validate_execution_asset_class
from trading.policy import resolve_trading_policy_mapping
from trading.strategies import BaselineStrategy, DistributionStrategy, PO3IFVGStrategy

from .distribution_reward import DistributionReward
from .env import TradingEnv
from .native_feature_block import native_data_abi_enabled
from .po3_reward import PO3Reward
from .spec import EnvSpec
from .trading_environment_factory import reset_start_mode


def _block(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the named config section, or an empty dict when it is absent or not a mapping.

    Args:
        config: Config mapping.
        name: Section name.

    Returns:
        The section.
    """
    value = config.get(name, {})
    return value if isinstance(value, dict) else {}


def _strategy(config: dict[str, Any], strategy_actions: bool) -> tuple[Any, Any, float]:
    """Recreate the configured strategy and its optional shaping reward.

    Without strategy actions a baseline strategy is returned with no reward. Otherwise
    po3_ifvg and distribution build their strategy and alignment reward from the config;
    any other name falls back to the baseline. The strategy receives the minimum reward-to-risk
    (first rr_range value when structural exits are on) and the setup stop ATR bounds.

    Args:
        config: Resolved environment config.
        strategy_actions: Whether the agent selects strategy actions.

    Returns:
        (strategy, shaping_reward_or_None, strategy_weight).

    Raises:
        ValueError: If the previous-session premium/discount gate is on while the feature that
            supplies it is off.
    """
    if not strategy_actions:
        return BaselineStrategy(), None, 0.0
    values = _block(config, "strategy")
    reward_cfg = values.get("reward", {}) or {}
    entry_cfg = values.get("entry", {}) or {}
    name = str(values.get("name", "baseline"))
    risk_values = values.get("risk", {}) or {}
    min_reward_risk = (
        float(risk_values["rr_range"][0])
        if bool(risk_values.get("structural_exits", False))
        else None
    )
    setup_atr_mult = float(risk_values.get("min_stop_setup_atr_mult", 0.0))
    setup_atr_cap = float(risk_values.get("max_stop_setup_atr_mult", 0.0))
    gate = bool(entry_cfg.get("enforce_gate", False))
    manipulation = str(values.get("manipulation_filter", "against"))
    weight = float(reward_cfg.get("strategy_weight", 0.0))
    strategy: Any
    reward: Any
    if name == "po3_ifvg":
        ifvg = values.get("ifvg", {}) or {}
        env_values = _block(config, "env")
        strategy = PO3IFVGStrategy(
            enforce_gate=gate,
            require_price_retest=bool(ifvg.get("require_price_retest", True)),
            entry_mode=str(entry_cfg.get("mode", "legacy")),
            candidate_max_age_bars=int(env_values.get("candidate_max_age_bars", 5)),
            variant_id=str(values.get("variant_id", "po3_ifvg_legacy")),
        )
        strategy.manipulation_filter = manipulation
        reward = PO3Reward(
            entry_bonus=float(reward_cfg.get("entry_bonus", 0.01)),
            manipulation_penalty=float(reward_cfg.get("manipulation_penalty", 0.02)),
            invalid_ifvg_penalty=float(reward_cfg.get("invalid_ifvg_penalty", 0.01)),
            distribution_bonus=float(reward_cfg.get("distribution_bonus", 0.005)),
            sweep_penalty=float(reward_cfg.get("sweep_penalty", 0.02)),
        )
        strategy.min_reward_risk = min_reward_risk
        strategy.min_stop_setup_atr_mult = setup_atr_mult
        strategy.max_stop_setup_atr_mult = setup_atr_cap
        return strategy, reward, weight
    if name == "distribution":
        features = _block(config, "features")
        pd_gate = bool(entry_cfg.get("previous_session_pd_gate", False))
        if pd_gate and not bool(features.get("include_previous_session_pd", False)):
            raise ValueError(
                "strategy.entry.previous_session_pd_gate requires "
                "features.include_previous_session_pd=true"
            )
        strategy = DistributionStrategy(
            enforce_gate=gate,
            entry_mode=str(entry_cfg.get("mode", "legacy")),
            candidate_max_age_bars=int(_block(config, "env").get("candidate_max_age_bars", 5)),
            previous_session_pd_gate=pd_gate,
            variant_id=str(values.get("variant_id", "distribution_legacy")),
        )
        strategy.manipulation_filter = manipulation
        reward = DistributionReward(
            entry_bonus=float(reward_cfg.get("entry_bonus", 0.01)),
            sweep_penalty=float(reward_cfg.get("sweep_penalty", 0.02)),
            distribution_bonus=float(reward_cfg.get("distribution_bonus", 0.005)),
        )
        strategy.min_reward_risk = min_reward_risk
        strategy.min_stop_setup_atr_mult = setup_atr_mult
        strategy.max_stop_setup_atr_mult = setup_atr_cap
        return strategy, reward, weight
    strategy = BaselineStrategy()
    strategy.min_reward_risk = min_reward_risk
    strategy.min_stop_setup_atr_mult = setup_atr_mult
    strategy.max_stop_setup_atr_mult = setup_atr_cap
    return strategy, None, 0.0


def cost_model(config: dict[str, Any]) -> CostModel:
    """Build broker costs from the selected market and configured cost settings.

    Args:
        config: Resolved run configuration containing ``data`` and ``costs``.

    Returns:
        Cost assumptions for spread, slippage, commission, and point size.
    """
    asset_class = str(_block(config, "data").get("asset_class", "non_futures"))
    validate_execution_asset_class(asset_class)
    costs = _block(config, "costs")
    primary = str(_block(config, "data").get("primary", "US100.cash"))
    spread_key = "spread_us500" if "US500" in primary else "spread_us100"
    return CostModel(
        spread_points=float(costs.get(spread_key, 0.6)),
        slippage_points=float(costs.get("slippage_points", 0.0)),
        commission_per_lot=float(costs.get("commission_per_lot", 0.0)),
        point_value=float(costs.get("point_value", 1.0)),
        point_size=float(costs.get("point_size", 0.01)),
    )


def max_episode_steps(config: dict[str, Any]) -> int | None:
    """Read the optional episode-step limit from environment configuration.

    Args:
        config: Resolved run configuration containing an ``env`` block.

    Returns:
        A configured step limit, or ``None`` when the limit is unset.
    """
    value = _block(config, "env").get("max_episode_steps")
    if value is None or (isinstance(value, str) and value.strip().lower() in {"", "null", "none"}):
        return None
    return int(value)


def make_bundle_env(spec: EnvSpec) -> TradingEnv:
    """Open the bundle and reconstruct one environment using only small config values.

    Args:
        spec: Compact worker spec carrying the bundle directory and resolved config.

    Returns:
        The environment built from the shared bundle.

    Raises:
        ValueError: If the VAE is requested, the regime observation lacks the source-normalised
            D1 features, rr_range or risk_frac_range does not hold two values, or
            repeated payouts lack a maximum-loss percentage.
    """
    if spec.use_vae:
        raise ValueError(
            "bundle workers with VAE require the separately approved latent-table phase"
        )
    cfg = dict(spec.config)
    asset_class = validate_execution_asset_class(
        str(_block(cfg, "data").get("asset_class", "non_futures"))
    )
    env = _block(cfg, "env")
    features = _block(cfg, "features")
    risk = _block(cfg, "risk")
    account = _block(cfg, "account")
    strategy_actions = bool(env.get("strategy_actions", False))
    regime_observation = bool(env.get("regime_observation", False))
    if regime_observation and not bool(features.get("normalize_d1_technical_on_source", False)):
        raise ValueError(
            "env.regime_observation requires features.normalize_d1_technical_on_source=true"
        )
    policy = resolve_trading_policy_mapping(cfg)
    ftmo = _block(cfg, "ftmo")
    strategy, strategy_reward, strategy_weight = _strategy(cfg, strategy_actions)
    if bool(env.get("direction_only_actions", False)):
        default_risk = float(risk.get("default_risk_frac", 0.01))
        default_rr = float(risk.get("rr_ratio_default", 2.0))
        risk_frac_range = (default_risk, default_risk)
        rr_ratio_range = (default_rr, default_rr)
        hard_limit = float(ftmo.get("risk_per_trade_limit", 1000.0))
        sizing_limit = float(ftmo.get("risk_sizing_limit_usd", hard_limit))
        max_loss = min(hard_limit, sizing_limit)
    elif policy.repeated_payout:
        strategy_risk = _block(cfg, "strategy").get("risk", {}) or {}
        risk_frac_range = (0.0, policy.max_agent_risk_frac)
        rr_values = tuple(float(x) for x in strategy_risk.get("rr_range", [1.0, 5.0]))
        if len(rr_values) != 2:
            raise ValueError("strategy.risk.rr_range must contain two values")
        rr_ratio_range = (rr_values[0], rr_values[1])
        max_loss = policy.operating_balance * policy.max_agent_risk_frac
    elif strategy_actions:
        strategy_risk = _block(cfg, "strategy").get("risk", {}) or {}
        risk_frac_values = tuple(
            float(x) for x in strategy_risk.get("risk_frac_range", [0.005, 0.01])
        )
        if len(risk_frac_values) != 2:
            raise ValueError("strategy.risk.risk_frac_range must contain two values")
        risk_frac_range = (risk_frac_values[0], risk_frac_values[1])
        rr_values = tuple(float(x) for x in strategy_risk.get("rr_range", [1.0, 5.0]))
        if len(rr_values) != 2:
            raise ValueError("strategy.risk.rr_range must contain two values")
        rr_ratio_range = (rr_values[0], rr_values[1])
        hard_limit = float(ftmo.get("risk_per_trade_limit", 1000.0))
        sizing_limit = float(ftmo.get("risk_sizing_limit_usd", hard_limit))
        max_loss = min(hard_limit, sizing_limit)
    else:
        default_risk = float(risk.get("default_risk_frac", 0.01))
        default_rr = float(risk.get("rr_ratio_default", 2.0))
        risk_frac_range = (default_risk * 0.5, default_risk * 2.0)
        rr_ratio_range = (default_rr * 0.5, default_rr * 1.5)
        hard_limit = float(ftmo.get("risk_per_trade_limit", 1000.0))
        sizing_limit = float(ftmo.get("risk_sizing_limit_usd", hard_limit))
        max_loss = min(hard_limit, sizing_limit)
    guardrail_kwargs: dict[str, Any] = {
        "max_drawdown_mode": str(ftmo.get("max_drawdown_mode", "static")),
        "limit_value_mode": str(ftmo.get("limit_value_mode", "fixed_usd")),
        "risk_per_trade_limit": float(ftmo.get("risk_per_trade_limit", 1000.0)),
        "trailing_dd_limit": float(ftmo.get("trailing_dd_limit", 0.0)),
        "soft_trailing_dd_limit": float(ftmo.get("soft_trailing_dd_limit", 0.0)),
        "risk_per_trade_limit_pct": float(ftmo.get("risk_per_trade_limit_pct", 0.01)),
        "daily_loss_limit_pct": float(ftmo.get("daily_loss_limit_pct", 0.05)),
        "soft_daily_loss_limit_pct": float(ftmo.get("soft_daily_loss_limit_pct", 0.05)),
        "max_loss_limit_initial_pct": float(ftmo.get("max_loss_limit_initial_pct", 0.10)),
        "soft_max_loss_limit_initial_pct": float(ftmo.get("soft_max_loss_limit_initial_pct", 0.10)),
    }
    if policy.repeated_payout:
        if policy.max_loss_limit_initial_pct is None:
            raise ValueError("maximum-loss percentage is required for repeated payouts")
        guardrail_kwargs.update(
            risk_per_trade_limit=policy.operating_balance * policy.max_agent_risk_frac,
            trailing_dd_limit=0.0,
            soft_trailing_dd_limit=0.0,
            limit_value_mode="percent_equity",
            risk_per_trade_limit_pct=policy.max_agent_risk_frac,
            daily_loss_limit_pct=policy.daily_loss_limit_pct,
            soft_daily_loss_limit_pct=0.0,
            max_loss_limit_initial_pct=float(policy.max_loss_limit_initial_pct),
            soft_max_loss_limit_initial_pct=0.0,
        )
    if spec.evaluation:
        # Match train_rl.eval_guardrail_kwargs: evaluation reports apply the
        # daily and initial-equity loss gates, while trailing drawdown remains
        # a training kill switch only.
        guardrail_kwargs["trailing_dd_limit"] = 0.0
        guardrail_kwargs["soft_trailing_dd_limit"] = 0.0
    encoder = _block(cfg, "encoder")
    windows = {str(key): int(value) for key, value in (encoder.get("windows", {}) or {}).items()}
    costs = _block(cfg, "costs")
    execution = _block(cfg, "execution")
    from market_data.transforms import scheduled_session_close_map

    session = _block(cfg, "session")
    data = _block(cfg, "data")
    return TradingEnv.from_bundle(
        spec.bundle_dir,
        native_data_abi=native_data_abi_enabled(cfg),
        obs_window=int(env.get("obs_window", 60)),
        initial_balance=float(account.get("initial_balance", 100_000.0)),
        cost_model=cost_model(cfg),
        asset_class=asset_class,
        guardrail_kwargs=guardrail_kwargs,
        risk_frac_range=risk_frac_range,
        rr_ratio_range=rr_ratio_range,
        swing_buffer_pts=float(risk.get("swing_buffer_pts", 1.0)),
        sl_mode=str(risk.get("sl_mode", "fixed")),
        tp_mode=str(risk.get("tp_mode", "fixed")),
        tp_reference=str(risk.get("tp_reference", "structural")),
        contract_size=float(account.get("contract_size", 1.0)),
        max_loss_per_trade_usd=max_loss,
        lot_step=float(risk.get("lot_step", 0.01)),
        dsr_eta=float(env.get("reward_dsr_eta", 0.01)),
        # The step cap bounds training episodes only; evaluation covers the whole split.
        max_episode_steps=max_episode_steps(cfg) if spec.episodic else None,
        episodic=spec.episodic,
        reset_start_mode=reset_start_mode(
            cfg, episodic=spec.episodic and (not spec.evaluation or spec.sampled_starts)
        ),
        continuous_actions=spec.algo == "sac",
        use_sweep_reward=spec.reward == "sweep",
        strategy=strategy,
        strategy_actions=strategy_actions,
        trade_setup_actions=bool(env.get("trade_setup_actions", False)),
        trade_setup_candidate_timeframes=tuple(
            env.get(
                "trade_setup_candidate_timeframes",
                ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"),
            )
        ),
        trade_pattern_filter=bool(env.get("trade_pattern_filter", False)),
        allowed_trade_patterns=tuple(env.get("allowed_trade_patterns", ()) or ()),
        completed_htf_history_enabled=bool(env.get("completed_htf_history_enabled", True)),
        candidate_geometry_actions=bool(env.get("candidate_geometry_actions", False)),
        native_candidate_observation=bool(env.get("native_candidate_observation", False)),
        agent_entry_execution=bool(env.get("agent_entry_execution", False)),
        entry_state_machine=bool(env.get("entry_state_machine", False)),
        candidate_max_age_bars=int(env.get("candidate_max_age_bars", 5)),
        arm_requires_retest=bool(env.get("arm_requires_retest", False)),
        entry_state_observation=bool(env.get("entry_state_observation", True)),
        observation_schema_version=(
            OBSERVATION_SCHEMA_REPEATED_PAYOUT
            if policy.repeated_payout
            else str(env.get("observation_schema_version", "account-state-v1"))
        ),
        observation_age_scale_bars=float(env.get("observation_age_scale_bars", 60.0)),
        reachable_r_validity_mask=bool(env.get("reachable_r_validity_mask", False)),
        feature_validity_channels=bool(env.get("feature_validity_channels", False)),
        observation_feature_allowlist=(
            None
            if env.get("observation_feature_allowlist") is None
            else tuple(str(name) for name in env["observation_feature_allowlist"])
        ),
        strict_research_eligibility=bool(env.get("strict_research_eligibility", False)),
        sl_buffer_pts=float(env.get("sl_buffer_pts", 0.0)),
        strategy_reward=strategy_reward,
        strategy_weight=strategy_weight,
        block_overnight=bool(env.get("block_overnight", True)),
        eod_risk=dict(env.get("eod_risk", {}) or {}),
        min_sl_atr_mult=float(risk.get("min_sl_atr_mult", 0.5)),
        min_sl_points=min_sl_points_floor(risk, cost_model(cfg)),
        max_entries_per_session=int(env.get("max_entries_per_session", 0)),
        open_manipulation_bars=int(env.get("open_manipulation_bars", 10)),
        entry_cooldown_bars=int(env.get("entry_cooldown_bars", 0)),
        entry_budget_observation=bool(env.get("entry_budget_observation", False)),
        uncapped_session_fraction=(
            float(env.get("uncapped_session_fraction", 0.0))
            if spec.episodic and not spec.evaluation
            else 0.0
        ),
        reward_mode=str(env.get("reward_mode", "dsr")),
        equity_log_growth_scale=float(env.get("equity_log_growth_scale", 100.0)),
        equity_log_growth_peak_dd_weight=float(env.get("equity_log_growth_peak_dd_weight", 0.5)),
        equity_log_growth_daily_dd_weight=float(env.get("equity_log_growth_daily_dd_weight", 1.0)),
        equity_log_growth_daily_room_weight=float(
            env.get("equity_log_growth_daily_room_weight", 0.0)
        ),
        equity_log_growth_max_loss_room_weight=float(
            env.get("equity_log_growth_max_loss_room_weight", 0.0)
        ),
        equity_log_growth_daily_room_start=float(
            env.get("equity_log_growth_daily_room_start", 0.5)
        ),
        equity_log_growth_daily_room_end=float(env.get("equity_log_growth_daily_room_end", 0.8)),
        equity_log_growth_max_loss_room_start=float(
            env.get("equity_log_growth_max_loss_room_start", 0.5)
        ),
        equity_log_growth_max_loss_room_end=float(
            env.get("equity_log_growth_max_loss_room_end", 0.8)
        ),
        equity_log_growth_entry_friction_weight=float(
            env.get("equity_log_growth_entry_friction_weight", 0.0)
        ),
        equity_log_growth_entry_friction_free=int(
            env.get("equity_log_growth_entry_friction_free", 2)
        ),
        equity_log_growth_realized_r_weight=float(
            env.get("equity_log_growth_realized_r_weight", 0.0)
        ),
        equity_log_growth_breach_penalty=float(env.get("equity_log_growth_breach_penalty", -10.0)),
        fixed_risk_usd=float(env.get("fixed_risk_usd", 0.0)),
        risk_band_max_usd=float(env.get("risk_band_max_usd", 0.0)),
        risk_band_hold_below_usd=float(env.get("risk_band_hold_below_usd", 0.0)),
        risk_mode=str(env.get("risk_mode", "dynamic")),
        allow_ema_exit=bool(env.get("allow_ema_exit", True)),
        ema_runner_fraction=float(env.get("ema_runner_fraction", 0.0)),
        entry_intensity_threshold=float(env.get("entry_intensity_threshold", 0.0)),
        peak_trailing_dd_limit=float(env.get("peak_trailing_dd_limit", 0.0)),
        agent_direction_control=bool(env.get("agent_direction_control", False)),
        direction_override_threshold=float(env.get("direction_override_threshold", 0.0)),
        direction_only_actions=bool(env.get("direction_only_actions", False)),
        direction_only_stop_atr_mult=float(env.get("direction_only_stop_atr_mult", 1.0)),
        allow_agent_sl_mode=bool(env.get("allow_agent_sl_mode", True)),
        sl_mode_defer_threshold=float(env.get("sl_mode_defer_threshold", 0.1)),
        allow_agent_tp_mode=bool(env.get("allow_agent_tp_mode", False)),
        tp_mode_defer_threshold=float(env.get("tp_mode_defer_threshold", 0.1)),
        allow_multi_tp=bool(env.get("allow_multi_tp", False)),
        allow_simplex=bool(env.get("allow_simplex", True)),
        tp_breakeven_alpha=float(env.get("tp_breakeven_alpha", 0.5)),
        risk_floor=float(env.get("risk_floor", 0.0005)),
        tick_execution_required=bool(costs.get("use_tick_execution", False)),
        fill_delay_ms=int(execution.get("fill_delay_ms", 0)),
        fill_latency_bars=execution.get("fill_latency_bars", 0),
        limit_order_max_offset_atr=float(execution.get("limit_order_max_offset_atr", 1.0)),
        limit_order_max_ttl_bars=int(execution.get("limit_order_max_ttl_bars", 60)),
        limit_order_require_trade_through=bool(
            execution.get("limit_order_require_trade_through", False)
        ),
        randomized_fill_latency_ms=float(execution.get("randomized_fill_latency_ms", 0.0)),
        max_tick_quote_wait_ms=int(execution.get("max_tick_quote_wait_ms", 60_000)),
        news_guard=news_guard_config(execution.get("news_spike_guard")),
        server_side_protective_orders=bool(execution.get("server_side_protective_orders", False)),
        mtf=spec.arch
        in {
            "mtf",
            "mtf_empty_stream_masked_v1",
            "mtf_reasoning",
            "mtf_shared_tcn_reasoning",
            "mtf_m1_tcn_htf_lite_reasoning",
            "mtf_m1_tcn_htf_snapshot_reasoning",
        },
        mtf_windows=windows,
        regime_observation=regime_observation,
        target_timeframes=tuple(
            str(value) for value in risk.get("target_timeframes", ["M5", "M15", "H1"])
        ),
        scheduled_session_closes=scheduled_session_close_map(OmegaConf.create(cfg)),
        session_start=str(session.get("start", "08:30")),
        session_end=str(session.get("end", "15:00")),
        session_timezone=str(session.get("tz", "America/Chicago")),
        source_clock_model=str(data.get("timestamp_clock", "native")),
        trading_policy=policy.to_dict(),
    )
