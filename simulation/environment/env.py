from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd

from decisioning.observations import OBSERVATION_SCHEMA_V1
from market_data.loading.ticks import TickBook
from market_data.news.guard import NewsGuardConfig
from market_data.transforms.sessions import session_reference_index
from simulation.contracts import SimulationTransition
from simulation.environment.diagnostics.errors import DebugStepError
from trading.execution import (
    COST_US100,
    CostModel,
    FuturesExecutionProfile,
    Position,
    validate_execution_asset_class,
)
from trading.orders import pattern_context, validate_trade_patterns
from trading.strategies import TradingStrategy

from .actions.decoding import ActionDecodingMixin
from .checkpoint_state import EnvironmentCheckpointStateMixin
from .diagnostics.runtime import DiagnosticsRuntimeMixin
from .entries.execution import EntryExecutionRuntimeMixin, FuturesPendingOrderContext
from .entries.lifecycle import EntryRuntimeMixin
from .episode.initialization import InitializationRuntimeMixin
from .episode.lifecycle import RESET_START_MODES, EpisodeRuntimeMixin
from .episode.step import StepRuntimeMixin
from .exits.execution import ExecutionRuntimeMixin
from .futures_execution import FuturesSimulatorAccountTransition, FuturesVerifiedOrderInput
from .market_access import MarketAccessMixin
from .native_feature_block import build_native_feature_block
from .observations.runtime import ObservationRuntimeMixin
from .positions.lifecycle import PositionRuntimeMixin
from .risk.runtime import RiskRuntimeMixin

__all__ = ["TradingEnv"]


class TradingEnv(
    InitializationRuntimeMixin,
    MarketAccessMixin,
    RiskRuntimeMixin,
    ExecutionRuntimeMixin,
    ActionDecodingMixin,
    EntryExecutionRuntimeMixin,
    EntryRuntimeMixin,
    DiagnosticsRuntimeMixin,
    StepRuntimeMixin,
    EpisodeRuntimeMixin,
    PositionRuntimeMixin,
    ObservationRuntimeMixin,
    EnvironmentCheckpointStateMixin,
    gym.Env[Any, np.ndarray[Any, Any]],
):
    """RL trading environment with structure-aware SL/TP and hybrid action space."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        bars: pd.DataFrame | None,
        features: pd.DataFrame | None,
        obs_window: int = 60,
        initial_balance: float = 100_000.0,
        cost_model: CostModel = COST_US100,
        broker_kwargs: dict[str, Any] | None = None,
        guardrail_kwargs: dict[str, Any] | None = None,
        risk_frac_range: tuple[float, float] = (0.005, 0.02),
        rr_ratio_range: tuple[float, float] = (1.0, 3.0),
        swing_buffer_pts: float = 1.0,
        sl_mode: str = "fixed",
        min_lot: float = 0.01,
        max_lot: float = 100.0,
        contract_size: float = 1.0,
        max_loss_per_trade_usd: float = 100.0,
        dsr_eta: float = 0.01,
        episodic: bool = True,
        use_sweep_reward: bool = False,
        sweep_alpha: float = 0.1,
        sweep_beta: float = 0.01,
        sweep_hold_bars: int = 3,
        dsr_weight: float = 0.3,
        sweep_weight: float = 0.7,
        continuous_actions: bool = False,
        max_risk_frac: float = 0.01,
        use_vae: bool = False,
        vae: Any | None = None,
        pre_ny_data: pd.DataFrame | None = None,
        pre_ny_by_date: dict[Any, np.ndarray[Any, Any]] | None = None,
        ny_session_start_idx: int | None = None,
        fill_latency_bars: int = 0,
        max_episode_steps: int | None = None,
        normalize_account: bool = True,
        strategy: TradingStrategy | None = None,
        strategy_actions: bool = False,
        trade_setup_actions: bool = False,
        trade_setup_candidate_timeframes: tuple[str, ...] = (
            "M1",
            "M3",
            "M5",
            "M10",
            "M15",
            "M30",
            "H1",
            "H4",
            "D1",
        ),
        trade_pattern_filter: bool = False,
        allowed_trade_patterns: tuple[Mapping[str, Any], ...] | None = None,
        completed_htf_history_enabled: bool = True,
        candidate_geometry_actions: bool = False,
        native_candidate_observation: bool = False,
        trader_actions: bool | None = None,
        sl_buffer_pts: float = 0.0,
        strategy_reward: Any = None,
        strategy_weight: float = 0.0,
        block_overnight: bool = True,
        eod_risk: dict[str, Any] | None = None,
        min_sl_atr_mult: float = 0.5,
        min_sl_points: float = 0.0,
        max_entries_per_session: int = 0,
        open_manipulation_bars: int = 10,
        entry_cooldown_bars: int = 0,
        entry_budget_observation: bool = False,
        uncapped_session_fraction: float = 0.0,
        reward_mode: str = "dsr",
        equity_log_growth_scale: float = 100.0,
        equity_log_growth_peak_dd_weight: float = 0.5,
        equity_log_growth_daily_dd_weight: float = 1.0,
        equity_log_growth_daily_room_weight: float = 0.0,
        equity_log_growth_max_loss_room_weight: float = 0.0,
        equity_log_growth_daily_room_start: float = 0.5,
        equity_log_growth_daily_room_end: float = 0.8,
        equity_log_growth_max_loss_room_start: float = 0.5,
        equity_log_growth_max_loss_room_end: float = 0.8,
        equity_log_growth_entry_friction_weight: float = 0.0,
        equity_log_growth_entry_friction_free: int = 2,
        equity_log_growth_realized_r_weight: float = 0.0,
        equity_log_growth_breach_penalty: float = -10.0,
        fixed_risk_usd: float = 0.0,
        risk_band_max_usd: float = 0.0,
        risk_band_hold_below_usd: float = 0.0,
        allow_ema_exit: bool = True,
        ema_runner_fraction: float = 0.0,
        risk_mode: str = "dynamic",
        entry_intensity_threshold: float = 0.0,
        obs_features_mmap: str | None = None,
        peak_trailing_dd_limit: float = 0.0,
        tickbook: TickBook | None = None,
        tick_execution_required: bool = False,
        fill_delay_ms: int = 0,
        randomized_fill_latency_ms: float = 0.0,
        max_tick_quote_wait_ms: int = 60_000,
        news_guard: NewsGuardConfig | None = None,
        server_side_protective_orders: bool = False,
        tick_fill_slippage_points: float = 0.0,
        agent_direction_control: bool = False,
        direction_override_threshold: float = 0.0,
        direction_only_actions: bool = False,
        direction_only_stop_atr_mult: float = 1.0,
        risk_floor: float = 0.0005,
        allow_agent_sl_mode: bool = True,
        sl_mode_defer_threshold: float = 0.1,
        allow_agent_tp_mode: bool = False,
        tp_mode_defer_threshold: float = 0.1,
        allow_multi_tp: bool = False,
        tp_breakeven_alpha: float = 0.5,
        tp_mode: str = "fixed",
        tp_reference: str = "structural",
        allow_simplex: bool = True,
        mtf: bool = False,
        mtf_windows: dict[str, int] | None = None,
        target_timeframes: tuple[str, ...] = ("M5", "M15", "H1"),
        scheduled_session_closes: dict[str, str] | None = None,
        session_start: str = "08:30",
        session_end: str = "15:00",
        session_timezone: str = "America/Chicago",
        source_clock_model: str = "native",
        regime_observation: bool = False,
        entry_state_machine: bool = False,
        candidate_max_age_bars: int = 5,
        arm_requires_retest: bool = False,
        entry_state_observation: bool = True,
        observation_schema_version: str = OBSERVATION_SCHEMA_V1,
        observation_age_scale_bars: float = 60.0,
        reachable_r_validity_mask: bool = False,
        bundle_data: Any | None = None,
        native_data_abi: bool = False,
        strict_research_eligibility: bool = False,
        entry_not_before_index: int = 0,
        legacy_sequence_columns: bool | None = None,
        trading_policy: dict[str, Any] | None = None,
        feature_validity_channels: bool = False,
        sequence_columns_override: tuple[str, ...] | None = None,
        observation_feature_allowlist: tuple[str, ...] | list[str] | None = None,
        agent_entry_execution: bool = False,
        limit_order_max_offset_atr: float = 1.0,
        limit_order_max_ttl_bars: int = 60,
        limit_order_require_trade_through: bool = False,
        lot_step: float = 0.01,
        native_environment: bool = False,
        reset_start_mode: str = "first_bar",
        asset_class: str = "non_futures",
        futures_admission_provider: Callable[
            [FuturesPendingOrderContext],
            FuturesVerifiedOrderInput | None,
        ]
        | None = None,
        instrument_symbol: str | None = None,
        futures_execution_profile: FuturesExecutionProfile | None = None,
    ):
        """Initialize the trading environment through semantic runtime stages.

        The public constructor remains stable for saved configs and checkpoints while
        initialization mechanics live outside the Gymnasium facade. Ends by calling
        ``reset()``.

        Args:
            bars: Market bars indexed by bar time; ``None`` when ``bundle_data`` supplies them.
            features: Feature frame aligned to ``bars``; ``None`` with a bundle.
            obs_window: Number of bars in the sequence observation window.
            initial_balance: Starting account balance in account currency.
            cost_model: Spread, slippage, commission and point value.
            broker_kwargs: Extra broker keyword arguments; ``contract_size`` must match.
            guardrail_kwargs: Keyword arguments for the account guardrails.
            risk_frac_range: Lower and upper agent risk fraction.
            rr_ratio_range: Lower and upper reward-to-risk bounds for targets.
            swing_buffer_pts: Points added beyond the structural swing stop.
            sl_mode: Initial stop mode (``fixed``, ``breakeven`` or ``trailing``).
            min_lot: Smallest tradable size in lots.
            max_lot: Largest tradable size in lots.
            lot_step: Broker volume increment used for risk-based sizing.
            contract_size: Contract multiplier applied to size in PnL and risk.
            asset_class: Configured asset class; futures require a complete execution profile.
            max_loss_per_trade_usd: Per-trade loss cap in account currency.
            dsr_eta: Adaptation rate of the differential Sharpe estimates.
            episodic: Whether the episode ends on account failure.
            use_sweep_reward: Add the sweep-confirmation reward.
            sweep_alpha: Weight of the sweep confirmation score.
            sweep_beta: Weight of the sweep time-decay penalty.
            sweep_hold_bars: Bars a swept level must hold to count as confirmed.
            dsr_weight: Weight of the DSR term in the composite reward.
            sweep_weight: Weight of the sweep term in the composite reward.
            continuous_actions: Use a single continuous coordinate when no other action mode applies.
            max_risk_frac: Maximum risk fraction for the continuous action.
            use_vae: Append a VAE latent to the observation.
            vae: Frozen encoder used when ``use_vae`` is set.
            pre_ny_data: Legacy row-aligned VAE inputs.
            pre_ny_by_date: Per-date pre-NY VAE input sequences.
            ny_session_start_idx: Index of the first NY bar for the time-decay reference.
            fill_latency_bars: Whole-M1-bar delay for entry orders after the initial next-bar fill.
            agent_entry_execution: Whether the action schema includes market-versus-limit entry.
            limit_order_max_offset_atr: Maximum policy-selected limit distance in ATR units.
            limit_order_max_ttl_bars: Maximum lifetime of a policy-selected limit order in bars.
            limit_order_require_trade_through: Require quotes to trade through the limit to fill.
            reset_start_mode: ``first_bar`` starts every episode at the first eligible NY bar;
                ``random_session`` starts it at a NY session start drawn from the env's seeded
                RNG and requires ``episodic=True``.
            max_episode_steps: Cap on episode length (truncation); ``None`` runs to data end.
            normalize_account: Rescale the account vector to match the z-scored sequence features.
            strategy: Trading strategy; ``None`` selects the baseline strategy.
            strategy_actions: Use the strategy action schema.
            trade_setup_actions: Use the categorical trade-setup action schema; requires
                ``strategy_actions``.
            trade_setup_candidate_timeframes: Timeframes allowed to contribute candidate IDs.
            trade_pattern_filter: Open only trades matching ``allowed_trade_patterns``.
            allowed_trade_patterns: Pattern mappings from ``trading.orders.patterns``.
            completed_htf_history_enabled: Whether completed HTF windows are exposed to the policy.
            candidate_geometry_actions: Whether to expose causal candidate-geometry observations.
            native_candidate_observation: Whether the candidate observation and trade-setup mask are
                computed by the native binding (NATIVE-DECISIONING; requires qrl_native). Default off.
            native_environment: Whether the step runs on the native kernel; a configuration the kernel does not
                represent is refused by name. Default off.
            trader_actions: Overrides ``strategy_actions`` when not ``None``.
            sl_buffer_pts: Confirmed-swing trailing-stop buffer in price units.
            strategy_reward: Optional per-strategy alignment reward.
            strategy_weight: Weight of the strategy alignment reward.
            block_overnight: Block entries and holds across the session close.
            entry_not_before_index: Bars before this index are warmup; no entries are taken there.
            eod_risk: Intraday and end-of-day risk-management settings.
            min_sl_atr_mult: Minimum stop distance as a multiple of ATR-5.
            min_sl_points: Minimum stop distance in price points.
            max_entries_per_session: Entry cap per session; ``0`` disables the cap.
            open_manipulation_bars: Opening bars of a session with restricted entries.
            entry_cooldown_bars: Bars to wait after a close before the next entry.
            entry_budget_observation: Whether the account inputs show entries and cooldown left.
            uncapped_session_fraction: Share of sessions run without the entry cap (training only).
            reward_mode: Reward objective name, for example ``dsr``, ``pnl``, ``rr`` or ``survival``.
            equity_log_growth_scale: Scale of the equity log-growth reward.
            equity_log_growth_peak_dd_weight: R1 penalty per peak drawdown percentage point.
            equity_log_growth_daily_dd_weight: R1 penalty per daily drawdown percentage point.
            equity_log_growth_daily_room_weight: Penalty weight for increases of the daily-loss room potential; zero disables it.
            equity_log_growth_max_loss_room_weight: Penalty weight for increases of the maximum-loss room potential; zero disables it.
            equity_log_growth_daily_room_start: Fraction of the daily-loss limit that may be used before the daily room penalty starts.
            equity_log_growth_daily_room_end: Fraction of the daily-loss limit at which the daily room potential reaches one.
            equity_log_growth_max_loss_room_start: Fraction of the maximum-loss limit that may be used before the max-loss room penalty starts.
            equity_log_growth_max_loss_room_end: Fraction of the maximum-loss limit at which the max-loss room potential reaches one.
            equity_log_growth_entry_friction_weight: Reward penalty per entry ordinal above the free entries within one session; zero disables entry friction.
            equity_log_growth_entry_friction_free: Number of entries per session that carry no entry friction.
            equity_log_growth_realized_r_weight: Nonnegative weight on the net R multiple realized on the step a trade closes; zero disables the term.
            equity_log_growth_breach_penalty: Negative R1 penalty for a new hard risk event.
            fixed_risk_usd: Dollar risk per trade in ``fixed`` risk mode.
            risk_band_max_usd: Dollar ceiling of the ``dollar_band`` risk coordinate.
            risk_band_hold_below_usd: In ``dollar_band`` mode, entries with less implied risk hold.
            allow_ema_exit: Allow the EMA-21 exit; off forces structural targets.
            ema_runner_fraction: Share of size managed by the EMA exit, in ``[0, 1)``.
            risk_mode: ``fixed``, ``dynamic`` or ``dollar_band`` sizing.
            entry_intensity_threshold: Entry-intensity level below which the agent holds.
            obs_features_mmap: Path of a memory-mapped observation feature file, if any.
            peak_trailing_dd_limit: Fraction of peak equity at which the position is flattened
                and new risk refused; ``0`` disables it.
            tickbook: Bid/ask tick history; ``None`` uses bar quotes.
            tick_execution_required: Require tick-based execution; needs ``tickbook``.
            fill_delay_ms: Delay in milliseconds added to fill times.
            randomized_fill_latency_ms: Exclusive upper bound of sampled latency, at most 30.
            max_tick_quote_wait_ms: Longest wait for an executable tick, in milliseconds.
            news_guard: News and spike guard settings; None disables the guard.
            server_side_protective_orders: Execute attached SL/TP orders on their
                triggering tick without sampling a new EA/network latency.
            tick_fill_slippage_points: Market-fill slippage in price points; also the per-fill tick entry
                cost cap.
            agent_direction_control: Add the signed direction coordinate to the strategy action.
            direction_override_threshold: Conviction band within which the strategy side stands.
            direction_only_actions: Use the reusable flat/long/short categorical entry contract.
            direction_only_stop_atr_mult: Fixed ATR multiple for direction-only protective stops.
            risk_floor: Minimum risk fraction for an entry to proceed.
            allow_agent_sl_mode: Add a stop-mode coordinate to the action.
            sl_mode_defer_threshold: Neutral-band half-width of the learned stop mode.
            allow_agent_tp_mode: Add a target-mode coordinate to the action.
            tp_mode_defer_threshold: Neutral-band half-width of the learned target mode.
            allow_multi_tp: Allow multiple target legs.
            tp_breakeven_alpha: Initial-risk fraction used to pull a target toward entry.
            tp_mode: Initial target mode.
            tp_reference: Target reference source.
            allow_simplex: Allow simplex target allocation across target legs.
            mtf: Add closed higher-timeframe observation windows.
            mtf_windows: Optional per-timeframe row counts overriding defaults.
            target_timeframes: Higher timeframes permitted for target references.
            scheduled_session_closes: Optional local-date to NY-close map for clipped HTF bars.
            session_start: Session open in ``session_timezone``.
            session_end: Session close in ``session_timezone``.
            session_timezone: IANA timezone used for session boundaries.
            source_clock_model: Interpretation of raw chart-index wall labels.
            regime_observation: Add the completed-D1 regime vector to the observation.
            entry_state_machine: Track and gate persistent entry opportunities.
            candidate_max_age_bars: Maximum candidate age in bars; a positive integer.
            arm_requires_retest: Require a retest before a candidate is armed.
            entry_state_observation: Expose the entry state in the observation; needs the state machine.
            observation_schema_version: Observation schema version to build.
            observation_age_scale_bars: Position-age scale for normalized account inputs.
            reachable_r_validity_mask: Whether to append the reachability-validity sequence feature.
            bundle_data: Read-only shared bundle supplying market arrays instead of ``bars`` and ``features``.
            native_data_abi: Validate the bundle feature matrix through the shared data ABI (off by default).
            strict_research_eligibility: Refuse a bundle with no eligible NY bars instead of
                falling back to all bars.
            legacy_sequence_columns: Use the historical observation columns; non-episodic replay only.
            trading_policy: Fields of the account-policy configuration.
            feature_validity_channels: Whether to append per-feature finite-value masks.
            sequence_columns_override: Exact saved feature order for a bounded replay.
            observation_feature_allowlist: Exact ordered subset of policy input feature columns.
            futures_admission_provider: Source-bound exact futures-order and account-policy provider.
            instrument_symbol: Exact futures instrument passed to the admission provider.
            futures_execution_profile: Explicit effective units, policy and simulator fill profile.

        Raises:
            ValueError: If server-side protective orders are not boolean or lack tick-only
                execution, an action mode requires another that is off (trade-setup actions
                need strategy actions, candidate geometry needs setup actions and entry
                execution, a disabled completed-HTF history needs setup actions and an MTF
                schema, the pattern filter needs setup actions), ``direction_only_stop_atr_mult``
                is not finite and positive, or ``reset_start_mode`` is unknown or
                ``random_session`` is used without an episodic env. Component initializers
                raise their own ``ValueError`` for invalid settings.
        """
        self.asset_class = validate_execution_asset_class(
            asset_class, futures_execution_profile=futures_execution_profile
        )
        if self.asset_class == "futures" and futures_admission_provider is None:
            raise ValueError("futures runs require an exact futures admission provider")
        self.futures_admission_provider = futures_admission_provider
        self.futures_execution_profile = futures_execution_profile
        self._futures_simulator_account_transition: FuturesSimulatorAccountTransition | None = None
        self._pending_futures_closed_position: Position | None = None
        self.instrument_symbol = instrument_symbol
        self._session_start = str(session_start)
        self._session_end = str(session_end)
        self._session_timezone = str(session_timezone)
        self._source_clock_model = str(source_clock_model)
        # Bars before this index are warmup: no new entries are taken there (replay only).
        self.entry_not_before_index = max(0, int(entry_not_before_index))
        self._initialize_market_source(bars, features, bundle_data, strict_research_eligibility)
        self.native_candidate_observation = bool(native_candidate_observation)
        self.native_feature_block: Any | None = None
        if native_data_abi:
            if bundle_data is None:
                raise ValueError("native_data_abi requires a shared bundle (bundle_data)")
            self.native_feature_block = build_native_feature_block(bundle_data, self._ny_indices)
        self._initialize_account_policy(
            obs_window,
            initial_balance,
            cost_model,
            broker_kwargs,
            trading_policy,
            guardrail_kwargs,
            risk_frac_range,
            rr_ratio_range,
            swing_buffer_pts,
            sl_mode,
            tp_mode,
            tp_reference,
            min_lot,
            max_lot,
            lot_step,
            contract_size,
            max_loss_per_trade_usd,
            block_overnight,
            eod_risk,
            self.asset_class,
            self.futures_execution_profile,
        )
        self._initialize_risk_and_entry_controls(
            episodic,
            legacy_sequence_columns,
            use_sweep_reward,
            min_sl_atr_mult,
            min_sl_points,
            max_entries_per_session,
            risk_mode,
            fixed_risk_usd,
            risk_band_max_usd,
            risk_band_hold_below_usd,
            open_manipulation_bars,
            entry_cooldown_bars,
            allow_ema_exit,
            ema_runner_fraction,
            reward_mode,
            entry_intensity_threshold,
            peak_trailing_dd_limit,
            agent_direction_control,
            direction_override_threshold,
            allow_agent_sl_mode,
            sl_mode_defer_threshold,
            allow_agent_tp_mode,
            tp_mode_defer_threshold,
            allow_multi_tp,
            tp_breakeven_alpha,
            allow_simplex,
            entry_state_machine,
            candidate_max_age_bars,
            arm_requires_retest,
            entry_state_observation,
            observation_schema_version,
            observation_age_scale_bars,
            risk_floor,
            entry_budget_observation=entry_budget_observation,
            uncapped_session_fraction=uncapped_session_fraction,
        )
        self._initialize_execution_controls(
            tickbook,
            tick_execution_required,
            fill_delay_ms,
            randomized_fill_latency_ms,
            max_tick_quote_wait_ms,
            tick_fill_slippage_points,
        )
        self._news_guard = news_guard
        self._news_block_mask: Any = None
        self._news_mask_bundle_identity: str | None = None
        if not isinstance(server_side_protective_orders, bool):
            raise ValueError("server_side_protective_orders must be boolean")
        if server_side_protective_orders and not tick_execution_required:
            raise ValueError("server-side protective fills require tick-only execution")
        self.server_side_protective_orders = server_side_protective_orders
        resolved_strategy_actions = self._initialize_reward_runtime(
            trader_actions,
            strategy_actions,
            use_sweep_reward,
            strategy_reward,
            dsr_eta,
            sweep_alpha,
            sweep_beta,
            sweep_hold_bars,
            dsr_weight,
            sweep_weight,
            strategy_weight,
            equity_log_growth_scale,
            equity_log_growth_peak_dd_weight,
            equity_log_growth_daily_dd_weight,
            equity_log_growth_daily_room_weight,
            equity_log_growth_max_loss_room_weight,
            equity_log_growth_daily_room_start,
            equity_log_growth_daily_room_end,
            equity_log_growth_max_loss_room_start,
            equity_log_growth_max_loss_room_end,
            equity_log_growth_entry_friction_weight,
            equity_log_growth_entry_friction_free,
            equity_log_growth_realized_r_weight,
            equity_log_growth_breach_penalty,
        )
        if trade_setup_actions and not resolved_strategy_actions:
            raise ValueError("trade setup actions require strategy_actions=true")
        if candidate_geometry_actions and not trade_setup_actions:
            raise ValueError("candidate_geometry_actions requires trade_setup_actions=true")
        if candidate_geometry_actions and not agent_entry_execution:
            raise ValueError("candidate_geometry_actions requires agent_entry_execution=true")
        if not completed_htf_history_enabled and not trade_setup_actions:
            raise ValueError("disabling completed HTF history requires trade_setup_actions=true")
        if not completed_htf_history_enabled and not mtf:
            raise ValueError("disabling completed HTF history requires an MTF observation schema")
        self.trade_setup_actions = bool(trade_setup_actions)
        self.trade_setup_candidate_timeframes = tuple(
            str(tf).upper() for tf in trade_setup_candidate_timeframes
        )
        self.candidate_geometry_actions = bool(candidate_geometry_actions)
        self.trade_pattern_filter = bool(trade_pattern_filter)
        self.allowed_trade_patterns = validate_trade_patterns(allowed_trade_patterns)
        if self.trade_pattern_filter:
            if not self.trade_setup_actions:
                raise ValueError("trade_pattern_filter requires trade_setup_actions=true")
            if self._bundle_arrays is not None:
                # Bundle bar times are already true UTC instants.
                times = pd.to_datetime(self._bundle_arrays["bar_time_ns"], utc=True)
                high, low, close = self._bundle_arrays["bar_ohlc"][:, 1:4].T
            else:
                times = session_reference_index(
                    pd.DatetimeIndex(self.bars.index), self._source_clock_model
                )
                if times.tz is None:
                    times = times.tz_localize("UTC")
                high, low, close = self.bars[["high", "low", "close"]].to_numpy(np.float64).T
            self._pattern_times = times
            self._pattern_h1_trend, self._pattern_atr_m15 = pattern_context(times, high, low, close)
        self._initialize_strategy_runtime(
            strategy, resolved_strategy_actions, sl_buffer_pts, bundle_data, bars, features
        )
        self._initialize_observation_arrays(
            bundle_data,
            bars,
            features,
            legacy_sequence_columns,
            sequence_columns_override,
            episodic,
            obs_features_mmap,
            mtf,
            mtf_windows,
            target_timeframes,
            scheduled_session_closes,
            session_start,
            regime_observation,
            self.trade_setup_actions,
            self.trade_setup_candidate_timeframes,
            bool(completed_htf_history_enabled),
            reachable_r_validity_mask,
            feature_validity_channels,
            None
            if observation_feature_allowlist is None
            else tuple(str(name) for name in observation_feature_allowlist),
        )
        self._initialize_action_and_episode_contracts(
            continuous_actions,
            max_risk_frac,
            use_vae,
            vae,
            pre_ny_by_date,
            pre_ny_data,
            fill_latency_bars,
            max_episode_steps,
            normalize_account,
            agent_entry_execution,
            limit_order_max_offset_atr,
            limit_order_max_ttl_bars,
            limit_order_require_trade_through,
            direction_only_actions,
        )
        self.direction_only_stop_atr_mult = float(direction_only_stop_atr_mult)
        if (
            not np.isfinite(self.direction_only_stop_atr_mult)
            or self.direction_only_stop_atr_mult <= 0.0
        ):
            raise ValueError("direction_only_stop_atr_mult must be finite and positive")
        self._initialize_episode_spaces(
            ny_session_start_idx, bars, bundle_data, use_vae, vae, obs_window
        )
        self.reset_start_mode = str(reset_start_mode)
        if self.reset_start_mode not in RESET_START_MODES:
            raise ValueError(
                f"reset_start_mode must be one of {RESET_START_MODES}, got {reset_start_mode!r}"
            )
        if self.reset_start_mode == "random_session" and not episodic:
            raise ValueError(
                "reset_start_mode='random_session' requires an episodic env; "
                "non-episodic replay must start at the first bar"
            )
        self.native_environment = bool(native_environment)
        self._native_episode: Any = None
        if self.native_environment:
            from simulation.environment.native_environment_builder import (
                NativeBuildRefused,
                NativeEpisode,
            )
            from simulation.environment.native_facade import refuse_unsupported

            refuse_unsupported(self)
            try:
                self._native_episode = NativeEpisode(self)
            except NativeBuildRefused as exc:
                raise NotImplementedError(
                    f"native_environment=True refuses this configuration ({exc.reason}): {exc}"
                ) from exc
        self.reset()

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, Any]]:
        """Reset the episode. On the native path the kernel resets and returns its observation.

        Args:
            seed: Random seed used to make sampling reproducible.
            options: Key-value data; not used on the native path.

        Returns:
            The observation arrays and an info dict.
        """
        native = getattr(self, "_native_episode", None)
        if native is not None:
            return native.reset(seed), {}
        return super().reset(seed=seed, options=options)

    @classmethod
    def from_bundle(cls, bundle_path: str | Path, **kwargs: Any) -> TradingEnv:
        """Create an environment whose persistent market arrays are read-only memory maps.

        Loads the bundle, rebuilds the per-date pre-NY inputs and the tick book from its arrays,
        and records the bundle key for news-mask identity.

        Args:
            bundle_path: Bundle directory produced by the bundle builder.
            **kwargs: Remaining :class:`TradingEnv` constructor arguments.

        Returns:
            Environment backed by the bundle.
        """
        from datetime import date

        from .shared_bundle import load_bundle

        bundle = load_bundle(bundle_path)
        arrays = {name: np.asarray(array) for name, array in bundle.arrays.items()}
        manifest = bundle.manifest
        labels = manifest.get("labels", {})
        pre_ny_by_date = {
            date.fromisoformat(day): arrays["pre_ny_seq"][row]
            for day, row in labels.get("pre_ny_day_to_row", {}).items()
        }
        env = cls(
            bars=None,
            features=None,
            bundle_data=bundle,
            pre_ny_by_date=pre_ny_by_date,
            tickbook=TickBook(arrays["tick_ts"], arrays["tick_bid"], arrays["tick_ask"]),
            **kwargs,
        )
        env._news_mask_bundle_identity = str(bundle.manifest["key"])
        return env

    def step(
        self,
        action: int | float | np.ndarray[Any, Any],
    ) -> tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, Any]]:
        """Gymnasium adapter for :meth:`transition`.

        Args:
            action: Action in the active action space.

        Returns:
            ``(observation, reward, terminated, truncated, info)``.
        """
        native = getattr(self, "_native_episode", None)
        if native is not None:
            step_result: tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, Any]]
            step_result = native.step(action)
            return step_result
        return self.transition(action).as_gymnasium()

    def transition(
        self,
        action: int | float | np.ndarray[Any, Any],
    ) -> SimulationTransition[dict[str, np.ndarray[Any, Any]]]:
        """Advance the simulator one decision step through its framework-neutral API.

        With debug tracing enabled, any exception other than ``DebugStepError`` is wrapped with a
        snapshot of the action and position.

        Args:
            action: Action in the active action space.

        Returns:
            The step's observation, reward, termination flags and info.

        Raises:
            DebugStepError: In debug-trace mode, on a non-finite reward or any step exception.
        """
        if not self._debug_trace:
            return self._step_untraced(action)
        try:
            return self._step_untraced(action)
        except DebugStepError:
            raise
        except Exception as exc:
            position = self.position
            raise DebugStepError(
                "exception",
                {
                    "action": action.tolist() if isinstance(action, np.ndarray) else action,
                    "reward": None,
                    "reward_parts": {},
                    "position": position is not None,
                    "position_direction": 0 if position is None else int(position.direction),
                },
                exc,
            ) from exc
