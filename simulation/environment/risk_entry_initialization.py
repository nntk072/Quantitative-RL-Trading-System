"""Focused simulation initialization service."""

from __future__ import annotations

from decisioning.observations import build_observation_schema
from simulation.entry_state import EntryStateMachine

from .mixin_base import RuntimeMixinBase


class RiskEntryInitializationMixin(RuntimeMixinBase):
    """Initialize risk, eligibility, and entry-control rules for the episode."""

    def _initialize_risk_and_entry_controls(
        self,
        episodic: bool,
        legacy_sequence_columns: bool | None,
        use_sweep_reward: bool,
        min_sl_atr_mult: float,
        min_sl_points: float,
        max_entries_per_session: int,
        risk_mode: str,
        fixed_risk_usd: float,
        risk_band_max_usd: float,
        risk_band_hold_below_usd: float,
        open_manipulation_bars: int,
        entry_cooldown_bars: int,
        allow_ema_exit: bool,
        ema_runner_fraction: float,
        reward_mode: str,
        entry_intensity_threshold: float,
        peak_trailing_dd_limit: float,
        agent_direction_control: bool,
        direction_override_threshold: float,
        allow_agent_sl_mode: bool,
        sl_mode_defer_threshold: float,
        allow_agent_tp_mode: bool,
        tp_mode_defer_threshold: float,
        allow_multi_tp: bool,
        tp_breakeven_alpha: float,
        allow_simplex: bool,
        entry_state_machine: bool,
        candidate_max_age_bars: int,
        arm_requires_retest: bool,
        entry_state_observation: bool,
        observation_schema_version: str,
        observation_age_scale_bars: float,
        risk_floor: float,
        entry_budget_observation: bool = False,
        uncapped_session_fraction: float = 0.0,
    ) -> None:
        """Validate and store risk sizing, entry gating, and agent-control settings.

        Args:
            episodic: Whether the episode ends on account failure.
            legacy_sequence_columns: Use the historical observation columns; only valid when non-episodic.
            use_sweep_reward: Whether the sweep reward is active.
            min_sl_atr_mult: Minimum stop distance as a multiple of ATR-5.
            min_sl_points: Minimum stop distance in price points.
            max_entries_per_session: Entry cap per session; ``0`` disables the cap.
            risk_mode: ``fixed`` (risk exactly ``fixed_risk_usd``), ``dynamic`` (fraction of live
                equity) or ``dollar_band``.
            fixed_risk_usd: Dollar risk per trade in ``fixed`` mode.
            risk_band_max_usd: Dollar ceiling of the ``dollar_band`` risk coordinate.
            risk_band_hold_below_usd: In ``dollar_band`` mode, entries with less implied risk hold.
            open_manipulation_bars: Number of opening bars of a session with restricted entries.
            entry_cooldown_bars: Bars to wait after a close before the next entry.
            allow_ema_exit: Allow the EMA-21 exit; off forces structural targets.
            ema_runner_fraction: Share of size managed by the EMA exit, in ``[0, 1)``.
            reward_mode: Reward mode name, lower-cased.
            entry_intensity_threshold: Entry-intensity level below which the agent holds; ``0`` never holds.
            peak_trailing_dd_limit: Fraction of peak equity at which the position is flattened and
                new risk refused; ``0`` disables it.
            agent_direction_control: Add the signed direction coordinate to the strategy action.
            direction_override_threshold: Conviction band within which the strategy side stands.
            allow_agent_sl_mode: Add a stop-mode coordinate to the action.
            sl_mode_defer_threshold: Neutral-band half-width of the learned stop mode.
            allow_agent_tp_mode: Add a target-mode coordinate to the action.
            tp_mode_defer_threshold: Neutral-band half-width of the learned target mode.
            allow_multi_tp: Allow multiple target legs.
            tp_breakeven_alpha: Initial-risk fraction used to pull a target toward entry.
            allow_simplex: Allow simplex target allocation across target legs.
            entry_state_machine: Create the entry state machine.
            candidate_max_age_bars: Maximum candidate age in bars; must be a positive integer.
            arm_requires_retest: Require a retest before a candidate is armed.
            entry_state_observation: Expose entry state in the observation; needs the state machine.
            observation_schema_version: Observation schema version to build.
            observation_age_scale_bars: Position-age scale for normalized account inputs; must be positive.
            risk_floor: Minimum risk fraction for an entry to proceed; ``0`` in repeated-payout mode.
            entry_budget_observation: Whether the account inputs show entries and cooldown left.
            uncapped_session_fraction: Share of sessions run without the entry cap (training only).

        Raises:
            ValueError: If legacy sequence columns are used in an episodic env, ``uncapped_session_fraction``
                is outside ``[0, 1]``, ``risk_mode`` is unknown, ``dollar_band`` or ``fixed`` mode
                has non-positive limits or an invalid hold threshold, ``ema_runner_fraction`` is outside
                ``[0, 1)``, ``candidate_max_age_bars`` is not a positive integer, or
                ``observation_age_scale_bars`` is not positive.
        """
        self._ny_pos = 0
        self.episodic = episodic
        if legacy_sequence_columns is True and episodic:
            raise ValueError("legacy sequence columns are restricted to non-episodic replay")
        self.use_sweep_reward = use_sweep_reward
        self.min_sl_atr_mult = float(min_sl_atr_mult)
        self.min_sl_points = float(min_sl_points)
        self.max_entries_per_session = int(max_entries_per_session)
        self.entry_budget_observation = bool(entry_budget_observation)
        self.uncapped_session_fraction = float(uncapped_session_fraction)
        if not 0.0 <= self.uncapped_session_fraction <= 1.0:
            raise ValueError("uncapped_session_fraction must be in [0, 1]")
        # Sizing mode. "fixed" risks exactly fixed_risk_usd every trade so 1R is
        # a known constant; "dynamic" risks a fraction of live equity instead.
        if risk_mode not in ("fixed", "dynamic", "dollar_band"):
            raise ValueError(
                f"risk_mode must be 'fixed', 'dynamic', or 'dollar_band', got {risk_mode!r}"
            )
        self.risk_mode = risk_mode
        self.fixed_risk_usd = float(fixed_risk_usd)
        self.risk_band_max_usd = float(risk_band_max_usd)
        self.risk_band_hold_below_usd = float(risk_band_hold_below_usd)
        if self.risk_mode == "dollar_band":
            if self.risk_band_max_usd <= 0.0:
                raise ValueError("risk_mode='dollar_band' requires risk_band_max_usd > 0")
            if not 0.0 <= self.risk_band_hold_below_usd < self.risk_band_max_usd:
                raise ValueError("dollar-band hold threshold must be in [0, risk_band_max_usd)")
        if self.risk_mode == "fixed" and self.fixed_risk_usd <= 0.0:
            raise ValueError(
                "risk_mode='fixed' requires fixed_risk_usd > 0, otherwise every "
                "trade would size to min_lot and risk ~$0"
            )
        self.open_manipulation_bars = int(open_manipulation_bars)
        self._session_open_idx: dict[int, int] = {}
        self._ny_manip_confirmed: set[int] = set()
        self.entry_cooldown_bars = int(entry_cooldown_bars)
        # Off forces every exit onto a structural target at least 1R away.
        self.allow_ema_exit = bool(allow_ema_exit)
        self.ema_runner_fraction = float(ema_runner_fraction)
        if not 0.0 <= self.ema_runner_fraction < 1.0:
            raise ValueError("ema_runner_fraction must be in [0, 1)")
        self.reward_mode = str(reward_mode or "dsr").lower()
        # 0 = intensity never holds; entry follows context_direction.
        self.entry_intensity_threshold = float(entry_intensity_threshold)
        # Explicit training behavior, independent of the account policy. 0
        # disables it. At the configured fraction of peak equity, flatten the
        # open position at the market quote and refuse new risk. Stops and
        # targets are not rewritten.
        self.peak_trailing_dd_limit = float(peak_trailing_dd_limit)
        self._peak_dd_fired = False
        # Opt-in agent direction control. False keeps the 5-D overlay layout where the strategy owns the side.
        self.agent_direction_control = bool(agent_direction_control)
        # Conviction band (distance from the neutral 0.5) below which the agent
        # defers to ``strategy.context_direction``. 0.0 means the agent's sign
        # always wins except at exactly neutral.
        self.direction_override_threshold = float(direction_override_threshold)
        self.allow_agent_sl_mode = bool(allow_agent_sl_mode)
        self.sl_mode_defer_threshold = float(sl_mode_defer_threshold)
        self.allow_agent_tp_mode = bool(allow_agent_tp_mode)
        self.tp_mode_defer_threshold = float(tp_mode_defer_threshold)
        self.allow_multi_tp = bool(allow_multi_tp)
        self.tp_breakeven_alpha = float(tp_breakeven_alpha)
        self.allow_simplex = bool(allow_simplex)
        if isinstance(candidate_max_age_bars, bool) or int(candidate_max_age_bars) < 1:
            raise ValueError("candidate_max_age_bars must be a positive integer")
        self.candidate_max_age_bars = int(candidate_max_age_bars)
        self.entry_state_machine = (
            EntryStateMachine(self.candidate_max_age_bars, arm_requires_retest)
            if entry_state_machine
            else None
        )
        self.entry_state_observation = bool(entry_state_machine and entry_state_observation)
        self.observation_schema = build_observation_schema(
            observation_schema_version,
            entry_state_visibility=self.entry_state_observation,
            entry_budget_visibility=self.entry_budget_observation,
        )
        self.observation_age_scale_bars = float(observation_age_scale_bars)
        if self.observation_age_scale_bars <= 0.0:
            raise ValueError("observation_age_scale_bars must be positive")
        self.risk_floor = 0.0 if self.repeated_payout_policy else float(risk_floor)


__all__ = ["RiskEntryInitializationMixin"]
