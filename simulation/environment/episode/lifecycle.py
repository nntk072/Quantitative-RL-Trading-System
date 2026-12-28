from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any, cast

import gymnasium as gym
import numpy as np
import pandas as pd

from decisioning.trade_setup import TradeSetupCandidate
from features.context.trade_setup_candidates import (
    TradeSetupEventIdentity,
    trade_setup_event_identity_record,
)
from market_data.loading.ticks import (
    TickExecutionUnavailable,
    event_keyed_execution_rng,
    resolve_tick_execution_by_deadline,
)
from market_data.transforms.sessions import ny_session_mask
from simulation.contracts import SimulationTransition
from trading.execution import Position
from trading.policy import build_payout_reset_event
from trading.risk import FTMOMidnightSnapshotUnavailable, ftmo_trading_day

from ..action_diagnostics import _empty_decision
from ..entry_diagnostics import _empty_entry_diag
from ..market_view import BarView, FeatureRow
from ..mixin_base import RuntimeMixinBase
from ..sweep_reward import CompositeReward

if TYPE_CHECKING:
    from ..futures_execution import FuturesSimulatorAccountTransition

RESET_START_MODES = ("first_bar", "random_session")


class EpisodeRuntimeMixin(RuntimeMixinBase):
    """Manage reset, bar progression, reward accounting, and episode termination."""

    prev_session: int | None
    _previous_ftmo_day: date | None
    position: Position | None
    _selected_trade_setup: TradeSetupCandidate | None
    _entry_rejection_order_id: str | None
    _selected_trade_setup_event_identity: TradeSetupEventIdentity | None
    _last_action_trade_setup_candidate_id: int | None
    _last_action_trade_setup_eligible: bool | None
    _session_entry_counts: dict[int, int]
    _last_realized_close_pnl: float | None
    _last_realized_close_r: float | None
    _pending_realized_r: float | None
    _futures_simulator_account_transition: FuturesSimulatorAccountTransition | None
    _pending_futures_closed_position: Position | None

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, Any]]:
        """Start a new episode, returning the first observation.

        Clears the account, position, pending order, trade log, diagnostics, reward state and entry
        state machine. The start bar is the first eligible NY bar with a full observation window,
        or a random NY session start in ``random_session`` mode. A manual reset before a terminal
        transition aborts the current episode and discards its open position and episode-local
        ledger; it is not a market close, payout, or account-breach event. Evaluation paths that
        need realized results must reach a configured liquidation boundary before reset.

        Args:
            seed: Seed for the environment's random generator.
            options: Gymnasium reset options, forwarded to ``gym.Env.reset``.

        Returns:
            ``(observation, {})``.
        """
        gym.Env.reset(cast(gym.Env[Any, Any], self), seed=seed, options=options)

        self._ny_pos = self._reset_start_position()
        self.step_idx = int(self._ny_indices[self._ny_pos]) if len(self._ny_indices) else 0
        self.account = self._create_account()
        self._peak_eod_dd_locked = False
        self._peak_dd_fired = False
        self.position: Position | None = None
        self._futures_simulator_account_transition = None
        self._pending_futures_closed_position = None
        self._pending_entry_order: dict[str, Any] | None = None
        self.equity_curve = [self.initial_balance]
        # Wall-clock stamps for each equity_curve point (NY-stepped; not dense M1).
        t0 = self._bar_time(self.step_idx) if len(self._bar_times) else None
        self.equity_times: list[Any] = [t0]
        self.pnl_history = [0.0]
        self.trade_log: list[dict[str, Any]] = []
        self._active_step_execution: dict[str, Any] | None = None
        self._position_sequence = 0
        self._episode_identity = getattr(self, "_episode_identity", 0) + 1
        self._current_decision_id = ""
        self._position_direction_at_decision = 0
        self._position_id_at_decision: str | None = None
        self._pending_order_id_at_decision: str | None = None
        # Step counter within the current episode (0 at reset). Distinct
        # from ``step_idx`` (the absolute bar index); used to enforce
        # ``max_episode_steps`` truncation.
        self.episode_step_count = 0

        self.reward_fn.reset()

        # Non-episodic full-split bookkeeping, used by evaluation and
        # full-split training; unused in risk-terminated training mode.
        self.prev_session: int | None = None
        self._previous_ftmo_day = None
        self.breached_sessions: set[int] = set()
        self.sessions_with_trades: set[int] = set()
        self.all_sessions: set[int] = set()
        self.breach_log: list[str] = []
        self.breach_events: list[dict[str, Any]] = []
        self._year_failed = False
        self._level_crosses: dict[tuple[int, str], Any] = {}
        self._session_entry_counts: dict[int, int] = {}
        self._uncapped_sessions: dict[int, bool] = {}
        self._cooldown_until_bar = -1
        self._last_realized_close_pnl = None
        self._last_realized_close_r = None
        # ``float | None``: an exit with no stampable R leaves this unset rather
        # than NaN, so the annotation must allow more than the None it starts as.
        self._pending_realized_r: float | None = None
        self._opened_this_step = False
        self._selected_sl_anchor = 0.0
        self._selected_entry_execution = "market"
        self._selected_limit_offset_atr = 0.0
        self._selected_limit_ttl_bars = 1
        self._selected_trade_setup = None
        self._selected_trade_setup_event_identity = None
        self._last_action_trade_setup_candidate_id = None
        self._last_action_trade_setup_eligible = None
        self._selected_tp_fraction = 0.0
        self._selected_exit_mode = "structural"
        self._selected_sl_mode = "fixed"
        self._sl_mode_explicit = False
        self._selected_tp_mode = self.tp_mode
        self._tp_mode_explicit = False
        self._selected_tp_selections = (-1.0, -1.0, -1.0)
        self._selected_tp_z = (0.0, 0.0)
        self._decision_action = _empty_decision()
        self._entry_rejection_reason = ""
        self._entry_rejection_decision_id = ""
        self._entry_rejection_order_id = None
        self._ep_start_equity = float(self.initial_balance)
        self._ep_reward_sum = 0.0
        self._entry_diag = _empty_entry_diag(
            self.entry_state_machine is not None, trade_pattern_filter=self.trade_pattern_filter
        )
        self._previous_constraint_ratios = {"daily": 0.0, "max_loss": 0.0, "trailing": 0.0}
        self.cumulative_payouts = 0.0
        self.cycle_count = 1
        self.cycle_successes = 0
        self.cycle_failures = 0
        self.cycle_events: list[dict[str, Any]] = []
        self.payout_events: list[dict[str, Any]] = []
        self._last_requested_risk_usd = 0.0
        self._last_approved_risk_usd = 0.0
        self._last_execution_reserve_usd = 0.0
        self._payout_withdrawn_this_step = 0.0

        if self.entry_state_machine is not None:
            self.entry_state_machine.reset()

        obs = self._get_observation()
        return obs, {}

    def _step_untraced(
        self,
        action: int | float | np.ndarray[Any, Any],
    ) -> SimulationTransition[dict[str, np.ndarray[Any, Any]]]:
        """Execute one environment step through explicit semantic stages.

        Stages: advance the market and mark to market, resolve a due or expiring resting order,
        decode and gate the action, enforce step constraints, execute the action, record accounting
        and reward, update the entry funnel, build step info, and resolve the episode end. The
        decision uses the observation that ends at the completed decision bar; fills use the next
        bar's quote (shifted by ``fill_latency_bars`` for entries). When the data is already
        exhausted it returns a truncated transition with zero reward.

        Args:
            action: Action in the active action space.

        Returns:
            Transition holding the next observation, reward, terminated and truncated flags, and info.
        """
        if self.step_idx >= self._n_bars or self._ny_pos >= len(self._ny_indices):
            return SimulationTransition(self._get_observation(), 0.0, False, True, {})

        # Episode-scoped and deterministic: one ID per action boundary, including
        # abstentions and rejected actions. It does not affect action decoding.
        self._current_decision_id = f"e{self._episode_identity}:d{self.episode_step_count + 1}"

        bar = self._bar_at(self.step_idx)
        feat_row = self._feature_row_at(self.step_idx)
        bar_time = self._bar_time(self.step_idx)
        step_trade_log_start = len(self.trade_log)
        breach_event_count_before = len(self.breach_events)
        entry_diag_before = dict(self._entry_diag)
        session_id = (
            int(self._session_ids_arr[self.step_idx]) if self._session_ids_arr is not None else 0
        )
        self._last_realized_close_pnl = None
        self._last_realized_close_r = None
        self._pending_realized_r = None
        self._opened_this_step = False
        self._trigger_requested_this_step = False

        next_market_idx = self.step_idx + 1
        market_fill_idx = min(next_market_idx, self._n_bars - 1)
        fill_idx = self.step_idx + 1
        if self.fill_latency_bars > 0:
            target_ny_pos = self._ny_pos + 1 + self.fill_latency_bars
            fill_idx = (
                int(self._ny_indices[target_ny_pos])
                if target_ny_pos < len(self._ny_indices)
                else self._n_bars
            )
        action_fill_time = self._bar_time(fill_idx) if fill_idx < self._n_bars else bar_time
        entry_fill_time = (
            self._bar_time(market_fill_idx)
            if market_fill_idx < self._n_bars
            else bar_time + pd.Timedelta(minutes=self._minutes_per_step)
        )
        fill_time = (
            self._bar_time(market_fill_idx)
            if market_fill_idx < self._n_bars
            else bar_time + pd.Timedelta(minutes=self._minutes_per_step)
        )
        self._active_step_execution = None

        fill_bid, fill_ask, _ = self._progress_market(
            bar, feat_row, bar_time, session_id, market_fill_idx
        )
        if self._active_step_execution is not None:
            quote = self._active_step_execution["quote"]
            fill_bid, fill_ask = quote.bid, quote.ask
        elif market_fill_idx < self._n_bars:
            entry_fill_bid, entry_fill_ask = self._bar_open_quote(self._bar_at(market_fill_idx))
        else:
            entry_fill_bid, entry_fill_ask = fill_bid, fill_ask

        pending_order = self._pending_entry_order
        pending_due = bool(
            pending_order is not None
            and pending_order.get("order_type") != "limit"
            and int(pending_order["fill_idx"]) == market_fill_idx
        )
        if pending_order is not None and pending_order.get("order_type") == "limit":
            current_interval_end = bar_time + pd.Timedelta(minutes=self._minutes_per_step)
            cancel_reason = None
            if self.block_overnight and self._is_ny_session_boundary():
                cancel_reason = "session_end_before_limit_fill"
            elif self.block_overnight and int(pending_order["session_id"]) != session_id:
                cancel_reason = "session_changed_before_limit_fill"
            else:
                limit_fill = pending_order.get("fill_quote")
                if (
                    limit_fill is not None
                    and pd.Timestamp(limit_fill.tick_time) <= current_interval_end
                ):
                    pending_due = True
                    entry_fill_bid, entry_fill_ask = float(limit_fill.bid), float(limit_fill.ask)
                    entry_fill_time = pd.Timestamp(limit_fill.tick_time)
                    self._active_step_execution = {
                        "quote": limit_fill,
                        "metadata": {
                            "order_type": "limit",
                            "limit_price": float(pending_order["limit_price"]),
                            "order_submission_time": pd.Timestamp(limit_fill.order_time),
                            "execution_order_time": pd.Timestamp(limit_fill.order_time),
                            "execution_arrival_time": pd.Timestamp(limit_fill.arrival_time),
                            "execution_latency_ns": int(limit_fill.latency_ns),
                            "actual_tick_time": pd.Timestamp(limit_fill.tick_time),
                            "fill_quote_source": "tick",
                        },
                    }
                elif pd.Timestamp(pending_order["expiry_time"]) <= current_interval_end:
                    cancel_reason = "limit_ttl_expired"
            if cancel_reason is not None:
                self._pending_entry_order = None
                self.trade_log.append(
                    {
                        "type": "order_cancel",
                        "order_id": pending_order["order_id"],
                        "order_type": "limit",
                        "reason": cancel_reason,
                        "decision_id": pending_order["decision_id"],
                        "session_id": int(session_id),
                        "decision_time": pending_order["decision_time"],
                        "trade_setup_candidate_id": (
                            pending_order.get("selected", {})
                            .get("_selected_trade_setup")
                            .candidate_id
                            if pending_order.get("selected", {}).get("_selected_trade_setup")
                            is not None
                            else None
                        ),
                        **trade_setup_event_identity_record(
                            pending_order.get("selected", {}).get(
                                "_selected_trade_setup_event_identity"
                            )
                        ),
                        "decision_bar_time": pending_order["decision_bar_time"],
                        "order_submission_time": pending_order["order_submission_time"],
                        "expiry_time": pending_order["expiry_time"],
                        "limit_price": pending_order["limit_price"],
                        "time": current_interval_end,
                    }
                )
            pending_order = self._pending_entry_order
            pending_due = pending_due and pending_order is not None
        self._position_direction_at_decision = (
            0 if self.position is None else int(self.position.direction)
        )
        self._position_id_at_decision = (
            None if self.position is None else str(self.position.position_id)
        )
        self._pending_order_id_at_decision = (
            None
            if self._pending_entry_order is None
            else str(self._pending_entry_order["order_id"])
        )
        (
            entry_machine,
            entry_state_for_action,
            discrete_action,
            risk_frac,
            rr_ratio,
            _tp_mode,
            entry_candidate,
        ) = self._prepare_action_intent(
            action, feat_row, bar_time, session_id, fill_idx, pending_order
        )
        done, truncated, session_blocked, peak_dd_block = self._enforce_step_constraints(
            bar,
            feat_row,
            bar_time,
            session_id,
            fill_bid,
            fill_ask,
            fill_time,
            pending_due,
            entry_fill_bid,
            entry_fill_ask,
            entry_fill_time,
            market_fill_idx,
        )
        self._execute_step_action(
            action,
            discrete_action,
            risk_frac,
            rr_ratio,
            bar,
            feat_row,
            bar_time,
            session_id,
            fill_idx,
            action_fill_time,
            fill_bid,
            fill_ask,
            fill_time,
            entry_fill_bid,
            entry_fill_ask,
            entry_fill_time,
            market_fill_idx,
            entry_candidate,
            done,
            pending_due,
            session_blocked,
            peak_dd_block,
        )
        if entry_machine is not None and self._opened_this_step:
            entry_machine.mark_position_opened()
        done, valuation_time, _pnl_step, reward, reward_parts = self._record_step_accounting(
            bar,
            feat_row,
            bar_time,
            step_trade_log_start,
            done,
            truncated,
            hard_breach=len(self.breach_events) > breach_event_count_before,
        )
        entry_funnel = self._update_entry_funnel(feat_row, entry_machine, entry_diag_before)
        obs, close_reason, info = self._build_step_info(
            bar,
            feat_row,
            bar_time,
            valuation_time,
            reward_parts,
            entry_funnel,
            entry_machine,
            entry_state_for_action,
            discrete_action,
            done,
        )
        observation, final_reward, terminated, truncated, final_info = self._resolve_step_end(
            action,
            discrete_action,
            risk_frac,
            entry_machine,
            valuation_time,
            close_reason,
            reward,
            reward_parts,
            obs,
            info,
            done,
            truncated,
        )
        return SimulationTransition(
            observation,
            float(final_reward),
            bool(terminated),
            bool(truncated),
            final_info,
        )

    def _progress_market(
        self,
        bar: BarView,
        feat_row: FeatureRow | pd.Series,
        bar_time: Any,
        session_id: int,
        fill_idx: int,
    ) -> tuple[float, float, None]:
        """Advance market state for the current bar.

        Tracks liquidity-level crossings (close strictly beyond a London or Asian high or low),
        updates session bookkeeping and daily resets, marks open positions to market, computes the
        next-bar open fill quote, and force-closes positions at session boundaries when
        ``block_overnight`` is enabled.

        Args:
            bar: Current market bar.
            feat_row: Feature values for the current bar.
            bar_time: Start time of the current bar.
            session_id: Session id of the current bar.
            fill_idx: Bar index whose open prices the scheduled fills.

        Returns:
            ``(fill_bid, fill_ask, None)``; the third element is retained for API compatibility and
            is not consumed by the caller.

        Raises:
            FTMOMidnightSnapshotUnavailable: If a position is open when the Prague-midnight daily
                reset falls due, since no verified midnight snapshot exists.
            TickExecutionUnavailable: If tick execution is required for the session-end close and
                there is no tick book or no executable tick before the close deadline.
        """
        price = float(bar.close)
        for level_name, level_value in (
            ("london_high", feat_row.get("london_high", float("nan"))),
            ("asian_high", feat_row.get("asian_high", float("nan"))),
            ("london_low", feat_row.get("london_low", float("nan"))),
            ("asian_low", feat_row.get("asian_low", float("nan"))),
        ):
            level_value = float(level_value)
            key = (session_id, level_name)
            if key in self._level_crosses or not np.isfinite(level_value):
                continue
            crossed = level_name.endswith("high") and price > level_value
            crossed = crossed or (level_name.endswith("low") and price < level_value)
            if crossed:
                self._level_crosses[key] = bar_time

        self.all_sessions.add(session_id)
        if self.trading_policy.daily_loss_reset_source == "prague_midnight":
            current_day = ftmo_trading_day(pd.Timestamp(bar_time))
            if self._previous_ftmo_day is not None and current_day != self._previous_ftmo_day:
                if self.position is not None:
                    raise FTMOMidnightSnapshotUnavailable(
                        "open position crossed FTMO midnight without a verified midnight "
                        "balance/equity snapshot"
                    )
                self.account.reset_daily()
            self._previous_ftmo_day = current_day
        elif self.prev_session is not None and session_id != self.prev_session:
            self.account.reset_daily()
        self.prev_session = session_id

        bid, ask = self._bar_quote(bar)
        if self.position is not None:
            self.broker.mark_to_market(self.account, self.position, (bid, ask))

        if fill_idx < self._n_bars:
            # Guardrail and scheduled exits execute at the next bar's open,
            # matching action fills and the event-driven backtest. Using the
            # next bar close here leaks prices from after the recorded fill time.
            fill_bid, fill_ask = self._bar_open_quote(self._bar_at(fill_idx))
        else:
            fill_bid, fill_ask = bid, ask

        if self.block_overnight and self.position is not None and self._is_ny_session_boundary():
            eod_quote = (bid, ask)
            eod_fill_time = bar_time + pd.Timedelta(minutes=self._minutes_per_step)
            eod_deadline = eod_fill_time
            execution_meta: dict[str, Any] = {}
            if (
                getattr(self, "tick_execution_required", False)
                or getattr(self, "randomized_fill_latency_ms", 0.0) > 0
            ):
                if self._tickbook is None:
                    raise TickExecutionUnavailable("tick-only execution requires a TickBook")
                execution = resolve_tick_execution_by_deadline(
                    self._tickbook,
                    bar_time,
                    eod_deadline,
                    event_keyed_execution_rng(
                        int(self.np_random_seed),
                        f"scheduled_session_close:{pd.Timestamp(bar_time).value}",
                    ),
                    max_latency_ns_exclusive=int(self.randomized_fill_latency_ms * 1_000_000),
                    max_quote_wait_ns=None,
                )
                if execution is None:
                    raise TickExecutionUnavailable(
                        "no executable tick between order submission and scheduled session close "
                        f"before deadline {eod_deadline}"
                    )
                eod_quote = (execution.bid, execution.ask)
                eod_fill_time = execution.tick_time
                execution_meta = {
                    "order_submission_time": execution.order_time,
                    "execution_order_time": execution.order_time,
                    "execution_arrival_time": execution.arrival_time,
                    "execution_latency_ns": execution.latency_ns,
                    "actual_tick_time": execution.tick_time,
                    "fill_quote_source": "tick",
                }
            elif self._active_step_execution is not None:
                execution = self._active_step_execution["quote"]
                eod_quote = (execution.bid, execution.ask)
                eod_fill_time = execution.tick_time
            pnl, fill_price = self._close_at_quote(
                self.position,
                eod_quote,
                tick_fill=True,
            )
            record = {
                "type": "eod_close",
                "pnl": pnl,
                "price": fill_price,
                "reason": "session_end",
                "bar": self.step_idx,
                "time": bar_time,
                "order_submission_time": bar_time,
                "fill_time": eod_fill_time,
                "equity": self.account.equity,
                **execution_meta,
            }
            self._stamp_exit(record, fill_price)
            self.trade_log.append(record)
            self.position = None
            self.sessions_with_trades.add(session_id)
            self._note_close(pnl)

        return fill_bid, fill_ask, None

    def _handle_repeated_payout(self, event_time: Any) -> bool:
        """Record a flat realized payout success; reset capital only for continued evaluation.

        Does nothing unless repeated-payout mode is on and no position is open. On a payout the
        event is logged, the withdrawn amount is stored for this step's PnL, and the operating
        balance is reset.

        Args:
            event_time: Time stamped on the payout event.

        Returns:
            ``True`` when an episodic run should terminate after the payout; ``False`` otherwise
            (non-episodic runs start the next cycle instead).
        """
        if not self.repeated_payout_policy or self.position is not None:
            return False
        event = build_payout_reset_event(
            balance=self.account.balance,
            policy=self.trading_policy,
            cycle=self.cycle_count,
            event_time=event_time,
            max_drawdown_mode=self.guardrails.max_drawdown_mode,
        )
        if event is None:
            return False
        payout = float(event["payout"])
        self.cumulative_payouts += payout
        self.cycle_successes += 1
        self.payout_events.append(dict(event))
        self.cycle_events.append({**event, "outcome": "success"})
        self.trade_log.append(dict(event))
        self._payout_withdrawn_this_step = payout
        self.account.reset_operating_balance(
            float(event["balance_after_reset"]),
            max_drawdown_mode=self.guardrails.max_drawdown_mode,
        )
        if self.episodic:
            return True
        self.cycle_count += 1
        return False

    def _calculate_reward(
        self,
        pnl_step: float,
        bar: BarView,
        feat_row: FeatureRow | pd.Series,
        done: bool,
        truncated: bool,
        hard_breach: bool = False,
    ) -> float:
        """Compute the step reward from PnL and market state.

        Delegates to the active reward implementation (DSR or composite) with the matching
        keyword arguments. Survival mode returns ``0.0`` here; its outcome reward is assigned at
        episode end.

        Args:
            pnl_step: Equity change of this step in account currency, including any payout withdrawn.
            bar: Current market bar.
            feat_row: Feature values for the current bar.
            done: Whether the episode terminated on this step.
            truncated: Whether the episode was truncated on this step.
            hard_breach: Whether a new hard risk event occurred on this transition.

        Returns:
            The step reward.
        """
        if self.reward_mode == "survival":
            return 0.0

        daily_loss = float(self.account.canonical_daily_loss())
        # Elapsed session time in minutes. Derived from the bar spacing rather
        # than assumed, because the sweep time-decay term is a linear penalty
        # in this value and a wrong factor dominates the whole reward.
        minutes_since_open = max(0, self.step_idx - self.ny_session_start_idx) * (
            self._minutes_per_step
        )

        reward_kwargs: dict[str, Any] = {
            "daily_loss": daily_loss,
            "daily_loss_limit": self.guardrails.daily_limit_for(self.account),
            "soft_daily_loss_limit": self.guardrails.soft_daily_limit_for(self.account),
            "loss_from_initial": float(self.account.loss_from_initial()),
            "soft_max_loss_limit": self.guardrails.soft_max_loss_limit_for(self.account),
            "max_loss_limit": self.guardrails.max_loss_limit_for(self.account),
            "trailing_dd": float(self.account.trailing_drawdown_pct()),
            "soft_trailing_dd_limit": self.guardrails.soft_trailing_dd_limit,
            "trailing_dd_limit": self.guardrails.trailing_dd_limit,
            "initial_balance": self.initial_balance,
            # Year-fail is terminated (done) with truncated=False.
            "breach": bool(done and not truncated),
            "realized_close_pnl": self._last_realized_close_pnl,
            "realized_r": self._last_realized_close_r,
            "equity": float(self.account.equity),
        }
        if self.reward_mode == "equity_log_growth":
            reward_kwargs["previous_equity"] = float(self.equity_curve[-2])
        elif self.reward_mode == "equity_log_growth_drawdown":
            daily_anchor = float(self.account.session_start_equity)
            reward_session_id = int(self._current_session_id())
            reward_kwargs.update(
                {
                    "previous_equity": float(self.equity_curve[-2]),
                    "peak_drawdown_pct": float(self.account.trailing_drawdown_pct()) * 100.0,
                    "daily_drawdown_pct": (
                        daily_loss / daily_anchor * 100.0 if daily_anchor > 0.0 else 0.0
                    ),
                    "hard_breach": bool(hard_breach),
                    "session_id": reward_session_id,
                    "session_entry_count": int(
                        self._session_entry_counts.get(reward_session_id, 0)
                    ),
                }
            )

        if self.use_sweep_reward and isinstance(self.reward_fn, CompositeReward):
            position_changed = (
                self.position is not None
                and len(self.trade_log) > 0
                and self.trade_log[-1].get("type") in ("open", "close")
            )
            reward_kwargs.update(
                {
                    "cost": 0.0,
                    "price": float(bar.close),
                    "london_high": float(feat_row.get("london_high", float("nan"))),
                    "london_low": float(feat_row.get("london_low", float("nan"))),
                    "asian_high": float(feat_row.get("asian_high", float("nan"))),
                    "asian_low": float(feat_row.get("asian_low", float("nan"))),
                    "minutes_since_open": float(minutes_since_open),
                    "position_changed": bool(position_changed),
                }
            )

        if (self.strategy_actions and isinstance(self.reward_fn, CompositeReward)) and getattr(
            self.reward_fn, "strategy_reward", None
        ) is not None:
            pos_dir = 0
            in_ifvg = False
            if self.position is not None:
                pos_dir = int(self.position.direction)
                in_ifvg = (
                    float(feat_row.get("price_in_ifvg_bull", 0.0)) > 0
                    if pos_dir == 1
                    else float(feat_row.get("price_in_ifvg_bear", 0.0)) > 0
                )
            reward_kwargs["strategy_context"] = {
                "position_changed": bool(self._opened_this_step),
                "direction": pos_dir,
                "in_ifvg": in_ifvg,
                "manipulation_active": (float(feat_row.get("po3_manipulation_active", 0.0)) > 0),
                "manipulation_end": (float(feat_row.get("po3_manipulation_end", 0.0)) > 0),
                "distribution_phase": (float(feat_row.get("po3_distribution", 0.0)) > 0),
                "liquidity": (
                    self.strategy.entry_liquidity(feat_row, pos_dir)
                    if pos_dir != 0 and hasattr(self.strategy, "entry_liquidity")
                    else True
                ),
                "in_gap": (
                    self.strategy.entry_gap(feat_row, pos_dir)
                    if pos_dir != 0 and hasattr(self.strategy, "entry_gap")
                    else in_ifvg
                ),
                "entry_setup": (
                    self.strategy.entry_setup(feat_row, pos_dir)
                    if pos_dir != 0 and hasattr(self.strategy, "entry_setup")
                    else False
                ),
                "distribution_after_ifvg": (
                    self.strategy.distribution_ready(feat_row, pos_dir)
                    if pos_dir != 0 and hasattr(self.strategy, "distribution_ready")
                    else False
                ),
                "sweep_high": float(feat_row.get("sweep_high", 0.0)) > 0,
                "sweep_low": float(feat_row.get("sweep_low", 0.0)) > 0,
                "sweep_high_reclaimed": float(feat_row.get("sweep_high_reclaimed", 0.0)) > 0,
                "sweep_low_reclaimed": float(feat_row.get("sweep_low_reclaimed", 0.0)) > 0,
                "bos_up": float(feat_row.get("bos_up", 0.0)) > 0,
                "bos_down": float(feat_row.get("bos_down", 0.0)) > 0,
            }

        return float(self.reward_fn(pnl_step, **reward_kwargs))

    def _reset_start_position(self) -> int:
        """Position in ``_ny_indices`` where the next episode starts.

        ``first_bar`` returns the first NY bar with a full observation window. ``random_session``
        draws, from ``self.np_random``, one of that bar and the later NY session starts (positions
        where the next NY index jumps, as in ``_is_ny_session_boundary``). Only past bars enter the
        observation, so a later start reads no future data.

        Returns:
            Index into ``_ny_indices``.
        """
        ny = np.asarray(self._ny_indices)
        first = int(np.searchsorted(ny, self.obs_window, side="left"))
        if first >= len(ny):
            return max(0, len(ny) - 1)
        if getattr(self, "reset_start_mode", "first_bar") != "random_session":
            return first
        jumps = np.flatnonzero(ny[first + 1 :] > ny[first:-1] + 1) + first + 1
        candidates = np.concatenate(([first], jumps))
        return int(candidates[int(self.np_random.integers(len(candidates)))])

    def _resolve_ny_indices(self, bars: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Return the absolute indices of NY tradable bars, or all bars if none match.

        Uses the ``session`` column when present, otherwise the configured session window.

        Args:
            bars: Market bars.

        Returns:
            Integer array of bar positions.

        Raises:
            ValueError: If strict research eligibility is set and no NY bars exist.
        """
        if "session" in bars.columns:
            mask = bars["session"].eq("ny").to_numpy()
        else:
            mask = ny_session_mask(
                pd.DatetimeIndex(bars.index),
                self._session_start,
                self._session_end,
                session_tz=self._session_timezone,
                source_clock_model=self._source_clock_model,
            ).to_numpy()
        ny = np.flatnonzero(mask)
        if ny.size == 0:
            if self.strict_research_eligibility:
                raise ValueError("Strict research eligibility: no eligible NY session bars")
            ny = np.arange(len(bars), dtype=int)
        return ny

    def _is_ny_session_boundary(self) -> bool:
        """Return whether the current bar is the last NY bar of a session.

        True when the next NY index jumps by more than one bar, and on the final eligible bar.

        Returns:
            ``True`` on a session boundary; ``False`` otherwise and when there are no NY bars.
        """
        if self._ny_pos + 1 >= len(self._ny_indices):
            # The final eligible bar is also the end of the available session.
            return bool(len(self._ny_indices))
        return int(self._ny_indices[self._ny_pos + 1]) > int(self.step_idx) + 1

    def _next_observation_rebuilds(self) -> bool:
        """Predict whether ``_advance_ny_step`` leaves a bar to observe.

        Mirrors the advance: at the last NY bar ``step_idx`` becomes ``cur + 1``,
        otherwise the next NY bar index. The step end then rebuilds the
        observation exactly when that next position is still inside the data.

        Returns:
            True when the post-advance observation will be rebuilt.
        """
        next_pos = int(self._ny_pos) + 1
        n_ny = len(self._ny_indices)
        next_step = int(self.step_idx) + 1 if next_pos >= n_ny else int(self._ny_indices[next_pos])
        return next_pos < n_ny and next_step < self._n_bars

    def _advance_ny_step(self) -> None:
        """Move to the next NY bar, replaying skipped bars on an overnight hold."""
        cur = int(self.step_idx)
        if self._ny_pos + 1 >= len(self._ny_indices):
            self.step_idx = cur + 1
            self._ny_pos += 1
            return
        nxt = int(self._ny_indices[self._ny_pos + 1])
        if nxt > cur + 1 and self.position is not None and not self.block_overnight:
            bar = self._bar_at(cur)
            bid, ask = self._bar_quote(bar)
            self._apply_position_guards(
                bar,
                self._bar_time(cur),
                bid,
                ask,
                eod=True,
                feat_row=self._feature_row_at(cur),
                bar_idx=cur,
                fill_time=self._bar_time(cur) + pd.Timedelta(minutes=self._minutes_per_step),
            )
            self._replay_skipped_bars(cur + 1, nxt)
        self._ny_pos += 1
        self.step_idx = nxt

    def _replay_skipped_bars(self, start: int, end: int) -> None:
        """Mark to market and check stops, targets and age on bars the agent does not step.

        Stops as soon as the position closes.

        Args:
            start: First bar index replayed.
            end: Index one past the last replayed bar.
        """
        for i in range(start, end):
            if self.position is None:
                break
            bar = self._bar_at(i)
            bid, ask = self._bar_quote(bar)
            self._check_sl_tp(bar, bid, ask, bar_idx=i)
            if self.position is None:
                break
            self.broker.mark_to_market(self.account, self.position, (bid, ask))
            self._apply_position_guards(
                bar,
                self._bar_time(i),
                bid,
                ask,
                eod=False,
                feat_row=self._feature_row_at(i),
                bar_idx=i,
                fill_time=self._bar_time(i) + pd.Timedelta(minutes=self._minutes_per_step),
            )
