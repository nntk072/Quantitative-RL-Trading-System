from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from simulation.entry_state import EntryCandidate
from trading.orders import target_menu
from trading.risk import stop_loss_risk_usd

from ..market_view import FeatureRow
from ..mixin_base import RuntimeMixinBase


class PositionOpenRuntimeMixin(RuntimeMixinBase):
    """Open positions after checking entry geometry, sizing, and costs."""

    _position_sequence: int

    def _initialize_open_position(
        self,
        discrete_action: int,
        risk_frac: float,
        rr_ratio: float,
        entry_price: float,
        sl_price: float | None,
        tp_price: float | None,
        placed: Any,
        feat_row: FeatureRow | pd.Series,
        fill_time: Any,
        session_id: int,
        entry_candidate: EntryCandidate | None,
        bar_time: Any,
        signal_bar_idx: int | None,
    ) -> tuple[str | None, float, int, pd.Timestamp]:
        """Populate the freshly opened position's identity, levels and exit configuration.

        Assigns the position id, planned risk, stop and target levels (from the placed structural
        exits, or from the requested reward-to-risk ratio), stop and target modes, excursion
        counters, entry ATR and entry swing references. Direction-only actions fix both modes and
        store no entry swings. Increments the session entry count for strategy actions and marks the
        step as having opened a position. Mutates ``self.position``.

        Args:
            discrete_action: Decoded direction, ``1`` or ``-1``.
            risk_frac: Risk fraction used for sizing.
            rr_ratio: Requested reward-to-risk ratio; unused when structural exits were placed.
            entry_price: Price at which the position was opened.
            sl_price: Stop price, or ``None`` without a stop.
            tp_price: Primary target price, or ``None``.
            placed: Placed structural exits, or ``None`` for the plain ratio path.
            feat_row: Feature row of the decision bar.
            fill_time: Time of the entry fill.
            session_id: Session id of the decision bar.
            entry_candidate: Entry candidate that triggered the entry, if any.
            bar_time: Start time of the decision bar.
            signal_bar_idx: Bar index of the signal; the current step when ``None``.

        Returns:
            ``(entry_level, sweep_delay_seconds, signal_bar, signal_time)``; the delay is NaN when no
            level crossing matched.
        """
        assert self.position is not None
        self._entry_diag["opened"] += 1
        self._position_sequence += 1
        self.position.position_id = f"e{self._episode_identity}:p{self._position_sequence}"
        self.position.origin_decision_id = self._current_decision_id
        self.position.initial_size = float(self.position.size)
        selected_setup = self._selected_trade_setup if self.trade_setup_actions else None
        if selected_setup is not None:
            self.position.trade_setup_candidate_id = int(selected_setup.candidate_id)
            self.position.trade_setup_schema_version = self.action_schema.version
            self.position.trade_setup_decision_time = pd.Timestamp(
                cast(Any, bar_time)
            ) + pd.Timedelta(minutes=self._minutes_per_step)
            self.position.primary_idea = str(selected_setup.idea or "")
            self.position.primary_setup_timeframe = str(selected_setup.setup_timeframe or "")
        self.position.sl_price = sl_price
        self.position.sl_initial_price = sl_price
        self.position.breakeven_done = False
        if sl_price is not None:
            # Loss in account currency if the structural stop fills.
            # The intraday adverse guard uses this as its floor so
            # sizing and the guard cannot disagree.
            self.position.planned_risk_usd = stop_loss_risk_usd(
                entry_price - float(sl_price),
                float(self.position.size),
                self.contract_size,
                self.cost_model.point_value,
            )
        self.position.tp_price = tp_price
        self.position.risk_frac = risk_frac
        if placed is not None:
            self.position.sl_ref = placed.sl_ref
            self.position.tp_ref = placed.tp_ref
            self.position.planned_rr = placed.planned_rr
            self.position.exit_mode = placed.exit_mode
            self.position.sl_buffer = placed.sl_buffer
            self.position.manipulation = placed.manipulation
            self.position.n_sl = placed.n_sl
            self.position.n_tp = placed.n_tp
            assert placed.sl_price is not None
            self.position.stop_distance = abs(entry_price - float(placed.sl_price))
            # planned_rr is the structural ratio. rr_ratio stays empty.
            self.position.rr_ratio = None
            self.position.tp1_price = placed.tp1_price
            self.position.tp2_price = placed.tp2_price
            self.position.tp3_price = placed.tp3_price
            self.position.tp1_ref = placed.tp1_ref
            self.position.tp2_ref = placed.tp2_ref
            self.position.tp3_ref = placed.tp3_ref
            self.position.tp_lot_fractions = placed.tp_lot_fractions
            self.position.ema_runner_fraction = placed.ema_runner_fraction
            self.position.tp_initial_price = (
                placed.tp3_price if placed.tp3_price is not None else placed.tp_price
            )
        else:
            self.position.rr_ratio = rr_ratio
            self.position.tp3_price = tp_price
            self.position.tp_initial_price = tp_price
            self.position.tp_lot_fractions = (1.0,)
            if not self.direction_only_actions and feat_row is not None and tp_price is not None:
                try:
                    sl_d = abs(entry_price - float(sl_price)) if sl_price is not None else 0.0
                    targets = target_menu(
                        direction=discrete_action,
                        entry_price=entry_price,
                        row=feat_row,
                        stop_dist=sl_d,
                        max_tp_distance=float("inf"),
                        rr_bounds=None,
                        htf=self._target_timeframes,
                    )
                    if targets:
                        self.position.entry_tp_ref_price = float(targets[0][1])
                        self.position.tp_ref = str(targets[0][0])
                        self.position.tp3_ref = str(targets[0][0])
                except Exception:
                    pass
        self.position.tp_initial_size = float(self.position.size)
        self.position.tp_mode = self._selected_tp_mode
        self.position.tp_mode_overridden = self._tp_mode_explicit
        self.position.tp_breakeven_done = False
        self.position.tp_hit_mask = 0
        self.position.entry_timestamp = fill_time
        atr_val = feat_row.get("atr_5", feat_row.get("atr", np.nan))
        self.position.entry_atr = (
            float(atr_val) if pd.notna(atr_val) and float(atr_val) > 0 else 1.0
        )
        if placed is not None and placed.sl_ref == "sl_reference":
            ref = None
            if hasattr(self.strategy, "sl_reference"):
                ref = self.strategy.sl_reference(direction=discrete_action, row=feat_row)
            self.position.entry_sl_ref_price = (
                float(ref) if ref is not None and np.isfinite(float(ref)) else None
            )
        if self.direction_only_actions:
            self.position.entry_last_swing_low = None
            self.position.entry_last_swing_high = None
        else:
            try:
                self.position.entry_last_swing_high = float(feat_row["last_swing_high"])
            except (KeyError, TypeError, ValueError):
                self.position.entry_last_swing_high = None
            try:
                self.position.entry_last_swing_low = float(feat_row["last_swing_low"])
            except (KeyError, TypeError, ValueError):
                self.position.entry_last_swing_low = None
        # Structural exits: the stop stays where the trade was opened (no breakeven, no trail).
        stop_fixed = self.direction_only_actions or (
            getattr(self.strategy, "min_reward_risk", None) is not None
        )
        self.position.sl_mode = "fixed" if stop_fixed else self._selected_sl_mode
        self.position.sl_mode_overridden = stop_fixed or self._sl_mode_explicit
        if self.direction_only_actions:
            self.position.tp_mode = "fixed"
            self.position.tp_mode_overridden = True
        self.position.best_favorable = 0.0
        self.position.last_progress_favorable = 0.0
        self.position.stale_counter = 0
        self.position.mfe = 0.0
        self.position.mae = 0.0
        if self.entry_rules_active:
            self._session_entry_counts[session_id] = (
                self._session_entry_counts.get(session_id, 0) + 1
            )
        if entry_candidate is not None:
            self.position.entry_setup_types = entry_candidate.setup_types
            self.position.entry_origin_bar = entry_candidate.origin_bar
        entry_level, cross_time = self._matched_entry_level(session_id, discrete_action)
        sweep_delay = (
            float("nan")
            if cross_time is None
            else float(
                (
                    pd.Timestamp(cast(Any, bar_time)) - pd.Timestamp(cast(Any, cross_time))
                ).total_seconds()
            )
        )
        self._opened_this_step = True
        signal_bar = self.step_idx if signal_bar_idx is None else int(signal_bar_idx)
        signal_time = pd.Timestamp(cast(Any, bar_time)) + pd.Timedelta(
            minutes=self._minutes_per_step
        )
        return entry_level, sweep_delay, signal_bar, signal_time
