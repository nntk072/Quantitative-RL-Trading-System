from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from simulation.entry_candidate_mask import pattern_stop_filter
from trading.orders import place_strategy_order
from trading.risk import compute_sl_tp_long, compute_sl_tp_short

from ..market_view import FeatureRow
from ..mixin_base import RuntimeMixinBase
from .context_cache import cached_entry_idea_context


class EntryOrderRuntimeMixin(RuntimeMixinBase):
    """Construct entry levels from the action, risk budget, and market row."""

    def _build_entry_levels(
        self,
        discrete_action: int,
        risk_frac: float,
        rr_ratio: float,
        feat_row: FeatureRow | pd.Series,
        fill_bid: float,
        fill_ask: float,
        entry_reference_price: float | None = None,
    ) -> tuple[float, float | None, float | None, float, bool, Any]:
        """Build entry price, stop, target and lots for an entry.

        The entry price is the ask for longs and the bid for shorts, or ``entry_reference_price``
        when given. With strategy actions the stop and target come from structural order
        placement and an invalid placement rejects the entry. Direction-only actions use an ATR
        stop. Otherwise the last confirmed swing low (longs) or high (shorts) is the stop reference,
        and no levels are produced when it is missing or on the wrong side of the entry.

        Args:
            discrete_action: Entry direction, ``1`` long or ``-1`` short.
            risk_frac: Decoded risk fraction used for sizing.
            rr_ratio: Reward-to-risk ratio or target fraction.
            feat_row: Feature values for the decision bar.
            fill_bid: Bid at the fill.
            fill_ask: Ask at the fill.
            entry_reference_price: Intended pending-order price used for stop placement and risk
                sizing when the actual fill is improved.

        Returns:
            ``(entry_price, sl_price, tp_price, lots, has_levels, placed)``; ``has_levels`` is
            ``False`` when no valid levels exist, and ``placed`` is the structural placement or ``None``.

        Raises:
            ValueError: If the entry price is not finite and positive.
        """
        sl_price = None
        tp_price = None

        last_swing_low = (
            float(feat_row["last_swing_low"])
            if not self.direction_only_actions
            and "last_swing_low" in feat_row.index
            and np.isfinite(float(feat_row["last_swing_low"]))
            else np.nan
        )
        last_swing_high = (
            float(feat_row["last_swing_high"])
            if not self.direction_only_actions
            and "last_swing_high" in feat_row.index
            and np.isfinite(float(feat_row["last_swing_high"]))
            else np.nan
        )

        entry_price = (
            float(fill_ask if discrete_action == 1 else fill_bid)
            if entry_reference_price is None
            else float(entry_reference_price)
        )
        if not np.isfinite(entry_price) or entry_price <= 0.0:
            raise ValueError("entry_reference_price must be finite and positive")

        has_levels = False
        placed = None
        if self.strategy_actions:
            entry_context = cached_entry_idea_context(self, feat_row, discrete_action)
            selected_trade_setup = self._selected_trade_setup if self.trade_setup_actions else None
            timeframe_floor = (
                str(selected_trade_setup.setup_timeframe)
                if selected_trade_setup is not None
                else str(entry_context["stop_timeframe_floor"])
            )
            sd_timeframes = (
                (str(selected_trade_setup.setup_timeframe),)
                if selected_trade_setup is not None
                and str(selected_trade_setup.idea) == "standard_deviation"
                else tuple(entry_context["standard_deviation_timeframes"])
            )

            placed = place_strategy_order(
                self.strategy,
                direction=discrete_action,
                entry_price=entry_price,
                feat_row=feat_row,
                min_dist=self._min_sl_distance(feat_row),
                sl_fraction=float(self._selected_sl_anchor),
                tp_fraction=float(self._selected_tp_fraction),
                exit_mode=str(self._selected_exit_mode),
                buffer_pts=self.sl_buffer_pts,
                max_tp_distance=self._max_tp_here(),
                rr_bounds=self.rr_ratio_range,
                htf=self._target_timeframes,
                entry_timeframe_floor=timeframe_floor,
                standard_deviation_timeframes=sd_timeframes,
                tp_selections=(self._selected_tp_selections if self.allow_multi_tp else None),
                tp_z=(
                    self._selected_tp_z if (self.allow_multi_tp and self.allow_simplex) else None
                ),
                allow_multi_tp=self.allow_multi_tp,
                allow_simplex=self.allow_simplex,
                ema_runner_fraction=(
                    self.ema_runner_fraction if self._selected_exit_mode == "ema_21" else 0.0
                ),
                price_increment=float(self.cost_model.point_size),
                trade_setup=selected_trade_setup,
                stop_allowed=(
                    pattern_stop_filter(
                        self.allowed_trade_patterns,
                        setup=self._selected_trade_setup,
                        direction=discrete_action,
                        entry_price=entry_price,
                        time=self._pattern_times[self.step_idx],
                        h1_trend=float(self._pattern_h1_trend[self.step_idx]),
                        atr_m15=float(self._pattern_atr_m15[self.step_idx]),
                    )
                    if self.trade_pattern_filter
                    else None
                ),
            )
            sl_price = placed.sl_price
            tp_price = placed.tp_price
            # Size only after the chosen stop exists. An EMA exit has no target price.
            order_ok = sl_price is not None and (
                placed.exit_mode == "ema_21" or tp_price is not None
            )
            if order_ok:
                assert sl_price is not None
                lots = self._compute_lots_for(risk_frac, entry_price, sl_price)
                has_levels = True
            else:
                lots = 0.0
                if placed.reject_kind == "pattern":
                    self._reject("pattern_not_allowed")
                elif placed.reject_kind == "tp":
                    self._reject("no_valid_tp")
                elif placed.reject_kind == "ema":
                    # A missing EMA-21 level is an exit problem, not a stop problem.
                    self._reject("no_ema_exit")
                else:
                    self._reject("no_valid_sl")
        elif self.direction_only_actions:
            atr = (
                float(feat_row["atr_5"])
                if "atr_5" in feat_row.index and np.isfinite(float(feat_row["atr_5"]))
                else np.nan
            )
            if np.isfinite(atr) and atr > 0.0:
                stop_distance = atr * self.direction_only_stop_atr_mult
                stop_reference = entry_price - discrete_action * stop_distance
                if discrete_action == 1:
                    sl_price, tp_price = compute_sl_tp_long(
                        entry_price, stop_reference, buffer_pts=0.0, rr_ratio=rr_ratio
                    )
                else:
                    sl_price, tp_price = compute_sl_tp_short(
                        entry_price, stop_reference, buffer_pts=0.0, rr_ratio=rr_ratio
                    )
                lots = self._compute_lots_for(risk_frac, entry_price, sl_price)
                has_levels = True
            else:
                lots = 0.0
                self._reject("no_valid_atr")
        elif discrete_action == 1 and not np.isnan(last_swing_low) and last_swing_low < entry_price:
            sl_price, tp_price = compute_sl_tp_long(
                entry_price,
                last_swing_low,
                buffer_pts=self.swing_buffer_pts,
                rr_ratio=rr_ratio,
            )
            lots = self._compute_lots_for(risk_frac, entry_price, sl_price)
            has_levels = True
        elif (
            discrete_action == -1
            and not np.isnan(last_swing_high)
            and last_swing_high > entry_price
        ):
            sl_price, tp_price = compute_sl_tp_short(
                entry_price,
                last_swing_high,
                buffer_pts=self.swing_buffer_pts,
                rr_ratio=rr_ratio,
            )
            lots = self._compute_lots_for(risk_frac, entry_price, sl_price)
            has_levels = True
        else:
            lots = 0.0
        return entry_price, sl_price, tp_price, lots, has_levels, placed
