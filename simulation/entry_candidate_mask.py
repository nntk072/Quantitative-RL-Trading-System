"""Entry eligibility of trade-setup candidates shared by the environment and replay.

The policy sees a candidate mask. Candidates that the simulator would refuse for
a bar-known reason are removed here, so the policy chooses among tradable setups.
Hold (``NO_TRADE_ID``) is always available. Order-time checks remain the backstop.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from decisioning.trade_setup import NO_TRADE_ID, trade_setup_candidate
from trading.orders import pattern_allowed, pattern_possible_before_stop, place_strategy_order


def pattern_filtered_candidate_mask(
    setup_mask: np.ndarray[Any, Any],
    *,
    patterns: Sequence[Mapping[str, Any]] | None,
    time: datetime | pd.Timestamp,
    h1_trend: float,
) -> np.ndarray[Any, Any]:
    """Remove candidates that no allowed pattern can match, ignoring stop size.

    This depends only on the bar, so callers may cache its result per bar.

    Args:
        setup_mask: Candidate eligibility, one entry per candidate id.
        patterns: Allowed pattern mappings, or None when the pattern filter is off.
        time: Timezone-aware decision time of the bar.
        h1_trend: Sign of the last completed H1 trend at the bar.

    Returns:
        A new float32 mask. Hold stays available and the input is not modified.
    """
    mask = np.array(setup_mask, dtype=np.float32, copy=True)
    if patterns is None:
        return mask
    for candidate_id in np.flatnonzero(mask > 0.0):
        if int(candidate_id) == NO_TRADE_ID:
            continue
        candidate = trade_setup_candidate(int(candidate_id))
        allowed = pattern_possible_before_stop(
            patterns,
            setup=str(candidate.idea),
            timeframe=str(candidate.setup_timeframe),
            direction=int(candidate.direction),
            time=time,
            h1_trend=h1_trend,
        )
        if not allowed:
            mask[candidate_id] = 0.0
    mask[NO_TRADE_ID] = 1.0
    return mask


def pattern_stop_filter(
    patterns: Sequence[Mapping[str, Any]] | None,
    *,
    setup: Any | None,
    direction: int,
    entry_price: float,
    time: datetime | pd.Timestamp,
    h1_trend: float,
    atr_m15: float,
) -> Callable[[float], bool]:
    """Return the test a stop price must pass under the trade-pattern filter.

    Args:
        patterns: Allowed pattern mappings.
        setup: Selected trade-setup candidate; None refuses every stop (fails closed).
        direction: +1 for long, -1 for short.
        entry_price: Expected entry price.
        time: Timezone-aware decision time.
        h1_trend: Sign of the last completed H1 trend.
        atr_m15: Last completed M15 ATR in price units.

    Returns:
        Predicate that is True when a pattern allows the trade with that stop price.
    """

    def allowed(sl_price: float) -> bool:
        """Return whether a pattern allows the trade with this stop.

        Args:
            sl_price: Candidate stop price.

        Returns:
            True when the setup is known and a configured pattern matches.
        """
        return setup is not None and pattern_allowed(
            patterns,
            setup=str(setup.idea),
            timeframe=str(setup.setup_timeframe),
            direction=direction,
            time=time,
            h1_trend=h1_trend,
            stop_distance=abs(entry_price - sl_price),
            atr_m15=atr_m15,
        )

    return allowed


def orderable_candidate_mask(
    setup_mask: np.ndarray[Any, Any],
    *,
    patterns: Sequence[Mapping[str, Any]] | None,
    time: datetime | pd.Timestamp,
    h1_trend: float,
    atr_m15: float,
    strategy: Any,
    feat_row: Any,
    entry_price: float,
    min_dist: float,
    buffer_pts: float,
    max_tp_distance: float,
    rr_bounds: tuple[float, float] | None,
    htf: tuple[str, ...],
    price_increment: float,
) -> np.ndarray[Any, Any]:
    """Remove candidates with no allowed stop and structural target at this bar.

    The tightest allowed stop is tried, which leaves the most targets. The entry
    price is the decision close, so a different fill can still be refused at order time.
    The result depends only on the bar, so callers may cache it per bar.

    Args:
        setup_mask: Candidate eligibility, one entry per candidate id.
        patterns: Allowed pattern mappings.
        time: Timezone-aware decision time of the bar.
        h1_trend: Sign of the last completed H1 trend at the bar.
        atr_m15: Last completed M15 ATR at the bar.
        strategy: Strategy that builds the stop and target menus.
        feat_row: Feature values of the bar.
        entry_price: Decision close used as the expected entry.
        min_dist: Smallest stop distance accepted.
        buffer_pts: Stop buffer in price units.
        max_tp_distance: Largest target distance reachable from this bar.
        rr_bounds: Reward-risk window of the target menu.
        htf: Higher timeframes permitted for target references.
        price_increment: Instrument price step.

    Returns:
        A new float32 mask. Hold stays available and the input is not modified.
    """
    mask = np.array(setup_mask, dtype=np.float32, copy=True)
    for candidate_id in np.flatnonzero(mask > 0.0):
        if int(candidate_id) == NO_TRADE_ID:
            continue
        candidate = trade_setup_candidate(int(candidate_id))
        direction = int(candidate.direction)
        placed = place_strategy_order(
            strategy,
            direction=direction,
            entry_price=entry_price,
            feat_row=feat_row,
            min_dist=min_dist,
            sl_fraction=0.0,
            tp_fraction=0.5,
            exit_mode="structural",
            buffer_pts=buffer_pts,
            max_tp_distance=max_tp_distance,
            rr_bounds=rr_bounds,
            htf=htf,
            price_increment=price_increment,
            trade_setup=candidate,
            stop_allowed=pattern_stop_filter(
                patterns,
                setup=candidate,
                direction=direction,
                entry_price=entry_price,
                time=time,
                h1_trend=h1_trend,
                atr_m15=atr_m15,
            ),
        )
        if placed.sl_price is None or placed.tp_price is None:
            mask[candidate_id] = 0.0
    return mask


def blocked_candidate_mask(
    setup_mask: np.ndarray[Any, Any], *, blocked: bool
) -> np.ndarray[Any, Any]:
    """Return a mask that offers only hold when the bar blocks new entries.

    Args:
        setup_mask: Candidate eligibility, one entry per candidate id.
        blocked: True when the news/spike guard, entry cooldown or session cap
            refuses every new entry at this bar.

    Returns:
        A new float32 mask; only ``NO_TRADE_ID`` is set when blocked.
    """
    mask = np.array(setup_mask, dtype=np.float32, copy=True)
    if blocked:
        mask[:] = 0.0
        mask[NO_TRADE_ID] = 1.0
    return mask


__all__ = ["blocked_candidate_mask", "pattern_filtered_candidate_mask"]
