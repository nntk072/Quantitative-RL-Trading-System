"""Structural stop and target placement for strategy entries.

The env still opens the trade and sizes it. This module picks one buffered
invalidation stop, then either one structural target or an EMA-21 exit.
It reads only columns already on the feature row.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from features.context.entry_ideas import setup_zone_bounds
from trading.orders.selection import decode_tp_fractions, decode_tp_selections
from trading.orders.stops import (
    filter_sl_candidates,
    manipulation_state,
    stop_buffer,
    stop_menu,
)
from trading.orders.targets import (
    finite_level,
    target_menu,
)
from trading.orders.timeframes import source_timeframe as reference_timeframe


@dataclass(frozen=True)
class TargetReference:
    """Provenance for one executable target candidate; None means unverified metadata.

    Attributes:
        name: Candidate name; merged levels are joined with ``|``.
        timeframe: Source candle timeframe, or ``""`` for session and day levels.
        original_price: Level price before front-running and tick rounding, if known.
        adjusted_price: Executable price after front-running and tick rounding.
        confirmed_at: ISO confirmation time of the first named source, if recorded.
        reason: ``"selected"`` when the policy chose it, else ``"eligible"``.
        sources: Individual level names merged into this candidate.
        fallback_reason: Set when no level fell inside the reward-to-risk window.
    """

    name: str
    timeframe: str
    original_price: float | None
    adjusted_price: float
    confirmed_at: str | None
    reason: str
    sources: tuple[str, ...] = ()
    fallback_reason: str | None = None


@dataclass(frozen=True)
class OrderGeometry:
    """One working stop and one exit, or a refusal.

    Attributes:
        sl_price: Chosen stop price, or ``None`` when no stop was chosen.
        tp_price: Nearest active target price, or ``None`` for an EMA-21 exit or refusal.
        sl_ref: Name of the stop reference level.
        tp_ref: Name of the target reference, or ``"ema_21"`` for an EMA-21 exit.
        sl_buffer: Buffer applied beyond the stop reference, in price units.
        planned_rr: Nearest target distance divided by stop distance, if defined.
        exit_mode: ``"structural"`` or ``"ema_21"``.
        manipulation: PO3 manipulation state used to filter stops.
        n_sl: Number of eligible stops.
        n_tp: Number of eligible targets.
        rejected: True when no order should be placed.
        reject_kind: Why it was refused (``sl``, ``pattern``, ``tp``, ``ema``,
            ``ema_runner_target``), or ``""``.
        sl_index: Index of the chosen stop in the stop menu, or ``-1``.
        tp_index: Index of the nearest chosen target in the target menu, or ``-1``.
        sl_menu: ``(name, price)`` pairs of every eligible stop.
        tp_menu: ``(name, price)`` pairs of every eligible target.
        tp1_price: Price of the first take-profit slot, if active.
        tp2_price: Price of the second take-profit slot, if active.
        tp3_price: Price of the third take-profit slot, if active.
        tp1_ref: Reference name of the first slot.
        tp2_ref: Reference name of the second slot.
        tp3_ref: Reference name of the third slot.
        tp_lot_fractions: Lot fraction per active slot, in slot order.
        tp_indices: Target-menu index per slot, ``None`` when inactive.
        tp_references: Provenance for every target candidate.
        sl_candidate_audit: Audit rows for every considered stop level.
        ema_runner_fraction: Fraction of the position left to the EMA-21 runner.
    """

    sl_price: float | None
    tp_price: float | None
    sl_ref: str
    tp_ref: str
    sl_buffer: float
    planned_rr: float | None
    exit_mode: str
    manipulation: str
    n_sl: int
    n_tp: int
    rejected: bool
    reject_kind: str
    sl_index: int = -1
    tp_index: int = -1
    sl_menu: tuple[tuple[str, float], ...] = ()
    tp_menu: tuple[tuple[str, float], ...] = ()
    tp1_price: float | None = None
    tp2_price: float | None = None
    tp3_price: float | None = None
    tp1_ref: str = ""
    tp2_ref: str = ""
    tp3_ref: str = ""
    tp_lot_fractions: tuple[float, ...] = ()
    tp_indices: tuple[int | None, int | None, int | None] = (None, None, None)
    tp_references: tuple[TargetReference, ...] = ()
    sl_candidate_audit: tuple[dict[str, Any], ...] = ()
    ema_runner_fraction: float = 0.0


def _menu_pairs(
    menu: list[tuple[str, float, float]],
) -> tuple[tuple[str, float], ...]:
    """Drop the distance from a ``(name, price, distance)`` menu.

    Args:
        menu: Menu rows in order.

    Returns:
        ``(name, price)`` pairs in the same order.
    """
    return tuple((str(name), float(price)) for name, price, _ in menu)


def _with_menus(
    geometry: OrderGeometry,
    stops: list[tuple[str, float, float]],
    targets: list[tuple[str, float, float]],
    *,
    row: Any = None,
    source_prices: dict[str, float] | None = None,
    fallback_reason: str | None = None,
    stop_audit: list[dict[str, Any]] | None = None,
) -> OrderGeometry:
    """Attach the full candidate ladders so a chart can list every option.

    Args:
        geometry: Geometry to copy; it is not modified.
        stops: Eligible ``(name, price, distance)`` stops.
        targets: Eligible ``(name, price, distance)`` targets.
        row: Feature row used to read ``<name>_confirmed_at`` for provenance.
        source_prices: Level prices before adjustment, keyed by source name.
        fallback_reason: Recorded on each target when the reward-to-risk
            window had no level.
        stop_audit: Audit rows for every considered stop level.

    Returns:
        A copy of ``geometry`` carrying the menus, target provenance, and stop audit.
    """
    selected = {i for i in geometry.tp_indices if i is not None}
    if not selected and geometry.tp_index >= 0 and geometry.exit_mode != "ema_21":
        selected = {geometry.tp_index}
    original_prices = source_prices or {}
    references: list[TargetReference] = []
    for idx, (name, px, _) in enumerate(targets):
        names = tuple(name.split("|"))
        first = names[0]
        stamp = row.get(f"{first}_confirmed_at") if row is not None else None
        confirmed = None if stamp is None or pd.isna(stamp) else pd.Timestamp(stamp).isoformat()
        references.append(
            TargetReference(
                name=name,
                timeframe=reference_timeframe(name),
                original_price=original_prices.get(first),
                adjusted_price=float(px),
                confirmed_at=confirmed,
                reason="selected" if idx in selected else "eligible",
                sources=names,
                fallback_reason=fallback_reason,
            )
        )
    return replace(
        geometry,
        sl_menu=_menu_pairs(stops),
        tp_menu=_menu_pairs(targets),
        tp_references=tuple(references),
        sl_candidate_audit=tuple(stop_audit or ()),
    )


def select_index(fraction: float, n: int) -> int:
    """Map a fraction in ``[0, 1]`` onto ``[0, n)``.

    Index 0 is the nearest candidate. ``round`` is not used: half of two
    candidates must land on the farther one.

    Args:
        fraction: Selection in ``[0, 1]``; values outside are clipped.
        n: Number of candidates.

    Returns:
        ``min(int(fraction * n), n - 1)``.

    Raises:
        ValueError: If ``n`` is not positive.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    frac = float(np.clip(fraction, 0.0, 1.0))
    return min(int(frac * n), n - 1)


def dynamic_tp(
    *,
    direction: int,
    entry_price: float,
    sl_price: float,
    reward_fraction: float,
    max_tp_distance: float | None = None,
) -> tuple[float | None, bool]:
    """Legacy reachable-reward target used by the chart helper.

    Strategy entries do not call this. They pick a structural price or an
    EMA-21 exit.

    The target distance is the stop distance plus ``reward_fraction`` of the
    room beyond it.

    Args:
        direction: Signed trade direction: 1 for long and -1 for short.
        entry_price: Proposed entry price.
        sl_price: Stop price.
        reward_fraction: Share of the extra room to use, clipped to ``[0, 1]``.
        max_tp_distance: Maximum reachable distance, or ``None`` for no cap.

    Returns:
        ``(tp_price, rr_rejected)``. ``(None, False)`` for an invalid direction
        or a stop distance of ``1e-12`` or less; ``(None, True)`` when the stop
        distance exceeds the room; otherwise the price and ``False``.
    """
    if direction not in (1, -1):
        return None, False
    risk = abs(float(entry_price) - float(sl_price))
    if risk <= 1e-12:
        return None, False
    frac = float(np.clip(reward_fraction, 0.0, 1.0))
    room = float(max_tp_distance) if max_tp_distance is not None else float("nan")
    # Risk equal to the room is allowed; the 1e-9 slack mirrors the tolerance that
    # FTMOGuardrails.check_trade_risk applies above its limit.
    if np.isfinite(room) and room + 1e-9 < risk:
        return None, True
    extra = (room - risk) if np.isfinite(room) and room > risk else 0.0
    dist = risk + frac * extra
    return float(entry_price) + direction * dist, False


def place_strategy_order(
    strategy: Any,
    *,
    direction: int,
    entry_price: float,
    feat_row: pd.Series | Any,
    min_dist: float,
    sl_fraction: float,
    tp_fraction: float,
    exit_mode: str,
    buffer_pts: float,
    max_tp_distance: float,
    rr_bounds: tuple[float, float] | None = None,
    htf: tuple[str, ...] = ("M5", "M15", "H1"),
    entry_timeframe_floor: str = "M1",
    standard_deviation_timeframes: tuple[str, ...] | None = None,
    tp_selections: tuple[Any, Any, Any] | None = None,
    tp_z: tuple[float, float] | None = None,
    allow_multi_tp: bool = False,
    allow_simplex: bool = True,
    target_front_run_pts: float = 0.0,
    price_increment: float | None = None,
    ema_runner_fraction: float = 0.0,
    trade_setup: Any | None = None,
    stop_allowed: Callable[[float], bool] | None = None,
) -> OrderGeometry:
    """Pick the stop, then a structural target or an EMA-21 exit.

    ``exit_mode`` is ``ema_21`` or ``structural``. A missing ``ema_21`` does
    not fall back to a structural target. No survivor means no order. An
    ``ema_21`` request is treated as structural when the strategy sets
    ``min_reward_risk``.

    Only values on ``feat_row`` and ``entry_price`` are read, so the geometry
    uses information available at the decision time. The reward-to-risk
    ``rr_bounds`` are applied inside ``target_menu``; when no target lies in
    the window the geometry's targets record ``no_structural_reference_within_rr_window``.

    Args:
        strategy: Supplies stop candidates and optional ``min_reward_risk``,
            ``min_stop_setup_atr_mult``, ``max_stop_setup_atr_mult`` and
            ``manipulation_filter``.
        direction: Signed trade direction: 1 for long and -1 for short.
        entry_price: Proposed entry price.
        feat_row: Feature row at the decision time.
        min_dist: Minimum entry-to-stop distance in price units; raised to the
            setup ATR floor when one applies.
        sl_fraction: Position along the stop menu, as a multiple of the anchor
            stop distance; the stop nearest that distance is chosen.
        tp_fraction: Fraction in ``[0, 1]`` mapped onto the target menu; also the
            raw selection for every slot when multi-TP is on without ``tp_selections``.
        exit_mode: ``ema_21`` or ``structural``.
        buffer_pts: Stop buffer in price points; clamped at zero.
        max_tp_distance: Maximum target distance from entry.
        rr_bounds: Optional inclusive ``(low, high)`` reward-to-risk window.
        htf: Higher timeframes consulted for structure levels.
        entry_timeframe_floor: Lowest reference timeframe allowed; replaced by
            the setup timeframe when ``trade_setup`` is given.
        standard_deviation_timeframes: Active standard-deviation entry
            timeframes; replaced when ``trade_setup`` is given.
        tp_selections: Raw selections for the three take-profit slots.
        tp_z: Two simplex logits that split lots across active slots.
        allow_multi_tp: Whether to decode several take-profit slots.
        allow_simplex: Whether ``tp_z`` may set unequal lot fractions.
        target_front_run_pts: Distance by which targets stop short of a level.
        price_increment: Tick size for rounding, or ``None``.
        ema_runner_fraction: Share of the position left to the EMA-21 runner, in ``[0, 1)``.
        trade_setup: Setup descriptor with ``idea`` and ``setup_timeframe``.
        stop_allowed: Optional test of a stop price. Only passing stops can be chosen;
            if the menu has stops and none passes, ``reject_kind`` is ``pattern``.

    Returns:
        An ``OrderGeometry``; ``rejected`` is true with a ``reject_kind`` when
        no stop or target survives.

    Raises:
        ValueError: If ``ema_runner_fraction`` is outside ``[0, 1)``, the
            setup ATR stop bounds are on but the ``atr_points`` column is
            missing, or the stop or target menus reject their inputs.
    """
    # Structural exits end a trade at its stop or target, whatever exit the policy asks for.
    signal_exit = exit_mode == "ema_21" and getattr(strategy, "min_reward_risk", None) is None
    mode = "ema_21" if signal_exit else "structural"
    runner_fraction = float(ema_runner_fraction)
    max_dist = np.inf
    if not 0.0 <= runner_fraction < 1.0:
        raise ValueError("ema_runner_fraction must be in [0, 1)")
    if trade_setup is not None:
        entry_timeframe_floor = str(trade_setup.setup_timeframe)
        standard_deviation_timeframes = (
            (str(trade_setup.setup_timeframe),)
            if str(trade_setup.idea) == "standard_deviation"
            else None
        )
        smallest_mult = float(getattr(strategy, "min_stop_setup_atr_mult", 0.0))
        largest_mult = float(getattr(strategy, "max_stop_setup_atr_mult", 0.0))
        if smallest_mult > 0.0 or largest_mult > 0.0:
            # The latest ATR of the setup's own timeframe bounds the stop.
            timeframe = str(trade_setup.setup_timeframe).upper()
            column = "atr_points" if timeframe == "M1" else f"{timeframe}_atr_points"
            value = feat_row.get(column, None)
            if value is None:
                raise ValueError(f"the setup ATR stop bounds require the {column} feature")
            # Without a finite ATR no stop is inside the bounds, so there is no trade.
            known = bool(np.isfinite(value))
            if smallest_mult > 0.0:
                min_dist = max(float(min_dist), smallest_mult * float(value) if known else np.inf)
            if largest_mult > 0.0:
                max_dist = largest_mult * float(value) if known else 0.0
    state = manipulation_state(feat_row)
    buf = stop_buffer(buffer_pts)
    stops, stop_audit = stop_menu(
        strategy,
        direction=direction,
        entry_price=float(entry_price),
        row=feat_row,
        min_dist=float(min_dist),
        buffer=buf,
        manipulation=state,
        htf=htf,
        min_timeframe=entry_timeframe_floor,
        standard_deviation_timeframes=standard_deviation_timeframes,
        price_increment=price_increment,
    )
    empty = OrderGeometry(
        None,
        None,
        "",
        "",
        buf,
        None,
        mode,
        state,
        len(stops),
        0,
        True,
        "sl",
    )
    if not stops:
        return _with_menus(empty, stops, [], stop_audit=stop_audit)
    anchor = None
    anchor_dist = None
    for name, price, dist in stops:
        if name == "sl_reference":
            anchor = price
            anchor_dist = dist
            break
    if anchor is None and stops:
        anchor = stops[0][1]
        anchor_dist = stops[0][2]
    if stop_allowed is not None:
        # The anchor above keeps ``sl_fraction`` on the same scale as the full menu.
        stops = [stop for stop in stops if stop_allowed(stop[1])]
        if not stops:
            return _with_menus(replace(empty, reject_kind="pattern"), [], [], stop_audit=stop_audit)
    min_reward_risk = getattr(strategy, "min_reward_risk", None)
    structural_targets: list[tuple[str, float, float]] = []
    if min_reward_risk is not None:
        # A losing trade ends at the normal swing stop, so the policy has no tighter or wider one.
        zone = (
            None
            if trade_setup is None
            else setup_zone_bounds(
                feat_row, str(trade_setup.idea), str(trade_setup.setup_timeframe), direction
            )
        )
        if zone is not None:
            # The stop is the nearest swing beyond the setup's zone, on any timeframe. If
            # that one is too close to pay for its cost there is no trade, never a farther stop.
            near, stop_audit = stop_menu(
                strategy,
                direction=direction,
                entry_price=float(entry_price),
                row=feat_row,
                min_dist=float(min_dist),
                buffer=buf,
                manipulation=state,
                htf=("M1", *(tf for tf in htf if tf != "M1")),
                price_increment=price_increment,
            )

            def beyond(name: str, price: float) -> bool:
                """Return whether a level is a swing past the setup's zone.

                Args:
                    name: Level name.
                    price: Stop price of the level.

                Returns:
                    True for a swing or sweep below a long zone or above a short zone.
                """
                outside = price <= zone[0] if direction == 1 else price >= zone[1]
                return outside and ("swing" in name or "sweep" in name)

            too_close = any(
                item["reason"] == "below_min_distance"
                and beyond(str(item["name"]), float(item["stop_price"]))
                for item in stop_audit
            )
            stops = [
                stop
                for stop in near
                if beyond(stop[0], stop[1]) and (stop_allowed is None or stop_allowed(stop[1]))
            ][:1]
            if too_close or not stops:
                return _with_menus(empty, [], [], stop_audit=stop_audit)
            anchor, anchor_dist = stops[0][1], stops[0][2]
        else:
            swings = [stop for stop in stops if "swing" in stop[0] or "sweep" in stop[0]]
            stops = (swings or stops)[:1]
        # Targets are real levels on the setup timeframe or higher, from min_reward_risk
        # stops away with no upper limit; the policy picks among them.
        structural_targets = target_menu(
            direction=direction,
            entry_price=float(entry_price),
            row=feat_row,
            stop_dist=stops[0][2] * min_reward_risk,
            max_tp_distance=max_tp_distance,
            htf=htf,
            front_run_pts=target_front_run_pts,
            price_increment=price_increment,
            min_timeframe=entry_timeframe_floor,
            include_projections=False,
        )
        if not structural_targets:
            return _with_menus(replace(empty, reject_kind="tp"), [], [], stop_audit=stop_audit)
    # A stop too wide for its timeframe means no trade, never a nearer made-up level.
    stops = [stop for stop in stops if stop[2] <= max_dist]
    if not stops:
        return _with_menus(empty, [], [], stop_audit=stop_audit)
    if anchor_dist is not None and anchor_dist > 1e-12:
        desired_dist = float(np.clip(sl_fraction, 0.0, float("inf"))) * anchor_dist
        sl_at = min(range(len(stops)), key=lambda i: abs(stops[i][2] - desired_dist))
    else:
        sl_at = 0
    sl_name, sl_price, sl_dist = stops[sl_at]
    for candidate in stop_audit:
        candidate["selected"] = candidate["status"] == "eligible" and candidate["name"] == sl_name
    source_prices: dict[str, float] = {}
    if min_reward_risk is not None:
        targets = structural_targets
        source_prices.update((name, price) for name, price, _ in structural_targets)
    else:
        targets = target_menu(
            direction=direction,
            entry_price=float(entry_price),
            row=feat_row,
            stop_dist=sl_dist,
            max_tp_distance=max_tp_distance,
            rr_bounds=rr_bounds,
            htf=htf,
            front_run_pts=target_front_run_pts,
            price_increment=price_increment,
            source_prices=source_prices,
        )
    tp_fallback_reason: str | None = None
    if rr_bounds is not None and targets and sl_dist > 1e-12:
        rr_lo, rr_hi = map(float, rr_bounds)
        if not any(rr_lo <= dist / sl_dist <= rr_hi for _, _, dist in targets):
            tp_fallback_reason = "no_structural_reference_within_rr_window"
    if mode == "ema_21" and runner_fraction > 0.0:
        if finite_level(feat_row, "ema_21") is None or not targets:
            return _with_menus(
                OrderGeometry(
                    sl_price=sl_price,
                    tp_price=None,
                    sl_ref=sl_name,
                    tp_ref="",
                    sl_buffer=buf,
                    planned_rr=None,
                    exit_mode=mode,
                    manipulation=state,
                    n_sl=len(stops),
                    n_tp=len(targets),
                    rejected=True,
                    reject_kind="ema_runner_target" if targets else "tp",
                    sl_index=sl_at,
                    ema_runner_fraction=runner_fraction,
                ),
                stops,
                targets,
                row=feat_row,
                source_prices=source_prices,
                fallback_reason=tp_fallback_reason,
                stop_audit=stop_audit,
            )
        if allow_multi_tp or tp_selections is not None:
            raw1, raw2, raw3 = (
                tp_selections
                if tp_selections is not None
                else (tp_fraction, tp_fraction, tp_fraction)
            )
            tp1_idx, tp2_idx, tp3_idx = decode_tp_selections(raw1, raw2, raw3, len(targets))
        else:
            tp1_idx, tp2_idx, tp3_idx = None, None, select_index(tp_fraction, len(targets))
        selected_slots = [tp1_idx, tp2_idx, tp3_idx]
        active_slots = [(slot, idx) for slot, idx in enumerate(selected_slots) if idx is not None]
        if not active_slots:
            return _with_menus(
                OrderGeometry(
                    sl_price=sl_price,
                    tp_price=None,
                    sl_ref=sl_name,
                    tp_ref="",
                    sl_buffer=buf,
                    planned_rr=None,
                    exit_mode=mode,
                    manipulation=state,
                    n_sl=len(stops),
                    n_tp=len(targets),
                    rejected=True,
                    reject_kind="tp",
                    sl_index=sl_at,
                    ema_runner_fraction=runner_fraction,
                ),
                stops,
                targets,
                stop_audit=stop_audit,
            )
        if tp_z is not None and allow_simplex and len(active_slots) > 1:
            raw_fractions = decode_tp_fractions(tp_z[0], tp_z[1], (tp1_idx, tp2_idx, tp3_idx))
        else:
            raw_fractions = tuple(1.0 / len(active_slots) for _ in active_slots)
        fractions = tuple(float(frac) * (1.0 - runner_fraction) for frac in raw_fractions)
        prices: list[float | None] = [None, None, None]
        refs = ["", "", ""]
        indices: list[int | None] = [None, None, None]
        for slot, target_idx in active_slots:
            name, price, _distance = targets[target_idx]
            prices[slot] = float(price)
            refs[slot] = str(name)
            indices[slot] = target_idx
        first_idx = active_slots[0][1]
        first_name, first_price, first_distance = targets[first_idx]
        return _with_menus(
            OrderGeometry(
                sl_price=sl_price,
                tp_price=float(first_price),
                sl_ref=sl_name,
                tp_ref=str(first_name),
                sl_buffer=buf,
                planned_rr=first_distance / sl_dist if sl_dist > 1e-12 else None,
                exit_mode=mode,
                manipulation=state,
                n_sl=len(stops),
                n_tp=len(targets),
                rejected=False,
                reject_kind="",
                sl_index=sl_at,
                tp_index=first_idx,
                tp1_price=prices[0],
                tp2_price=prices[1],
                tp3_price=prices[2],
                tp1_ref=refs[0],
                tp2_ref=refs[1],
                tp3_ref=refs[2],
                tp_lot_fractions=fractions,
                tp_indices=(indices[0], indices[1], indices[2]),
                ema_runner_fraction=runner_fraction,
            ),
            stops,
            targets,
            row=feat_row,
            source_prices=source_prices,
            fallback_reason=tp_fallback_reason,
            stop_audit=stop_audit,
        )
    if mode == "ema_21":
        ema = finite_level(feat_row, "ema_21")
        if ema is None:
            return _with_menus(
                OrderGeometry(
                    None,
                    None,
                    "",
                    "",
                    buf,
                    None,
                    mode,
                    state,
                    len(stops),
                    len(targets),
                    True,
                    "ema",
                ),
                stops,
                targets,
                row=feat_row,
                source_prices=source_prices,
                fallback_reason=tp_fallback_reason,
                stop_audit=stop_audit,
            )
        return _with_menus(
            OrderGeometry(
                sl_price,
                None,
                sl_name,
                "ema_21",
                buf,
                None,
                mode,
                state,
                len(stops),
                len(targets),
                False,
                "",
                sl_at,
                -1,
            ),
            stops,
            targets,
            row=feat_row,
            source_prices=source_prices,
            fallback_reason=tp_fallback_reason,
            stop_audit=stop_audit,
        )
    if not targets:
        return _with_menus(
            OrderGeometry(
                None,
                None,
                "",
                "",
                buf,
                None,
                mode,
                state,
                len(stops),
                0,
                True,
                "tp",
            ),
            stops,
            [],
            stop_audit=stop_audit,
        )
    if allow_multi_tp or tp_selections is not None:
        raw1, raw2, raw3 = (
            tp_selections if tp_selections is not None else (tp_fraction, tp_fraction, tp_fraction)
        )
        tp1_idx, tp2_idx, tp3_idx = decode_tp_selections(raw1, raw2, raw3, len(targets))
        active_indices = [idx for idx in (tp1_idx, tp2_idx, tp3_idx) if idx is not None]
        if not active_indices:
            return _with_menus(
                OrderGeometry(
                    None,
                    None,
                    "",
                    "",
                    buf,
                    None,
                    mode,
                    state,
                    len(stops),
                    0,
                    True,
                    "tp",
                ),
                stops,
                [],
                stop_audit=stop_audit,
            )
        tp1_name, tp1_px = (
            (targets[tp1_idx][0], float(targets[tp1_idx][1])) if tp1_idx is not None else ("", None)
        )
        tp2_name, tp2_px = (
            (targets[tp2_idx][0], float(targets[tp2_idx][1])) if tp2_idx is not None else ("", None)
        )
        tp3_name, tp3_px = (
            (targets[tp3_idx][0], float(targets[tp3_idx][1])) if tp3_idx is not None else ("", None)
        )

        if tp_z is not None and allow_simplex:
            fractions = decode_tp_fractions(tp_z[0], tp_z[1], (tp1_idx, tp2_idx, tp3_idx))
        else:
            fractions = tuple(1.0 / len(active_indices) for _ in active_indices)

        nearest_px = tp1_px if tp1_px is not None else (tp2_px if tp2_px is not None else tp3_px)
        nearest_name = tp1_name if tp1_name else (tp2_name if tp2_name else tp3_name)
        nearest_idx = (
            tp1_idx if tp1_idx is not None else (tp2_idx if tp2_idx is not None else tp3_idx)
        )
        nearest_dist = (
            abs(float(nearest_px) - float(entry_price)) if nearest_px is not None else 0.0
        )

        return _with_menus(
            OrderGeometry(
                sl_price,
                nearest_px,
                sl_name,
                nearest_name,
                buf,
                nearest_dist / sl_dist if sl_dist > 1e-12 else None,
                mode,
                state,
                len(stops),
                len(targets),
                False,
                "",
                sl_at,
                nearest_idx if nearest_idx is not None else -1,
                (),
                (),
                tp1_px,
                tp2_px,
                tp3_px,
                tp1_name,
                tp2_name,
                tp3_name,
                fractions,
                (tp1_idx, tp2_idx, tp3_idx),
            ),
            stops,
            targets,
            row=feat_row,
            source_prices=source_prices,
            fallback_reason=tp_fallback_reason,
            stop_audit=stop_audit,
        )

    tp_at = select_index(tp_fraction, len(targets))
    tp_name, tp_price, tp_dist = targets[tp_at]
    return _with_menus(
        OrderGeometry(
            sl_price,
            tp_price,
            sl_name,
            tp_name,
            buf,
            tp_dist / sl_dist,
            mode,
            state,
            len(stops),
            len(targets),
            False,
            "",
            sl_at,
            tp_at,
            (),
            (),
            None,
            None,
            tp_price,
            "",
            "",
            tp_name,
            (1.0,),
            (None, None, tp_at),
        ),
        stops,
        targets,
        row=feat_row,
        source_prices=source_prices,
        fallback_reason=tp_fallback_reason,
        stop_audit=stop_audit,
    )


def resolve_strategy_entry(
    strategy: Any,
    *,
    direction: int,
    entry_price: float,
    reward_fraction: float,
    feat_row: pd.Series,
    min_dist: float,
    sl_anchor: float,
    buffer_pts: float,
    max_tp_distance: float,
    htf: tuple[str, ...] = ("M5", "M15", "H1"),
) -> tuple[float | None, float | None, bool]:
    """Return ``(sl, tp, rr_rejected)`` for a structural target.

    ``rr_rejected`` is true when placement was rejected for lack of an eligible
    target (``reject_kind == "tp"``). Dollar size is left to the caller.

    Args:
        strategy: Supplies stop candidates.
        direction: Signed trade direction: 1 for long and -1 for short.
        entry_price: Proposed entry price.
        reward_fraction: Fraction in ``[0, 1]`` selecting the target.
        feat_row: Feature row at the decision time.
        min_dist: Minimum entry-to-stop distance in price units.
        sl_anchor: Stop selection fraction passed as ``sl_fraction``.
        buffer_pts: Stop buffer in price points.
        max_tp_distance: Maximum target distance from entry.
        htf: Higher timeframes consulted for structure levels.

    Returns:
        ``(sl, tp, rr_rejected)``: both prices are ``None`` when placement is
        rejected, and ``rr_rejected`` is true only when the rejection was for
        lack of a target.
    """
    placed = place_strategy_order(
        strategy,
        direction=direction,
        entry_price=entry_price,
        feat_row=feat_row,
        min_dist=min_dist,
        sl_fraction=sl_anchor,
        tp_fraction=reward_fraction,
        exit_mode="structural",
        buffer_pts=buffer_pts,
        max_tp_distance=max_tp_distance,
        htf=htf,
    )
    if placed.rejected or placed.sl_price is None or placed.tp_price is None:
        return None, None, placed.reject_kind == "tp"
    return float(placed.sl_price), float(placed.tp_price), False


__all__ = [
    "OrderGeometry",
    "TargetReference",
    "dynamic_tp",
    "filter_sl_candidates",
    "manipulation_state",
    "place_strategy_order",
    "reference_timeframe",
    "resolve_strategy_entry",
    "select_index",
    "stop_buffer",
]
