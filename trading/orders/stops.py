"""Structural stop candidate validation and provenance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from features.pipeline.schema import UNSWEPT_SWING_SLOTS
from trading.column_schema import suffix_columns
from trading.orders.targets import (
    collapse_levels,
    deviation_candidates,
    finite_level,
)
from trading.orders.timeframes import (
    normalize_timeframe,
    reference_timeframe_index,
    timeframe_index,
)


def _timeframe_rank_for_stop(name: str) -> int:
    """Return the source timeframe rank; session/day/week references are HTF.

    Args:
        name: Canonical reference name of a stop candidate.

    Returns:
        Position of the reference's timeframe in ``TIMEFRAME_ORDER``.
    """
    return reference_timeframe_index(name)


def _flag(row: Any, name: str) -> bool:
    """Return whether a numeric feature flag on ``row`` is finite and positive.

    Args:
        row: Feature row.
        name: Flag column name.

    Returns:
        True when the column exists and holds a finite value greater than zero.
    """
    value = finite_level(row, name)
    return value is not None and value > 0.0


def manipulation_state(row: pd.Series | Any) -> str:
    """Return the PO3 manipulation state that filters structural stops.

    Args:
        row: Feature row with the ``po3_manipulation_*`` flags.

    Returns:
        ``"done"`` when the manipulation has ended, else ``"against"`` while it
        is active, else ``"none"``. The ended flag takes precedence.
    """
    if _flag(row, "po3_manipulation_end"):
        return "done"
    if _flag(row, "po3_manipulation_active"):
        return "against"
    return "none"


def stop_buffer(buffer_pts: float) -> float:
    """Return the configured structural stop buffer, clamped at zero.

    Args:
        buffer_pts: Configured buffer in price points.

    Returns:
        ``max(float(buffer_pts), 0.0)``.
    """
    return max(float(buffer_pts), 0.0)


def filter_sl_candidates(
    *,
    direction: int,
    entry_price: float,
    candidates: list[tuple[str, float]],
    min_dist: float,
) -> list[tuple[str, float]]:
    """Keep SL levels strictly on the protective side and at least ``min_dist`` away.

    A long stop must be strictly below ``entry_price`` and a short stop strictly
    above it. The distance test is inclusive with a ``1e-12`` tolerance.

    Args:
        direction: Signed trade direction: 1 for long and -1 for short.
        entry_price: Proposed entry price.
        candidates: ``(name, level)`` pairs in input order.
        min_dist: Minimum entry-to-stop distance in price units.

    Returns:
        The surviving ``(name, level)`` pairs in input order.
    """
    valid: list[tuple[str, float]] = []
    for name, level in candidates:
        if direction == 1 and level < entry_price:
            dist = entry_price - level
        elif direction == -1 and level > entry_price:
            dist = level - entry_price
        else:
            continue
        if dist + 1e-12 >= min_dist:
            valid.append((name, level))
    return valid


def stop_menu(
    strategy: Any,
    *,
    direction: int,
    entry_price: float,
    row: Any,
    min_dist: float,
    buffer: float,
    manipulation: str,
    htf: tuple[str, ...] = ("M5", "M15", "H1"),
    min_timeframe: str = "M1",
    standard_deviation_timeframes: tuple[str, ...] | None = None,
    price_increment: float | None = None,
) -> tuple[list[tuple[str, float, float]], list[dict[str, Any]]]:
    """Build structural stops and audit every rejected level.

    Standard-deviation stops may use only level 1. When a
    standard-deviation entry is active, that level must also come from one of
    the entry's active standard-deviation timeframes.

    An active sweep wick replaces every other candidate as the sole anchor
    unless it is rejected by the timeframe floor or a standard-deviation entry.
    Swing-candidate slots are admitted only with a decision time, complete
    provenance, a non-negative age, and ``pivot <= confirmed <= decision``.
    Each accepted level is offset by ``buffer`` away from entry and, with
    ``price_increment``, rounded outward (long stops floor, short stops ceil).
    A stop is rejected as ``wrong_side`` when it is not strictly on the
    protective side of ``entry_price``, and as ``below_min_distance`` when it
    is nearer than ``min_dist`` (tolerance ``1e-12``).

    Args:
        strategy: Provides ``sl_candidates(direction=, row=)`` and optionally
            ``sl_reference`` and ``manipulation_filter`` (``"against"`` or ``"follow"``).
        direction: Signed trade direction: 1 for long and -1 for short.
        entry_price: Proposed entry price.
        row: Feature row at the decision time; only fields known then are read.
        min_dist: Minimum entry-to-stop distance in price units.
        buffer: Distance added beyond each reference level, in price units.
        manipulation: PO3 manipulation state from ``manipulation_state``.
        htf: Higher timeframes whose swing references may supply stops.
        min_timeframe: Lowest reference timeframe allowed to supply a stop.
        standard_deviation_timeframes: Active standard-deviation entry
            timeframes, or ``None`` when no such entry is active.
        price_increment: Tick size for stop rounding, or ``None`` for no rounding.

    Returns:
        ``(menu, audit)``. ``menu`` holds ``(name, stop_price, distance)``
        for eligible stops, nearest first. ``audit`` lists every considered
        level with its status (``eligible`` or ``rejected``) and reason.

    Raises:
        ValueError: If ``direction`` is not ``-1`` or ``1``, ``price_increment``
            is not finite and positive, or a timeframe label is unknown.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    if price_increment is not None and (not np.isfinite(price_increment) or price_increment <= 0.0):
        raise ValueError("price_increment must be finite and positive")
    for timeframe in htf:
        timeframe_index(str(timeframe))
    early_audit: list[dict[str, Any]] = []
    candidate_meta: dict[str, dict[str, Any]] = {}
    candidate_schema_active = False
    raw = list(strategy.sl_candidates(direction=direction, row=row))
    sweep_name = "sweep_low_wick" if direction == 1 else "sweep_high_wick"
    sweep_flag = "sweep_low" if direction == 1 else "sweep_high"
    sweep_level = finite_level(row, sweep_name) if _flag(row, sweep_flag) else None
    sweep_anchor = (sweep_name, sweep_level) if sweep_level is not None else None
    if not raw and hasattr(strategy, "sl_reference"):
        ref = strategy.sl_reference(direction=direction, row=row)
        if ref is not None and np.isfinite(float(ref)):
            raw = [("sl_reference", float(ref))]
    swing = "last_swing_low" if direction == 1 else "last_swing_high"
    for tf in htf:
        tf_up = normalize_timeframe(str(tf))
        candidate_side = "low" if direction == 1 else "high"
        candidate_prefix = f"{tf_up}_swing_{candidate_side}_candidate_"
        candidate_columns = getattr(row, "index", ())
        has_candidate_schema = any(
            f"{candidate_prefix}{slot}" in candidate_columns for slot in range(1, 4)
        )
        if has_candidate_schema:
            candidate_schema_active = True
            decision_at = getattr(row, "name", None)
            decision_ms = getattr(row, "decision_at_ms", None)
            if decision_ms is None and decision_at is not None and not pd.isna(decision_at):
                decision_ms = int(pd.Timestamp(decision_at).value // 1_000_000)
            if decision_ms is not None:
                decision_ms = int(decision_ms)
            for slot in range(1, 4):
                name = f"{candidate_prefix}{slot}"
                level = finite_level(row, name)
                if level is None:
                    continue
                pivot_ms = finite_level(row, f"{name}_pivot_time_ms")
                confirmed_ms = finite_level(row, f"{name}_confirmed_at_ms")
                age_bars = finite_level(row, f"{name}_age_bars")
                reason = ""
                if decision_ms is None:
                    reason = "missing_decision_time"
                elif pivot_ms is None or confirmed_ms is None:
                    reason = "missing_provenance"
                elif age_bars is None or age_bars < 0:
                    reason = "invalid_age"
                elif pivot_ms > confirmed_ms or confirmed_ms > decision_ms:
                    reason = "unconfirmed_or_future_reference"
                if reason:
                    early_audit.append(
                        {
                            "name": name,
                            "reference_price": level,
                            "stop_price": float("nan"),
                            "distance": float("nan"),
                            "status": "rejected",
                            "reason": reason,
                            "timeframe": tf_up,
                            "pivot_time_ms": pivot_ms,
                            "confirmed_at_ms": confirmed_ms,
                            "age_bars": age_bars,
                        }
                    )
                    continue
                raw.append((name, level))
                candidate_meta[name] = {
                    "timeframe": tf_up,
                    "pivot_time_ms": pivot_ms,
                    "confirmed_at_ms": confirmed_ms,
                    "age_bars": age_bars,
                }
        else:
            level = finite_level(row, f"{tf_up}_{swing}")
            if level is None and tf_up == "M1":
                level = finite_level(row, swing)  # M1 columns carry no prefix
            if level is not None:
                raw.append((f"{tf_up}_{swing}", level))
            if tf_up == "M1":
                side = "low" if direction == 1 else "high"
                for slot in range(1, UNSWEPT_SWING_SLOTS + 1):
                    older = finite_level(row, f"swing_{side}_unswept_{slot}")
                    if older is not None:
                        raw.append((f"M1_swing_{side}_unswept_{slot}", older))
    if direction == 1:
        side_names = [
            "london_low",
            "asian_low",
            "prev_day_low",
            "ctx_prev_day_low",
            "ctx_prev_week_low",
            "yesterday_low",
            "lastweek_low",
        ]
    else:
        side_names = [
            "london_high",
            "asian_high",
            "prev_day_high",
            "ctx_prev_day_high",
            "ctx_prev_week_high",
            "yesterday_high",
            "lastweek_high",
        ]
    for name in side_names:
        level = finite_level(row, name)
        if level is not None:
            raw.append((name, level))
    ob_stem = "ob_bull_low" if direction == 1 else "ob_bear_high"
    row_columns = getattr(row, "index", ())
    for column_name in suffix_columns(row_columns, (ob_stem,)):
        if _flag(row, column_name.removesuffix("_low").removesuffix("_high") + "_active"):
            level = finite_level(row, column_name)
            if level is not None:
                raw.append((column_name, level))
    raw.extend(deviation_candidates(row))
    raw_deviation_candidates = [item for item in raw if "standard_deviation_level_" in item[0]]
    invalid_deviation_candidates = [
        item
        for item in raw_deviation_candidates
        if not (
            item[0] == "standard_deviation_level_1_price"
            or item[0].endswith("_standard_deviation_level_1_price")
        )
    ]
    for name, level in invalid_deviation_candidates:
        early_audit.append(
            {
                "name": name,
                "reference_price": float(level),
                "stop_price": float("nan"),
                "distance": float("nan"),
                "status": "rejected",
                "reason": "standard_deviation_stop_level_must_be_1",
            }
        )
    raw = [item for item in raw if item not in invalid_deviation_candidates]
    normalized_floor = normalize_timeframe(min_timeframe)
    minimum_rank = timeframe_index(normalized_floor)
    sd_timeframes = tuple(
        normalize_timeframe(timeframe) for timeframe in (standard_deviation_timeframes or ())
    )
    if sd_timeframes:
        expected_sd_stops = {
            "standard_deviation_level_1_price"
            if timeframe == "M1"
            else f"{timeframe}_standard_deviation_level_1_price"
            for timeframe in sd_timeframes
        }
        if sweep_anchor is not None:
            early_audit.append(
                {
                    "name": sweep_anchor[0],
                    "reference_price": float(sweep_anchor[1]),
                    "stop_price": float("nan"),
                    "distance": float("nan"),
                    "status": "rejected",
                    "reason": "standard_deviation_entry_requires_level_1_stop",
                    "timeframes": list(sd_timeframes),
                }
            )
            sweep_anchor = None
        rejected_sd_candidates = [item for item in raw if item[0] not in expected_sd_stops]
        for name, level in rejected_sd_candidates:
            early_audit.append(
                {
                    "name": name,
                    "reference_price": float(level),
                    "stop_price": float("nan"),
                    "distance": float("nan"),
                    "status": "rejected",
                    "reason": "standard_deviation_entry_requires_level_1_stop",
                    "timeframes": list(sd_timeframes),
                }
            )
        raw = [item for item in raw if item[0] in expected_sd_stops]
    if sweep_anchor is not None and _timeframe_rank_for_stop(sweep_anchor[0]) < minimum_rank:
        early_audit.append(
            {
                "name": sweep_anchor[0],
                "reference_price": float(sweep_anchor[1]),
                "stop_price": float("nan"),
                "distance": float("nan"),
                "status": "rejected",
                "reason": "below_entry_timeframe_floor",
                "timeframe_floor": normalized_floor,
            }
        )
        sweep_anchor = None
    if sweep_anchor is not None:
        # A live sweep is the invalidation event for this setup. Do not let a
        # stale pivot, session level, or another timeframe replace its wick.
        for name, level in raw:
            if name != sweep_anchor[0]:
                early_audit.append(
                    {
                        "name": name,
                        "reference_price": float(level),
                        "stop_price": float("nan"),
                        "distance": float("nan"),
                        "status": "rejected",
                        "reason": "active_sweep_wick_is_stop_anchor",
                    }
                )
        raw = [sweep_anchor]
    smt_tfs = [normalize_timeframe(str(tf)) for tf in htf]
    smt_bullish = _flag(row, "smt_bullish") or any(
        _flag(row, f"{tf}_smt_bullish") for tf in smt_tfs
    )
    smt_bearish = _flag(row, "smt_bearish") or any(
        _flag(row, f"{tf}_smt_bearish") for tf in smt_tfs
    )
    if (direction == 1 and smt_bullish) or (direction == -1 and smt_bearish):
        raw = [("smt_swing", px) if name == swing else (name, px) for name, px in raw]
    before_floor_filter = list(raw)
    if not sd_timeframes:
        raw = [
            (name, price) for name, price in raw if _timeframe_rank_for_stop(name) >= minimum_rank
        ]
    below_floor = {name for name, _ in before_floor_filter} - {name for name, _ in raw}
    for name in sorted(below_floor):
        level = next(float(px) for candidate, px in before_floor_filter if candidate == name)
        early_audit.append(
            {
                "name": name,
                "reference_price": level,
                "stop_price": float("nan"),
                "distance": float("nan"),
                "status": "rejected",
                "reason": "below_entry_timeframe_floor",
                "timeframe_floor": normalized_floor,
            }
        )
    before_filter = list(raw)
    if (
        manipulation == "against"
        and getattr(strategy, "manipulation_filter", "against") == "against"
    ):
        raw = [(name, px) for name, px in raw if "ifvg" not in name and "fvg" not in name]
    elif (
        manipulation == "against"
        and getattr(strategy, "manipulation_filter", "against") == "follow"
    ):
        raw = [(name, px) for name, px in raw if "ifvg" in name or "fvg" in name]
    menu: list[tuple[str, float, float]] = []
    audit: list[dict[str, Any]] = list(early_audit)
    filtered_names = {name for name, _ in before_filter} - {name for name, _ in raw}
    for name in sorted(filtered_names):
        level = next(float(px) for candidate, px in before_filter if candidate == name)
        audit.append(
            {
                "name": name,
                "reference_price": level,
                "stop_price": float("nan"),
                "distance": float("nan"),
                "status": "rejected",
                "reason": "manipulation_filter",
            }
        )
    collapsed = collapse_levels(
        [(name, float(price)) for name, price in raw],
        price_increment=price_increment if candidate_schema_active else None,
    )
    for name, level in collapsed:
        stop = level - buffer if direction == 1 else level + buffer
        # The 1e-10 nudge keeps an exact tick multiple from rounding one increment further
        # out; long stops floor and short stops ceil, so the grid only widens a stop.
        if price_increment is not None:
            units = stop / price_increment
            if direction == 1:
                stop = float(np.floor(units + 1e-10) * price_increment)
            else:
                stop = float(np.ceil(units - 1e-10) * price_increment)
        if (direction == 1 and stop >= entry_price) or (direction == -1 and stop <= entry_price):
            reason = "wrong_side"
        elif abs(entry_price - stop) + 1e-12 < min_dist:
            reason = "below_min_distance"
        else:
            distance = abs(entry_price - stop)
            menu.append((name, float(stop), distance))
            audit.append(
                {
                    "name": name,
                    "reference_price": level,
                    "stop_price": stop,
                    "distance": distance,
                    "status": "eligible",
                    "reason": "",
                }
            )
            continue
        audit.append(
            {
                "name": name,
                "reference_price": level,
                "stop_price": stop,
                "distance": abs(entry_price - stop),
                "status": "rejected",
                "reason": reason,
            }
        )
    for item in audit:
        names = str(item.get("name", "")).split("|")
        provenance = [candidate_meta[name] for name in names if name in candidate_meta]
        if provenance:
            item["provenance"] = provenance
    menu.sort(key=lambda item: item[2])
    return menu, audit


__all__ = ["filter_sl_candidates", "manipulation_state", "stop_buffer", "stop_menu"]
