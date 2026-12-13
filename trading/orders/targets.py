"""Structural target candidate construction and market-level selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from features.context.swing_retracement import SWING_LEVELS, level_token
from trading.column_schema import suffix_columns
from trading.orders.timeframes import (
    normalize_timeframe,
    reference_timeframe,
    timeframe_index,
)

_PRICE_TOL = 1e-4


def collapse_levels(
    items: list[tuple[str, float]], *, price_increment: float | None = None
) -> list[tuple[str, float]]:
    """Merge equal levels and join their names with ``|``.

    Without ``price_increment`` two prices merge when they differ by at most
    ``1e-4``; with it they merge when they round to the same tick. Non-finite
    prices are dropped. The first price seen is kept for a merged group.

    Args:
        items: ``(name, price)`` pairs in input order.
        price_increment: Tick size used to compare prices, or ``None`` for the
            absolute ``1e-4`` tolerance.

    Returns:
        ``(joined_names, price)`` pairs in first-seen order.

    Raises:
        ValueError: If ``price_increment`` is given and is not finite and positive.
    """
    if price_increment is not None and (not np.isfinite(price_increment) or price_increment <= 0.0):
        raise ValueError("price_increment must be finite and positive")
    groups: list[tuple[str, float]] = []
    keys: list[int | float] = []
    for name, price in items:
        px = float(price)
        if not np.isfinite(px):
            continue
        key: int | float = int(np.rint(px / price_increment)) if price_increment is not None else px
        merged = False
        for i, (names, kept) in enumerate(groups):
            same_level = (
                key == keys[i] if price_increment is not None else abs(px - kept) <= _PRICE_TOL
            )
            if same_level:
                parts = names.split("|")
                if name not in parts:
                    groups[i] = (names + "|" + name, kept)
                merged = True
                break
        if not merged:
            groups.append((name, px))
            keys.append(key)
    return groups


def target_menu(
    *,
    direction: int,
    entry_price: float,
    row: Any,
    stop_dist: float,
    max_tp_distance: float,
    rr_bounds: tuple[float, float] | None = None,
    htf: tuple[str, ...] = ("M5", "M15", "H1"),
    front_run_pts: float = 0.0,
    price_increment: float | None = None,
    source_prices: dict[str, float] | None = None,
    min_timeframe: str | None = None,
    include_projections: bool = True,
) -> list[tuple[str, float, float]]:
    """Build eligible take-profit prices from reward-risk and market-structure levels.

    Candidates are the direction's swing, session, previous-day and
    previous-week levels, higher-timeframe swings, active order-block and gap
    levels, and (optionally) swing-leg extensions. A candidate is dropped when
    it is not finite and positive, belongs to a timeframe below
    ``min_timeframe``, has a ``<name>_confirmed_at`` later than the row's
    decision time (or the row has no timestamp), is not beyond ``entry_price``
    in the trade direction, is nearer than ``stop_dist`` (tolerance ``1e-12``),
    or is farther than ``max_tp_distance`` (tolerance ``1e-9``). The reward-to-risk
    window is applied last; see the comment at that step.

    With ``price_increment``, long levels floor and short levels ceil to the
    tick (never beyond the level), after ``front_run_pts`` is moved toward
    entry. Mutates ``source_prices`` in place when it is supplied.

    Args:
        direction: Trade direction, positive for long and negative for short.
        entry_price: Proposed entry price.
        row: Current feature row containing structure levels.
        stop_dist: Stop distance in price units.
        max_tp_distance: Maximum permitted target distance.
        rr_bounds: Optional inclusive reward-risk bounds.
        htf: Higher timeframes whose structure levels may be considered.
        front_run_pts: Offset used to avoid placing targets directly on levels.
        price_increment: Optional instrument tick size.
        source_prices: Optional explicit source-level prices.
        include_projections: Whether standard-deviation extensions count as levels.
        min_timeframe: Optional minimum timeframe accepted for a target.

    Returns:
        ``(names, price, distance_from_entry)`` triples sorted nearest first.

    Raises:
        ValueError: If ``direction`` is not ``-1`` or ``1``, ``front_run_pts``
            is negative or non-finite, ``price_increment`` is not finite and
            positive, or an ``htf`` or ``min_timeframe`` label is unknown.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    if not np.isfinite(front_run_pts) or front_run_pts < 0.0:
        raise ValueError("front_run_pts must be finite and nonnegative")
    if price_increment is not None and (not np.isfinite(price_increment) or price_increment <= 0.0):
        raise ValueError("price_increment must be finite and positive")
    for timeframe in htf:
        timeframe_index(str(timeframe))
    if direction == 1:
        names = [
            "last_swing_high",
            "asian_high",
            "london_high",
            "prev_day_high",
            "ctx_prev_week_high",
            "sweep_high_level",
        ]
        gap_suffixes = ("ifvg_bear_low", "fvg_bear_low")
        swing_name = "last_swing_high"
        ob_target_stem = "ob_bear_high"
    else:
        names = [
            "last_swing_low",
            "asian_low",
            "london_low",
            "prev_day_low",
            "ctx_prev_week_low",
            "sweep_low_level",
        ]
        gap_suffixes = ("ifvg_bull_high", "fvg_bull_high")
        swing_name = "last_swing_low"
        ob_target_stem = "ob_bull_low"
    raw: list[tuple[str, float]] = []
    for name in names:
        level = finite_level(row, name)
        if level is not None:
            raw.append((name, level))
    for tf in htf:
        tf_up = normalize_timeframe(str(tf))
        level = finite_level(row, f"{tf_up}_{swing_name}")
        if level is not None:
            raw.append((f"{tf_up}_{swing_name}", level))
    row_columns = getattr(row, "index", ())
    for column_name in suffix_columns(row_columns, (ob_target_stem,)):
        active_name = column_name.removesuffix("_low").removesuffix("_high") + "_active"
        if finite_level(row, active_name) == 1.0:
            level = finite_level(row, column_name)
            if level is not None:
                raw.append((column_name, level))
    raw.extend(suffixed_levels(row, gap_suffixes))
    # TP extensions belong to the confirmed swing leg and are available to
    # every entry idea. The stop menu keeps its separate, nearer-level cap.
    # Projections are prices the market may never have traded; a caller can leave them out.
    if include_projections:
        raw.extend(deviation_candidates(row, allow_extreme_extension=True))
    # An inactive gap or zone is stored as 0, which is not a price.
    raw = [(name, level) for name, level in raw if level > 0.0]
    if source_prices is not None:
        source_prices.update((name, float(price)) for name, price in raw)
    # A known confirmation after the decision is never eligible. The pivot
    # origin (`*_time`) is not a confirmation time and is not used here.
    decision_at = getattr(row, "name", None)
    if not isinstance(decision_at, pd.Timestamp):
        decision_at = None
    available: list[tuple[str, float]] = []
    minimum_rank = timeframe_index(min_timeframe) if min_timeframe is not None else 0
    for name, level in raw:
        if timeframe_index(reference_timeframe(name)) < minimum_rank:
            continue
        confirmed_at = row.get(f"{name}_confirmed_at") if hasattr(row, "get") else None
        if confirmed_at is not None and not pd.isna(confirmed_at):
            if decision_at is None:
                continue  # explicit availability requires an actual decision clock
            try:
                if pd.Timestamp(confirmed_at) > decision_at:
                    continue
            except (TypeError, ValueError):
                continue  # fail closed on invalid or timezone-incompatible metadata
        available.append((name, level))
    room = float(max_tp_distance) if max_tp_distance is not None else float("nan")
    ranked: list[tuple[str, float, float, bool]] = []
    rr_lo, rr_hi = (
        (float(rr_bounds[0]), float(rr_bounds[1]))
        if rr_bounds is not None
        else (float("-inf"), float("inf"))
    )
    for name, level in collapse_levels(available):
        if front_run_pts:
            level = float(level) - direction * float(front_run_pts)
        if price_increment is not None:
            units = level / price_increment
            if direction == 1:
                level = float(np.floor(units + 1e-10) * price_increment)
            else:
                level = float(np.ceil(units - 1e-10) * price_increment)
        if direction == 1 and level <= entry_price:
            continue
        if direction == -1 and level >= entry_price:
            continue
        dist = abs(level - entry_price)
        if dist + 1e-12 < stop_dist:
            continue
        if np.isfinite(room) and dist > room + 1e-9:
            continue
        implied = dist / stop_dist if stop_dist > 1e-12 else float("inf")
        ranked.append((name, float(level), dist, rr_lo - 1e-9 <= implied <= rr_hi + 1e-9))
    # The configured strategy.risk.rr_range is the window this menu must enforce, so a
    # level outside it is dropped whenever any level lies inside it. Only when no level
    # lies inside does the full ranked list stay, so a setup is not rejected solely for
    # lack of a structural level in the window.
    legal = [item for item in ranked if item[3]]
    chosen = legal or ranked
    menu = [(name, level, dist) for name, level, dist, _in_range in chosen]
    if price_increment is not None or front_run_pts:
        # Different original references can map to the same executable tick.
        deduped = collapse_levels([(name, level) for name, level, _ in menu])
        menu = [(name, px, abs(px - entry_price)) for name, px in deduped]
    menu.sort(key=lambda item: item[2])
    return menu


def deviation_candidates(
    row: Any, *, allow_extreme_extension: bool = False
) -> list[tuple[str, float]]:
    """Use extensions of already-created swing legs as TP levels.

    Prices are precomputed from the latest *confirmed* swing source on each
    timeframe. Recomputing from current bars or session ranges here could make
    target choices disagree with the feature/plot source.

    Args:
        row: Feature row whose ``index`` names the precomputed level columns.
        allow_extreme_extension: If true, include levels down to -8.0; otherwise
            only levels at or above -4.0.

    Returns:
        ``(column_name, price)`` pairs for finite levels, in column order.
    """
    minimum_level = -8.0 if allow_extreme_extension else -4.0
    out: list[tuple[str, float]] = []
    for column, configured_level in _deviation_level_columns(getattr(row, "index", ())):
        level = finite_level(row, column)
        if level is not None and configured_level >= minimum_level:
            out.append((column, level))
    return out


_DEVIATION_COLUMN_CACHE: dict[int, tuple[Any, tuple[tuple[str, float], ...]]] = {}


def _deviation_level_columns(columns: Any) -> tuple[tuple[str, float], ...]:
    """Return (column, configured level) for every column naming a standard-deviation level.

    The match depends only on column names, so it is computed once per column index object.
    Columns are kept in index order and each takes the first matching level name.

    Args:
        columns: Column index of the feature frame.

    Returns:
        Matching column names with their configured levels, in column order.
    """
    cached = _DEVIATION_COLUMN_CACHE.get(id(columns))
    if cached is not None and cached[0] is columns:
        return cached[1]
    levels_by_name = {
        f"standard_deviation_level_{level_token(level)}_price": level for level in SWING_LEVELS
    }
    matched: list[tuple[str, float]] = []
    for raw_column in columns:
        column = str(raw_column)
        for name, value in levels_by_name.items():
            if column == name or column.endswith(f"_{name}"):
                matched.append((column, value))
                break
    result = tuple(matched)
    if len(_DEVIATION_COLUMN_CACHE) >= 64:
        _DEVIATION_COLUMN_CACHE.clear()
    _DEVIATION_COLUMN_CACHE[id(columns)] = (columns, result)
    return result


def suffixed_levels(row: Any, suffixes: tuple[str, ...]) -> list[tuple[str, float]]:
    """Collect finite row values whose column names match a requested suffix.

    Args:
        row: Series-like feature row with an index and ``get`` method.
        suffixes: Exact names or suffixes identifying target-level columns.

    Returns:
        Matching column names and finite price levels in row order.
    """
    index = getattr(row, "index", ())
    found: list[tuple[str, float]] = []
    for text in suffix_columns(index, suffixes):
        level = finite_level(row, text)
        if level is not None:
            found.append((text, level))
    return found


def finite_level(row: Any, name: str) -> float | None:
    """Read one finite price level from a Series-like feature row.

    Args:
        row: Feature row containing named levels.
        name: Column whose numeric value is requested.

    Returns:
        The finite level, or ``None`` when it is absent or invalid.
    """
    index = getattr(row, "index", None)
    if index is not None and name not in index:
        return None
    try:
        value = float(row.get(name, np.nan))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value


__all__ = [
    "collapse_levels",
    "deviation_candidates",
    "finite_level",
    "normalize_timeframe",
    "suffixed_levels",
    "target_menu",
]
