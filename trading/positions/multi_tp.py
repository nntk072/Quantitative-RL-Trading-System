"""Multi-target position invariants."""

from __future__ import annotations

import math

from trading.execution import Position


def target_close_size(pos: Position, slot_num: int, *, is_final: bool) -> float:
    """Return a target leg's close size while preserving a configured runner.

    The size is ``fraction * initial size`` rounded to two decimals and capped
    at the remaining size. The final leg closes everything unless an EMA runner
    fraction is configured, in which case at least that runner share stays open.
    A slot with no configured target, or a non-positive result, closes the
    remaining size.

    Args:
        pos: Position containing initial size and target allocation settings.
        slot_num: Take-profit slot being closed.
        is_final: Whether this is the last active target slot.

    Returns:
        Lot size to close while retaining the configured runner when applicable.
    """
    init_size = float(pos.tp_initial_size or pos.initial_size or pos.size)
    fractions = tuple(float(value) for value in pos.tp_lot_fractions)
    active_slots = [
        slot
        for slot in (1, 2, 3)
        if (pos.tp_hit_mask & (1 << (slot - 1))) or getattr(pos, f"tp{slot}_price") is not None
    ]
    runner_fraction = float(pos.ema_runner_fraction)
    if is_final and runner_fraction <= 0.0:
        return float(pos.size)
    try:
        fraction_index = active_slots.index(slot_num)
    except ValueError:
        # Not an active target slot: no leg exists, so nothing is closed.
        return 0.0
    fraction = (
        fractions[fraction_index]
        if fraction_index < len(fractions)
        else 1.0 / max(1, len(active_slots))
    )
    close_size = min(round(fraction * init_size, 2), float(pos.size))
    if is_final and runner_fraction > 0.0:
        minimum_runner = round(init_size * runner_fraction, 2)
        close_size = min(close_size, max(0.0, float(pos.size) - minimum_runner))
    # A leg that rounds to zero (or is clamped away by the runner) closes nothing.
    # It must not fall back to the whole position: callers consume the slot instead.
    return close_size if close_size > 0.0 else 0.0


def reorder_remaining_targets(
    pos: Position, *, point_size: float, price_tolerance: float = 1e-8
) -> None:
    """Disable invalid remaining TP slots without fabricating target prices.

    Mutates ``pos`` in place. A slot that has not been hit is cleared when its
    price is not finite, is not beyond the entry by more than the tolerance in
    the trade direction, or does not move strictly farther than the previous
    kept slot. ``tp_price`` is then set to the first remaining slot price, or
    ``None``.

    Args:
        pos: Position whose ``tp1_price``..``tp3_price`` are checked and edited.
        point_size: Price increment; half of it is the minimum tolerance.
        price_tolerance: Minimum price tolerance for the comparisons.
    """
    tol = max(float(price_tolerance), float(point_size) / 2.0)
    last_price: float | None = None
    for slot in (1, 2, 3):
        bit = 1 << (slot - 1)
        attr = f"tp{slot}_price"
        level = getattr(pos, attr)
        if level is None or (pos.tp_hit_mask & bit):
            continue
        price = float(level)
        valid = math.isfinite(price) and (
            (pos.direction == 1 and price > pos.entry_price + tol)
            or (pos.direction == -1 and price < pos.entry_price - tol)
        )
        if valid and last_price is not None:
            valid = price > last_price + tol if pos.direction == 1 else price < last_price - tol
        if not valid:
            setattr(pos, attr, None)
        else:
            last_price = price
    if hasattr(pos, "tp_price"):
        pos.tp_price = next(
            (
                getattr(pos, f"tp{slot}_price")
                for slot in (1, 2, 3)
                if getattr(pos, f"tp{slot}_price") is not None
            ),
            None,
        )
