"""Execution slicing schedules (TWAP, VWAP, Iceberg) and OCO bracket state."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ExecutionSlice:
    """One scheduled child order slice."""

    index: int
    release_time_ns: int
    quantity: float
    display_quantity: float | None = None


def twap_schedule(
    total_qty: float,
    slices: int,
    *,
    start_ns: int,
    interval_ns: int,
) -> tuple[ExecutionSlice, ...]:
    """Split an order into equal-quantity slices spaced evenly in time.

    Args:
        total_qty: Positive total order quantity.
        slices: Positive number of child slices.
        start_ns: Release timestamp of the first slice in nanoseconds.
        interval_ns: Non-negative spacing between consecutive slices in nanoseconds.

    Returns:
        Tuple of child slices whose quantities sum exactly to ``total_qty``.

    Raises:
        ValueError: If any argument is out of range or non-finite.
    """
    if not math.isfinite(total_qty) or total_qty <= 0.0:
        raise ValueError("total_qty must be finite and positive")
    if slices <= 0:
        raise ValueError("slices must be a positive integer")
    if interval_ns < 0:
        raise ValueError("interval_ns must be non-negative")

    base_qty = total_qty / slices
    items: list[ExecutionSlice] = []
    allocated = 0.0
    for idx in range(slices):
        qty = total_qty - allocated if idx == slices - 1 else base_qty
        allocated += qty
        items.append(
            ExecutionSlice(
                index=idx,
                release_time_ns=start_ns + idx * interval_ns,
                quantity=qty,
            )
        )
    return tuple(items)


def vwap_schedule(
    total_qty: float,
    volume_profile: Sequence[float],
    *,
    start_ns: int,
    interval_ns: int,
) -> tuple[ExecutionSlice, ...]:
    """Split an order proportionally to an expected intraday volume profile.

    Args:
        total_qty: Positive total order quantity.
        volume_profile: Non-empty sequence of non-negative weights with positive sum.
        start_ns: Release timestamp of the first slice in nanoseconds.
        interval_ns: Non-negative spacing between consecutive slices in nanoseconds.

    Returns:
        Tuple of child slices whose quantities sum exactly to ``total_qty``.

    Raises:
        ValueError: If ``volume_profile`` is invalid or arguments are out of range.
    """
    if not math.isfinite(total_qty) or total_qty <= 0.0:
        raise ValueError("total_qty must be finite and positive")
    if not volume_profile:
        raise ValueError("volume_profile must be non-empty")
    if interval_ns < 0:
        raise ValueError("interval_ns must be non-negative")
    if any(not math.isfinite(v) or v < 0.0 for v in volume_profile):
        raise ValueError("volume_profile entries must be finite and non-negative")
    weight_sum = sum(volume_profile)
    if weight_sum <= 0.0:
        raise ValueError("volume_profile must have positive sum")

    items: list[ExecutionSlice] = []
    allocated = 0.0
    last_idx = len(volume_profile) - 1
    for idx, weight in enumerate(volume_profile):
        qty = total_qty - allocated if idx == last_idx else total_qty * (weight / weight_sum)
        allocated += qty
        items.append(
            ExecutionSlice(
                index=idx,
                release_time_ns=start_ns + idx * interval_ns,
                quantity=qty,
            )
        )
    return tuple(items)


def iceberg_schedule(
    total_qty: float,
    display_qty: float,
    *,
    start_ns: int = 0,
    min_slice_qty: float = 0.0,
) -> tuple[ExecutionSlice, ...]:
    """Split a large order into displayed iceberg replenishment legs.

    Args:
        total_qty: Positive total order quantity.
        display_qty: Positive maximum visible quantity per leg.
        start_ns: Initial release timestamp in nanoseconds.
        min_slice_qty: Minimum tail quantity; if the final remainder is smaller,
            it is merged into the preceding leg.

    Returns:
        Tuple of iceberg slices whose quantities sum exactly to ``total_qty``.

    Raises:
        ValueError: If quantities are invalid.
    """
    if not math.isfinite(total_qty) or total_qty <= 0.0:
        raise ValueError("total_qty must be finite and positive")
    if not math.isfinite(display_qty) or display_qty <= 0.0:
        raise ValueError("display_qty must be finite and positive")
    if not math.isfinite(min_slice_qty) or min_slice_qty < 0.0:
        raise ValueError("min_slice_qty must be finite and non-negative")

    quantities: list[float] = []
    remaining = total_qty
    while remaining > 0.0:
        leg = min(display_qty, remaining)
        if quantities and leg < min_slice_qty:
            quantities[-1] += leg
            remaining = 0.0
        else:
            quantities.append(leg)
            remaining -= leg

    return tuple(
        ExecutionSlice(
            index=idx,
            release_time_ns=start_ns,
            quantity=qty,
            display_quantity=min(display_qty, qty),
        )
        for idx, qty in enumerate(quantities)
    )


@dataclass
class OcoBracketState:
    """One-cancels-other (OCO) protective stop/target bracket lifecycle state."""

    entry_price: float
    stop_price: float
    target_price: float
    direction: Literal[1, -1]
    status: Literal["open", "stop_filled", "target_filled", "canceled"] = "open"
    stop_active: bool = True
    target_active: bool = True

    def __post_init__(self) -> None:
        """Validate bracket price ordering for long or short direction."""
        if self.direction not in (1, -1):
            raise ValueError("direction must be 1 (long) or -1 (short)")
        if self.direction == 1 and not (self.stop_price < self.entry_price < self.target_price):
            raise ValueError("long OCO requires stop_price < entry_price < target_price")
        if self.direction == -1 and not (self.target_price < self.entry_price < self.stop_price):
            raise ValueError("short OCO requires target_price < entry_price < stop_price")

    def trigger_stop(self) -> None:
        """Mark the stop leg filled and atomically cancel the target leg.

        Raises:
            RuntimeError: If the bracket is no longer open.
        """
        if self.status != "open":
            raise RuntimeError(f"cannot trigger stop when bracket status is {self.status!r}")
        self.status = "stop_filled"
        self.stop_active = False
        self.target_active = False

    def trigger_target(self) -> None:
        """Mark the target leg filled and atomically cancel the stop leg.

        Raises:
            RuntimeError: If the bracket is no longer open.
        """
        if self.status != "open":
            raise RuntimeError(f"cannot trigger target when bracket status is {self.status!r}")
        self.status = "target_filled"
        self.stop_active = False
        self.target_active = False

    def cancel(self) -> None:
        """Cancel both protective legs if still open."""
        if self.status == "open":
            self.status = "canceled"
            self.stop_active = False
            self.target_active = False
