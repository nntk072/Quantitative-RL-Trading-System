"""Phase scheduler: feeds N lanes' bar events to independent engines in global time order.

ENGINE-REUSE-TRIAL open item 4 (engine_selection.md section 7): stepped multi-lane batching needs
each lane's quotes fed in global time order. This module merges the lanes' strictly increasing bar
timestamps into one ordered schedule, then drives each lane's engine in that order. A lane's engine
never sees another lane's events, so the scheduler adds no shared state.

The merge is stable: events with equal timestamps run in ascending lane index.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class StepEngine(Protocol):
    """The part of an engine the scheduler drives: a reset and a step per bar."""

    def reset(self) -> Any:
        """Start the episode and return its first record."""
        ...

    def step(self, action: int) -> Any:
        """Advance one bar with an action and return its record."""
        ...


@dataclass(frozen=True)
class LaneEvent:
    """One bar of one lane in the global schedule.

    Attributes:
        ts_ns: Bar timestamp in UTC nanoseconds.
        lane: Lane index.
        bar: Bar index within the lane, starting at 0.
    """

    ts_ns: int
    lane: int
    bar: int


def schedule(lane_ts: Sequence[Sequence[int]]) -> list[LaneEvent]:
    """Merge each lane's bar timestamps into one globally ordered schedule.

    Args:
        lane_ts: Per lane, the bar timestamps in nanoseconds, strictly increasing.

    Returns:
        Every bar of every lane, ordered by timestamp, then by lane index.

    Raises:
        ValueError: If a lane's timestamps are not strictly increasing.
    """
    events: list[LaneEvent] = []
    for lane, stamps in enumerate(lane_ts):
        values = np.asarray(stamps, dtype=np.int64)
        if values.size > 1 and bool(np.any(np.diff(values) <= 0)):
            raise ValueError(f"lane {lane} timestamps are not strictly increasing")
        events.extend(LaneEvent(int(t), lane, bar) for bar, t in enumerate(values.tolist()))
    events.sort(key=lambda event: (event.ts_ns, event.lane))
    return events


def run_lanes(
    engines: Sequence[StepEngine],
    lane_ts: Sequence[Sequence[int]],
    actions: Sequence[Sequence[int]],
) -> list[list[Any]]:
    """Drive every lane's engine in global time order and return each lane's records.

    Lane ``k`` calls ``reset`` on its first bar, then ``step(actions[k][i])`` for its bar ``i + 1``.
    Each lane must have exactly one action per bar after the first.

    Args:
        engines: One engine per lane; each engine is used by that lane only.
        lane_ts: Bar timestamps per lane, strictly increasing.
        actions: Actions per lane, one fewer than the lane's bars.

    Returns:
        Per lane, the records in bar order (the reset record first).

    Raises:
        ValueError: If the lane counts differ, or a lane has the wrong number of actions.
    """
    if not (len(engines) == len(lane_ts) == len(actions)):
        raise ValueError("engines, timestamps and actions must have one entry per lane")
    for lane, (stamps, lane_actions) in enumerate(zip(lane_ts, actions, strict=True)):
        if len(lane_actions) != max(len(stamps) - 1, 0):
            raise ValueError(f"lane {lane} needs one action per bar after the first")
    records: list[list[Any]] = [[] for _ in engines]
    for event in schedule(lane_ts):
        engine = engines[event.lane]
        if event.bar == 0:
            records[event.lane].append(engine.reset())
        else:
            records[event.lane].append(engine.step(actions[event.lane][event.bar - 1]))
    return records


__all__ = ["LaneEvent", "run_lanes", "schedule"]
