"""Dataset partition and walk-forward split contracts."""

from .definitions import (
    ChronologicalIntervalSplit,
    ChronologicalRole,
    IntervalAssignment,
    ResolvedChronologicalRole,
    RoleSplitCounts,
    get_split_config,
    get_train_start_config,
    make_train_mask,
    split_bars,
    split_chronological_intervals,
    split_train_test,
)

__all__ = [
    "ChronologicalIntervalSplit",
    "ChronologicalRole",
    "IntervalAssignment",
    "ResolvedChronologicalRole",
    "RoleSplitCounts",
    "get_split_config",
    "get_train_start_config",
    "make_train_mask",
    "split_chronological_intervals",
    "split_bars",
    "split_train_test",
]
