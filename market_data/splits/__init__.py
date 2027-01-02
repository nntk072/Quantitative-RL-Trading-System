"""Dataset partition and walk-forward split contracts."""

from .definitions import (
    ChronologicalIntervalSplit,
    ChronologicalRole,
    IntervalAssignment,
    ResolvedChronologicalRole,
    RoleSplitCounts,
    get_exposed_window_config,
    get_split_config,
    get_train_start_config,
    get_training_window_config,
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
    "get_exposed_window_config",
    "get_train_start_config",
    "get_training_window_config",
    "make_train_mask",
    "split_chronological_intervals",
    "split_bars",
    "split_train_test",
]
