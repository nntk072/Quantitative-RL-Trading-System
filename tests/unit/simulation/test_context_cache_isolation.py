"""Verify Phase 5B entry-idea cache isolation and FeatureRow fast-path parity."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from features.context.entry_ideas import entry_idea_context
from simulation.environment.entries.context_cache import cached_entry_idea_context
from simulation.environment.market_view import FeatureRow


def test_cached_entry_idea_context_isolates_no_zones_clone() -> None:
    col_to_idx = {
        "entry_idea_po3_long": 0,
        "po3_distribution_after_ifvg": 1,
        "M5_po3_distribution_direction": 2,
        "M5_ifvg_bull_active": 3,
        "po3_ifvg_confirmation_tf_code": 4,
        "po3_ifvg_low": 5,
        "po3_ifvg_high": 6,
        "po3_ifvg_time_ns": 7,
        "po3_ifvg_fvg_origin_time_ns": 8,
    }
    values = np.array(
        [1.0, 1.0, 1.0, 1.0, 5.0, 100.0, 102.0, 1_000_000.0, 900_000.0], dtype=np.float64
    )
    row = FeatureRow(values=values, col_to_idx=col_to_idx)
    row_dict = {k: float(values[i]) for k, i in col_to_idx.items()}

    assert entry_idea_context(row, 1, include_zones=False) == entry_idea_context(
        row_dict, 1, include_zones=False
    )
    assert entry_idea_context(row, 1, include_zones=True) == entry_idea_context(
        row_dict, 1, include_zones=True
    )

    env = SimpleNamespace(_episode_identity=1, step_idx=10)
    no_zones = cached_entry_idea_context(env, row, 1, include_zones=False)
    full = cached_entry_idea_context(env, row, 1, include_zones=True)

    assert no_zones["zones"] == []
    assert len(full["zones"]) == 2

    # Mutating the no_zones dict must not corrupt full_context
    no_zones["ideas"].append("fake_idea")
    no_zones["timeframes"]["po3"].append("W1")
    no_zones["standard_deviation_timeframes"].append("H4")
    assert "fake_idea" not in full["ideas"]
    assert "W1" not in full["timeframes"]["po3"]
    assert "H4" not in full["standard_deviation_timeframes"]
