from __future__ import annotations

import pandas as pd
from scripts.research.analysis.evaluation.score_rule_baselines import _period_scope

from configuration import load_config
from market_data.splits.definitions import get_exposed_window_config

EXPOSED = ("2026-01-01", "2026-10-16")


def test_base_config_exposed_window_is_the_report_only_window() -> None:
    assert get_exposed_window_config(load_config()) == EXPOSED


def test_exposed_interval_and_partial_overlaps_are_report_only() -> None:
    for index in (
        pd.DatetimeIndex(["2026-02-01", "2026-02-02"]),
        pd.DatetimeIndex(["2025-12-31", "2026-01-02"]),
        pd.DatetimeIndex(["2026-10-16", "2026-10-17"]),
    ):
        scope = _period_scope(index, EXPOSED)

        assert scope["role"] == "exposed_report_only"
        assert scope["confirmatory"] is False


def test_other_intervals_are_unclassified_not_holdouts() -> None:
    scope = _period_scope(pd.DatetimeIndex(["2025-01-01", "2025-12-31"]), EXPOSED)

    assert scope["role"] == "unclassified_non_confirmatory"
    assert scope["confirmatory"] is False


def test_empty_interval_has_no_period_claim() -> None:
    scope = _period_scope(pd.DatetimeIndex([]), EXPOSED)

    assert scope == {
        "role": "empty",
        "confirmatory": False,
        "start": None,
        "end": None,
    }
