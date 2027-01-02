"""Peak-to-trough drawdown contract shared by evaluation metrics and trading baselines."""

from __future__ import annotations

import pytest

from evaluation.metrics.performance import max_drawdown
from trading.account.drawdown import max_drawdown_fraction


def test_drawdown_is_the_largest_fall_from_a_running_peak() -> None:
    assert max_drawdown_fraction([100.0, 120.0, 90.0, 110.0, 80.0]) == pytest.approx(1 / 3)


def test_empty_and_monotonic_paths_have_no_drawdown() -> None:
    assert max_drawdown_fraction([]) == 0.0
    assert max_drawdown_fraction([100.0, 101.0, 105.0]) == 0.0


def test_performance_metric_delegates_to_the_shared_function() -> None:
    path = [100.0, 120.0, 90.0, 110.0, 80.0]
    assert max_drawdown(path) == max_drawdown_fraction(path)
