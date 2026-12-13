"""Coverage of features.kernels: Polars rolling kernels and the pandas differential check."""

from __future__ import annotations

import numpy as np
import pytest

from features.kernels.differential import KernelComparison, compare
from features.kernels.polars_rolling import rolling_frame


def test_rolling_frame_uses_trailing_windows_and_nulls_before_min_periods() -> None:
    """Rows before min_periods are null; later rows use the trailing window ending at the row."""
    frame = rolling_frame([1.0, 2.0, 3.0, 4.0], window=2, min_periods=2)

    assert list(frame.columns) == ["mean", "std", "min", "max"]
    assert frame["mean"].to_list() == [None, 1.5, 2.5, 3.5]
    assert frame["min"].to_list() == [None, 1.0, 2.0, 3.0]
    assert frame["max"].to_list() == [None, 2.0, 3.0, 4.0]
    std = frame["std"].to_list()
    assert std[0] is None
    assert std[1:] == pytest.approx([float(np.std([1.0, 2.0], ddof=1))] * 3)


def test_rolling_frame_accepts_arrays_and_min_periods_of_one() -> None:
    """A NumPy input with min_periods of one emits the running mean from the first row."""
    frame = rolling_frame(np.array([5.0, 7.0]), window=3, min_periods=1)
    assert frame["mean"].to_list() == [5.0, 6.0]


def test_window_of_one_returns_each_value_as_its_own_extremes() -> None:
    """A window of one makes the minimum and maximum equal to the input row."""
    frame = rolling_frame([2.0, 4.0], window=1, min_periods=1)
    assert frame["min"].to_list() == [2.0, 4.0]
    assert frame["max"].to_list() == [2.0, 4.0]


@pytest.mark.parametrize("window", [0, -2])
def test_window_below_one_is_refused(window: int) -> None:
    """A window smaller than one is refused before any values are read."""
    with pytest.raises(ValueError, match="window must be at least 1"):
        rolling_frame([1.0], window=window, min_periods=1)


@pytest.mark.parametrize("min_periods", [0, 4])
def test_min_periods_outside_one_to_window_is_refused(min_periods: int) -> None:
    """min_periods must lie between one and the window length."""
    with pytest.raises(ValueError, match="min_periods must be between 1 and window"):
        rolling_frame([1.0, 2.0, 3.0], window=3, min_periods=min_periods)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_refused(bad: float) -> None:
    """Rolling kernels refuse NaN and infinite inputs instead of filling them."""
    with pytest.raises(ValueError, match="finite"):
        rolling_frame([1.0, bad, 3.0], window=2, min_periods=1)


def test_compare_agrees_with_pandas_after_warm_up() -> None:
    """Polars and pandas agree on every statistic and their null patterns line up."""
    result = compare([1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0], window=3, min_periods=3)

    assert set(result.max_abs_difference) == {"mean", "std", "min", "max"}
    assert all(result.nulls_match.values())
    assert result.within(1e-9)


def test_compare_accepts_an_array_with_min_periods_below_the_window() -> None:
    """A NumPy array with min_periods below the window agrees with pandas."""
    result = compare(np.array([1.0, 2.0, 4.0, 8.0]), window=3, min_periods=2)
    assert result.within(1e-9)


def test_compare_reports_zero_difference_when_no_row_is_comparable() -> None:
    """With the window longer than the series every statistic is null, so the difference is zero."""
    result = compare([1.0, 2.0], window=5, min_periods=5)

    assert result.max_abs_difference == {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    assert result.within(0.0)


def test_within_requires_every_difference_and_null_pattern_to_pass() -> None:
    """Within is true only when every difference is under tolerance and every null pattern matches."""
    assert KernelComparison({"mean": 0.0, "std": 1e-12}, {"mean": True, "std": True}).within(1e-9)
    assert not KernelComparison({"mean": 0.5}, {"mean": True}).within(0.1)
    assert not KernelComparison({"mean": 0.0}, {"mean": False}).within(0.1)
