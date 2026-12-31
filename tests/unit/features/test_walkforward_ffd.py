from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.pipeline.walkforward_feature_fitting import (
    FixedWidthFractionalDifferenceState,
    apply_fixed_width_fractional_difference,
    fixed_width_fractional_difference_state,
)


def test_fixed_width_fractional_difference_matches_pinned_weight_fixture() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0], name="close")
    state = fixed_width_fractional_difference_state(0.5, 0.1)

    transformed = apply_fixed_width_fractional_difference(series, state)

    assert state.weights == pytest.approx((1.0, -0.5, -0.125))
    assert transformed.iloc[:2].isna().all()
    assert transformed.iloc[2:].to_numpy() == pytest.approx([1.875, 2.25])


def test_fixed_width_fractional_difference_is_prefix_stable_and_future_blind() -> None:
    state = fixed_width_fractional_difference_state(0.4, 0.05)
    prefix = pd.Series([2.0, 3.0, 5.0, 8.0, 13.0])
    extended = pd.concat([prefix, pd.Series([1e12, -1e12])], ignore_index=True)

    expected = apply_fixed_width_fractional_difference(prefix, state)
    actual = apply_fixed_width_fractional_difference(extended, state).iloc[: len(prefix)]

    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_fixed_width_fractional_difference_preserves_upstream_forward_fill_gaps() -> None:
    series = pd.Series([np.nan, 2.0, np.nan, 4.0, 8.0])
    state = fixed_width_fractional_difference_state(0.5, 0.1)

    transformed = apply_fixed_width_fractional_difference(series, state)

    assert transformed.iloc[:3].isna().all()
    assert transformed.iloc[3] == pytest.approx(2.75)
    assert transformed.iloc[4] == pytest.approx(5.75)


@pytest.mark.parametrize("degree,threshold", [(float("nan"), 0.1), (1.1, 0.1), (0.5, 0.0)])
def test_fixed_width_fractional_difference_rejects_invalid_frozen_parameters(
    degree: float, threshold: float
) -> None:
    with pytest.raises(ValueError):
        fixed_width_fractional_difference_state(degree, threshold)


def test_fixed_width_fractional_difference_parameters_change_weights() -> None:
    first = fixed_width_fractional_difference_state(0.4, 0.05)
    different_degree = fixed_width_fractional_difference_state(0.5, 0.05)
    different_threshold = fixed_width_fractional_difference_state(0.4, 0.01)

    assert first.weights != different_degree.weights
    assert first.weights != different_threshold.weights


def test_fixed_width_fractional_difference_state_derives_and_validates_weights() -> None:
    state = FixedWidthFractionalDifferenceState(0.5, 0.1)

    assert state.weights == pytest.approx((1.0, -0.5, -0.125))
    with pytest.raises(ValueError, match="degree"):
        FixedWidthFractionalDifferenceState(1.5, 0.1)
    with pytest.raises(TypeError):
        FixedWidthFractionalDifferenceState(0.5, 0.1, (100.0,))  # type: ignore[call-arg]
