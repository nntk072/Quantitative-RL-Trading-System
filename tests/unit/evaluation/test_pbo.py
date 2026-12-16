from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics.pbo import probability_of_backtest_overfitting


def test_pbo_is_low_when_one_trial_has_consistent_alpha() -> None:
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.01, size=(240, 6))
    alpha = rng.normal(0.005, 0.004, size=(240, 1))
    matrix = np.hstack([alpha, noise])
    result = probability_of_backtest_overfitting(matrix, n_submatrices=8)
    assert result.n_combinations == 70
    assert result.pbo < 0.25
    assert not result.is_overfit


def test_pbo_is_high_for_pure_zero_mean_noise_trials() -> None:
    rng = np.random.default_rng(0)
    # Alternating submatrix regimes + noise guarantee half-sample winners reverse OOS.
    regime = np.repeat([0.02, -0.02, 0.02, -0.02, 0.02, -0.02, 0.02, -0.02], 20)
    a = regime + rng.normal(0.0, 0.005, size=160)
    b = -regime + rng.normal(0.0, 0.005, size=160)
    matrix = np.column_stack([a, b])
    result = probability_of_backtest_overfitting(matrix, n_submatrices=8)
    assert result.n_combinations == 70
    assert result.pbo >= 0.5
    assert result.is_overfit


def test_pbo_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="2-dimensional"):
        probability_of_backtest_overfitting(np.zeros(10))
    with pytest.raises(ValueError, match="at least 2"):
        probability_of_backtest_overfitting(np.zeros((20, 1)))
    with pytest.raises(ValueError, match="even integer"):
        probability_of_backtest_overfitting(np.zeros((20, 2)), n_submatrices=5)
