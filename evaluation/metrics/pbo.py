"""Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting.

Implements Bailey, Borwein, López de Prado, and Zhu (2014): given a matrix of
``(T, N)`` aligned return observations across ``N`` candidate trials, partition time
into ``S`` equal-length submatrices, evaluate all balanced ``S/2`` vs ``S/2`` splits,
and compute the fraction of splits where the in-sample Sharpe winner ranks below the
median out-of-sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from artifacts.promotion import StatisticalGate

from .deflated_sharpe import (
    deflated_sharpe_probability,
    expected_maximum_sharpe,
    return_moments,
)


@dataclass(frozen=True, slots=True)
class PBOResult:
    """Summary of CSCV Probability of Backtest Overfitting across balanced splits."""

    pbo: float
    logits: tuple[float, ...]
    n_combinations: int
    n_submatrices: int
    n_trials: int
    is_overfit: bool


def _column_sharpe(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return per-column non-annualized Sharpe (mean / std, 0.0 for flat columns).

    Args:
        matrix: Two-dimensional return matrix of shape ``(n_bars, n_trials)``.

    Returns:
        One-dimensional array of per-column non-annualized Sharpe ratios.
    """
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0, ddof=1)
    return np.where(stds > 0.0, means / stds, 0.0)


def probability_of_backtest_overfitting(
    returns_matrix: ArrayLike,
    *,
    n_submatrices: int = 8,
    overfit_threshold: float = 0.5,
) -> PBOResult:
    """Compute CSCV Probability of Backtest Overfitting (PBO) for a trial return matrix.

    Args:
        returns_matrix: Two-dimensional array of shape ``(n_bars, n_trials)`` with finite returns.
        n_submatrices: Even number of chronological submatrices ``S >= 4``.
        overfit_threshold: PBO threshold above which ``is_overfit`` is set.

    Returns:
        ``PBOResult`` with ``pbo`` in ``[0, 1]`` and per-split logits.

    Raises:
        ValueError: If ``returns_matrix`` is not 2D, contains non-finite values, has fewer than
            2 trials, ``n_submatrices`` is odd or below 4, or ``n_bars < n_submatrices * 2``.
    """
    arr = np.asarray(returns_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("returns_matrix must be 2-dimensional (n_bars, n_trials)")
    if not np.isfinite(arr).all():
        raise ValueError("returns_matrix must contain only finite values")
    n_bars, n_trials = arr.shape
    if n_trials < 2:
        raise ValueError("CSCV PBO requires at least 2 candidate trials")
    if isinstance(n_submatrices, bool) or n_submatrices < 4 or n_submatrices % 2 != 0:
        raise ValueError("n_submatrices must be an even integer >= 4")
    usable = (n_bars // n_submatrices) * n_submatrices
    if usable < n_submatrices * 2:
        raise ValueError("returns_matrix has too few observations per submatrix")

    trimmed = arr[:usable]
    blocks = np.split(trimmed, n_submatrices, axis=0)
    half = n_submatrices // 2
    all_indices = set(range(n_submatrices))

    logits: list[float] = []
    below_median = 0
    eps = 1.0 / (n_trials + 1.0)
    for is_combo in combinations(range(n_submatrices), half):
        oos_combo = tuple(sorted(all_indices.difference(is_combo)))
        is_mat = np.concatenate([blocks[i] for i in is_combo], axis=0)
        oos_mat = np.concatenate([blocks[i] for i in oos_combo], axis=0)
        is_sharpe = _column_sharpe(is_mat)
        oos_sharpe = _column_sharpe(oos_mat)
        best_trial = int(np.argmax(is_sharpe))
        # Relative OOS rank in (0, 1): 1.0 = best OOS, 0.0 = worst OOS.
        oos_rank = float(np.sum(oos_sharpe <= oos_sharpe[best_trial])) / float(n_trials + 1)
        omega = min(max(oos_rank, eps), 1.0 - eps)
        if omega <= 0.5:
            below_median += 1
        logits.append(float(np.log(omega / (1.0 - omega))))

    n_combinations = len(logits)
    pbo = float(below_median / n_combinations)
    return PBOResult(
        pbo=pbo,
        logits=tuple(logits),
        n_combinations=n_combinations,
        n_submatrices=n_submatrices,
        n_trials=n_trials,
        is_overfit=pbo > overfit_threshold,
    )


def build_statistical_gate(
    returns: ArrayLike,
    *,
    n_trials: int,
    sharpe_std: float,
    returns_matrix: ArrayLike | None = None,
    n_submatrices: int = 8,
    seed_count: int = 1,
    min_dsr: float = 0.95,
    max_pbo: float = 0.50,
    min_seeds: int = 1,
    validate: bool = True,
) -> StatisticalGate:
    """Evaluate Deflated Sharpe Ratio and optional CSCV PBO into a promotion gate.

    Args:
        returns: One-dimensional return series for the selected candidate strategy.
        n_trials: Number of configurations evaluated during selection.
        sharpe_std: Cross-trial standard deviation of candidate Sharpe ratios.
        returns_matrix: Optional ``(n_bars, n_trials)`` return matrix for CSCV PBO.
        n_submatrices: Even number of submatrices passed to PBO when
            ``returns_matrix`` is supplied.
        seed_count: Number of independent training seeds supporting the candidate.
        min_dsr: Minimum required Deflated Sharpe Ratio probability.
        max_pbo: Maximum permitted Probability of Backtest Overfitting.
        min_seeds: Minimum required number of independent seeds.
        validate: When true, validate the constructed gate and raise on threshold failure.

    Returns:
        Populated ``StatisticalGate`` suitable for ``BaselineValidation``.
    """
    arr = np.asarray(returns, dtype=np.float64)
    sr, skew, kurtosis, n_obs = return_moments(arr)
    sr0 = expected_maximum_sharpe(sharpe_std=sharpe_std, n_trials=n_trials)
    dsr_prob = deflated_sharpe_probability(
        sr=sr, sr0=sr0, n_obs=n_obs, skew=skew, kurtosis=kurtosis
    )
    pbo_prob = (
        probability_of_backtest_overfitting(
            returns_matrix,
            n_submatrices=n_submatrices,
            overfit_threshold=max_pbo,
        ).pbo
        if returns_matrix is not None
        else None
    )
    gate = StatisticalGate(
        deflated_sharpe_prob=float(dsr_prob),
        pbo=pbo_prob,
        min_dsr=min_dsr,
        max_pbo=max_pbo,
        seed_count=seed_count,
        min_seeds=min_seeds,
    )
    if validate:
        gate.validate()
    return gate


__all__ = ["PBOResult", "build_statistical_gate", "probability_of_backtest_overfitting"]
