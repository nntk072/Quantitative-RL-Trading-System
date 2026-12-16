"""Bootstrap confidence intervals for performance metrics (Chain D).

Resamples bar-level returns (moving-block bootstrap preserves mild
autocorrelation) and trade PnLs to produce percentile confidence
intervals for Sharpe, Sortino, max drawdown and win rate. Multiple
seeds per variant are the primary uncertainty reduction; these CIs
quantify within-run sampling error on top of that.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .performance import (
    DEFAULT_PERIODS_PER_YEAR,
    _sharpe,
    _sortino,
    _trade_stats,
    max_drawdown,
)


def _validate_bootstrap_parameters(n_boot: int, level: float, block_len: int) -> None:
    """Reject invalid interval settings before handling empty or short samples.

    Args:
        n_boot: Requested number of bootstrap resamples.
        level: Confidence level in the open interval ``(0, 1)``.
        block_len: Positive number of observations per time-series block.
    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 0:
        raise ValueError("n_boot must be a nonnegative integer")
    if not np.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("level must be finite and between 0 and 1")
    if isinstance(block_len, bool) or not isinstance(block_len, (int, np.integer)) or block_len < 1:
        raise ValueError("block_len must be a positive integer")


def _finite_vector(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """Return a finite one-dimensional float vector or raise a clear error.

    Args:
        values: Input observations to validate.
        name: Variable name used in validation errors.

    Returns:
        Validated one-dimensional float64 array.
    """
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


@dataclass(frozen=True)
class CI:
    """A percentile confidence interval."""

    estimate: float
    lower: float
    upper: float
    level: float

    def as_tuple(self) -> tuple[float, float, float]:
        """Return the lower and upper confidence limits as a pair.

        Returns:
            ``(low, point, high)`` in that order.
        """
        return (self.lower, self.estimate, self.upper)


def bootstrap_ci(
    values: NDArray[np.float64],
    stat_fn: Callable[[NDArray[np.float64]], float],
    n_boot: int = 2000,
    level: float = 0.95,
    rng_seed: int = 42,
    block_len: int = 8,
) -> CI:
    """Percentile bootstrap CI for ``stat_fn(values)``.

    Uses a moving-block bootstrap (blocks of ``block_len``) so mild
    autocorrelation in bar returns is preserved rather than destroyed
    by an i.i.d. resample.

    Args:
        values: Values to process, in input order.
        stat_fn: Statistic computed on each bootstrap resample.
        n_boot: Numeric value used for the n boot.
        level: Numeric value used for the level.
        rng_seed: Numeric value used for the rng seed.
        block_len: Numeric value used for the block len.

    Returns:
        Percentile bootstrap confidence interval for ``stat_fn(values)``.
    """
    _validate_bootstrap_parameters(n_boot, level, block_len)
    arr = _finite_vector(values, "values")
    n = arr.size
    if n == 0:
        return CI(float("nan"), float("nan"), float("nan"), level)
    estimate = float(stat_fn(arr))
    if n == 1 or n_boot == 0:
        return CI(estimate, estimate, estimate, level)

    # Moving-block starts require ``n - block_len + 1 > 0``; shrink the block
    # when the sample is shorter than the requested block.
    block_len = min(int(block_len), n)
    rng = np.random.default_rng(rng_seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block_len, dtype=np.intp)
    indices = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, n_blocks * block_len)[
        :, :n
    ]
    samples = arr[indices]
    stats = np.array([stat_fn(samples[b]) for b in range(n_boot)], dtype=np.float64)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return CI(estimate, float("nan"), float("nan"), level)

    alpha = (1.0 - level) / 2.0
    lo, hi = np.percentile(stats, [100 * alpha, 100 * (1 - alpha)])
    return CI(estimate, float(lo), float(hi), level)


def paired_metric_difference_ci(
    treatment_returns: NDArray[np.float64],
    control_returns: NDArray[np.float64],
    stat_fn: Callable[[NDArray[np.float64]], float],
    n_boot: int = 2000,
    level: float = 0.95,
    rng_seed: int = 42,
    block_len: int = 8,
) -> CI:
    """Moving-block CI for treatment minus control on aligned returns.

    Each bootstrap draw selects the *same* contiguous time blocks for both
    series.  The caller must supply matching periods from matched systems;
    this is within-path uncertainty, separate from paired-seed uncertainty.

    Args:
        treatment_returns: Treatment-arm per-bar returns.
        control_returns: Control-arm per-bar returns.
        stat_fn: Statistic applied to both arms; the CI is for the difference.
        n_boot: Numeric value used for the n boot.
        level: Numeric value used for the level.
        rng_seed: Numeric value used for the rng seed.
        block_len: Numeric value used for the block len.

    Returns:
        Moving-block CI for ``stat_fn(treatment)`` minus ``stat_fn(control)`` on aligned returns.

    Raises:
        ValueError: If the treatment and control return series are not one-dimensional or differ in
            length.
    """
    _validate_bootstrap_parameters(n_boot, level, block_len)
    treatment = _finite_vector(treatment_returns, "treatment_returns")
    control = _finite_vector(control_returns, "control_returns")
    if treatment.ndim != 1 or control.ndim != 1 or treatment.size != control.size:
        raise ValueError("Paired return series must be one-dimensional and have the same length")
    n = treatment.size
    if n == 0:
        return CI(float("nan"), float("nan"), float("nan"), level)
    estimate = float(stat_fn(treatment) - stat_fn(control))
    if n == 1 or n_boot == 0:
        return CI(estimate, estimate, estimate, level)

    block_len = min(int(block_len), n)
    rng = np.random.default_rng(rng_seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    stats = np.empty(n_boot, dtype=np.float64)
    for i, row in enumerate(starts):
        indices = np.concatenate([np.arange(s, s + block_len) for s in row])[:n]
        stats[i] = stat_fn(treatment[indices]) - stat_fn(control[indices])
    finite = stats[np.isfinite(stats)]
    if finite.size == 0:
        return CI(estimate, float("nan"), float("nan"), level)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.percentile(finite, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return CI(estimate, float(lo), float(hi), level)


def sharpe_stat(
    returns: NDArray[np.float64], periods_per_year: int = DEFAULT_PERIODS_PER_YEAR
) -> float:
    """Sharpe of bar returns (annualisation matching evaluation/metrics).

    Args:
        returns: Per-bar simple returns.
        periods_per_year: Numeric value used for the periods per year.

    Returns:
        Annualised Sharpe ratio of ``returns``, or NaN when it is undefined.

    Raises:
        ValueError: If ``periods_per_year`` is not positive.
    """
    r = _finite_vector(returns, "returns")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return _sharpe(r, periods_per_year)


def sortino_stat(
    returns: NDArray[np.float64], periods_per_year: int = DEFAULT_PERIODS_PER_YEAR
) -> float:
    """Sortino of bar returns (downside deviation vs. zero).

    Args:
        returns: Per-bar simple returns.
        periods_per_year: Numeric value used for the periods per year.

    Returns:
        Annualised Sortino ratio of ``returns``, or NaN when it is undefined.

    Raises:
        ValueError: If ``periods_per_year`` is not positive.
    """
    r = _finite_vector(returns, "returns")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return _sortino(r, periods_per_year)


def max_drawdown_stat(equity: NDArray[np.float64]) -> float:
    """Peak-to-trough equity decline as a positive fraction.

    Args:
        equity: Current account equity in account currency.

    Returns:
        Maximum peak-to-trough drawdown of ``equity``, as a fraction.
    """
    eq = np.asarray(equity, dtype=np.float64)
    if eq.size == 0:
        return float("nan")
    return max_drawdown(eq)


def win_rate_stat(trade_pnls: NDArray[np.float64]) -> float:
    """Fraction of winning trades.

    Args:
        trade_pnls: Net PnL per completed trade.

    Returns:
        Share of ``trade_pnls`` that are strictly positive.
    """
    pnls = np.asarray(trade_pnls, dtype=np.float64)
    if pnls.size == 0:
        return float("nan")
    trade_stats, _, _ = _trade_stats(pnls)
    return trade_stats["win_rate"]


def metrics_with_ci(
    equity_curve: NDArray[np.float64],
    trade_pnls: NDArray[np.float64],
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    n_boot: int = 2000,
    level: float = 0.95,
    rng_seed: int = 42,
    initial_balance: float | None = None,
) -> dict[str, CI]:
    """Bootstrap CIs for Sharpe/Sortino (bar returns) and MDD/win-rate.

    Max drawdown resamples contiguous blocks of returns, then reconstructs
    each equity path from the original initial equity. Resampling equity
    *levels* would create impossible crashes in monotonic runs.

    Args:
        equity_curve: Equity curve, one value per bar.
        trade_pnls: Net PnL per completed trade.
        periods_per_year: Numeric value used for the periods per year.
        n_boot: Numeric value used for the n boot.
        level: Numeric value used for the level.
        rng_seed: Numeric value used for the rng seed.
        initial_balance: Starting account balance in USD.

    Returns:
        Bootstrap confidence intervals keyed by metric name: Sharpe, Sortino, max drawdown and win rate.

    Raises:
        ValueError: If ``periods_per_year`` is not positive, an equity value is not positive, or
            ``initial_balance`` is not finite and positive.
    """
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    _validate_bootstrap_parameters(n_boot, level, 1)
    eq = _finite_vector(equity_curve, "equity_curve")
    pnls = _finite_vector(trade_pnls, "trade_pnls")
    if np.any(eq <= 0.0):
        raise ValueError("equity_curve values must be positive")
    if initial_balance is not None:
        if not np.isfinite(initial_balance) or initial_balance <= 0:
            raise ValueError("initial_balance must be finite and positive")
        if eq.size and eq[0] != initial_balance:
            eq = np.concatenate(([float(initial_balance)], eq))
    rets = np.diff(eq) / eq[:-1] if eq.size > 1 else np.array([])

    def reconstructed_drawdown(sample: NDArray[np.float64]) -> float:
        """Rebuild an equity path from sampled returns and measure drawdown.

        Args:
            sample: Sample of observations to resample.

        Returns:
            Maximum drawdown of the reconstructed equity path.
        """
        if eq.size == 0:
            return float("nan")
        path = np.empty(sample.size + 1, dtype=np.float64)
        path[0] = eq[0]
        path[1:] = eq[0] * np.cumprod(1.0 + sample)
        return max_drawdown_stat(path)

    mdd_ci = bootstrap_ci(rets, reconstructed_drawdown, n_boot, level, rng_seed)
    # Bootstrap estimate should describe the observed path, including the
    # initial-capital observation and its first loss.
    mdd_ci = CI(max_drawdown_stat(eq), mdd_ci.lower, mdd_ci.upper, mdd_ci.level)
    return {
        "sharpe": bootstrap_ci(
            rets, lambda r: sharpe_stat(r, periods_per_year), n_boot, level, rng_seed
        ),
        "sortino": bootstrap_ci(
            rets, lambda r: sortino_stat(r, periods_per_year), n_boot, level, rng_seed
        ),
        "max_drawdown": mdd_ci,
        "win_rate": bootstrap_ci(pnls, win_rate_stat, n_boot, level, rng_seed),
    }
