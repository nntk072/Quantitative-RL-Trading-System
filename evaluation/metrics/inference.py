"""Predeclared inference primitives for research statistics.

These NumPy routines compute intervals, paired sign-flip tests, multiplicity
adjustments, and variability summaries from already-reconciled values. They
never decide a scientific claim; the research layer applies the frozen design's
claim rules. Every routine reports its denominator and missing units rather
than dropping them silently.

Interval resampling reuses ``evaluation.metrics.bootstrap.bootstrap_ci`` so
there is one moving-block engine in the repository.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from evaluation.metrics.bootstrap import bootstrap_ci

DEFAULT_BOOTSTRAP_DRAWS = 10_000
DEFAULT_RNG_SEED = 42
SIGN_FLIP_EXACT_MAX_PAIRS = 15
SIGN_FLIP_MONTE_CARLO_DRAWS = 100_000
BLOCK_LENGTH_METHODS: tuple[str, ...] = ("floor_cube_root", "fixed")
PATH_OUTCOMES: tuple[str, ...] = ("completed", "no_trade", "hard_breach", "failed", "incomplete")

Alternative = Literal["two-sided", "greater", "less"]


@dataclass(frozen=True)
class IntervalResult:
    """Percentile interval with the resampling declaration that produced it.

    Attributes:
        estimate: Statistic evaluated on the observed, unresampled values.
        lower: Lower percentile bound; NaN when no finite bootstrap draw exists.
        upper: Upper percentile bound; NaN when no finite bootstrap draw exists.
        level: Two-sided confidence level in the open interval (0, 1).
        method: Resampling scheme name, for example ``moving_block_percentile``.
        n_observations: Number of observations resampled.
        block_length: Contiguous block length, or 1 for independent units.
        draws: Number of bootstrap resamples requested.
        rng_seed: Seed of the NumPy generator used for resampling.
        status: ``complete`` when both bounds are finite, otherwise ``incomplete``.
    """

    estimate: float
    lower: float
    upper: float
    level: float
    method: str
    n_observations: int
    block_length: int
    draws: int
    rng_seed: int
    status: Literal["complete", "incomplete"]


@dataclass(frozen=True)
class SignFlipResult:
    """Outcome of a paired sign-flip test on seed-level differences.

    Attributes:
        p_value: Exact or Monte Carlo p-value for the requested alternative.
        method_label: Human-readable method name, kept stable for report tables.
        alternative: Alternative hypothesis tested.
        pairs: Number of paired differences.
        exact: True when every sign assignment was enumerated.
    """

    p_value: float
    method_label: str
    alternative: str
    pairs: int
    exact: bool


@dataclass(frozen=True)
class VariabilitySummary:
    """Seed- or fold-level summary with explicit denominator and missingness.

    Attributes:
        metric: Metric name summarised.
        unit: Unit of variation, for example ``seed`` or ``fold``.
        expected_count: Number of units the design expects.
        valid_count: Number of expected units with a finite value.
        missing_units: Expected units with no value or a missing value.
        non_finite_units: Expected units whose value was NaN or infinite.
        complete: True only when every expected unit has a finite value.
        coverage: ``valid_count / expected_count``.
        mean: Mean over valid units, or None when no unit is valid.
        sample_sd: Sample standard deviation (ddof=1), or None below two valid units.
        minimum: Smallest valid value, or None.
        maximum: Largest valid value, or None.
        median: Median over valid units, or None.
    """

    metric: str
    unit: str
    expected_count: int
    valid_count: int
    missing_units: tuple[str, ...]
    non_finite_units: tuple[str, ...]
    complete: bool
    coverage: float
    mean: float | None
    sample_sd: float | None
    minimum: float | None
    maximum: float | None
    median: float | None


def _validated_vector(values: object, name: str) -> NDArray[np.float64]:
    """Return a finite one-dimensional float64 vector or raise.

    Args:
        values: Array-like observations to validate.
        name: Argument name used in error messages.

    Returns:
        One-dimensional float64 array with only finite entries.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _positive_int(value: object, name: str) -> int:
    """Return ``value`` as an int when it is a positive, non-boolean integer.

    Args:
        value: Candidate integer.
        name: Argument name used in error messages.

    Returns:
        The validated integer.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _floor_cube_root(n: int) -> int:
    """Return the exact integer floor of the cube root of ``n``.

    Args:
        n: Non-negative integer.

    Returns:
        Largest integer ``r`` with ``r**3 <= n``.
    """
    root = int(round(n ** (1.0 / 3.0)))
    while root > 0 and root**3 > n:
        root -= 1
    while (root + 1) ** 3 <= n:
        root += 1
    return root


def predeclared_block_length(
    n_observations: int,
    *,
    method: str = "floor_cube_root",
    fixed_length: int | None = None,
) -> int:
    """Return the moving-block length fixed by a named rule.

    The rule depends only on the sample length or on an explicitly declared
    integer, never on the resampled outcomes. ``floor_cube_root`` uses
    ``floor(n ** (1/3))``, the order of block length commonly used for the
    moving-block bootstrap of dependent series. The design record must name the
    method before any outcome is inspected.

    Args:
        n_observations: Number of time-ordered observations to be resampled.
        method: One of ``BLOCK_LENGTH_METHODS``.
        fixed_length: Explicit block length, required only for ``fixed``.

    Returns:
        Block length between 1 and ``n_observations`` inclusive.
    """
    n = _positive_int(n_observations, "n_observations")
    if method not in BLOCK_LENGTH_METHODS:
        raise ValueError(f"unsupported block length method: {method!r}")
    if method == "fixed":
        if fixed_length is None:
            raise ValueError("fixed block length requires fixed_length")
        length = _positive_int(fixed_length, "fixed_length")
    else:
        if fixed_length is not None:
            raise ValueError("fixed_length is only valid with the fixed method")
        length = max(1, _floor_cube_root(n))
    if length > n:
        raise ValueError("block length cannot exceed the number of observations")
    return length


def block_bootstrap_interval(
    values: object,
    statistic: Callable[[NDArray[np.float64]], float],
    *,
    block_length: int,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    rng_seed: int = DEFAULT_RNG_SEED,
    level: float = 0.95,
) -> IntervalResult:
    """Percentile interval from a moving-block bootstrap of a time series.

    Args:
        values: Time-ordered, finite observations such as bar returns.
        statistic: Function mapping a resampled vector to a scalar.
        block_length: Contiguous block length from ``predeclared_block_length``.
        draws: Number of bootstrap resamples.
        rng_seed: Seed for the resampling generator; equal seeds give equal bounds.
        level: Two-sided confidence level.

    Returns:
        Interval result with its resampling declaration.
    """
    array = _validated_vector(values, "values")
    if array.size < 2:
        raise ValueError("block bootstrap requires at least two observations")
    length = _positive_int(block_length, "block_length")
    if length > array.size:
        raise ValueError("block_length cannot exceed the number of observations")
    count = _positive_int(draws, "draws")
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("level must be finite and between 0 and 1")
    lower, upper, estimate = _bootstrap_bounds(array, statistic, length, count, rng_seed, level)
    return _interval_result(
        estimate,
        lower,
        upper,
        level,
        "moving_block_percentile",
        array.size,
        length,
        count,
        rng_seed,
    )


def paired_unit_interval(
    differences: object,
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    rng_seed: int = DEFAULT_RNG_SEED,
    level: float = 0.95,
) -> IntervalResult:
    """Percentile interval for the mean of independent paired units.

    Units such as independent training seeds are resampled one at a time. Units
    are not blocks: adjacent seeds are not treated as dependent.

    Args:
        differences: One paired difference per independent unit.
        draws: Number of bootstrap resamples.
        rng_seed: Seed for the resampling generator.
        level: Two-sided confidence level.

    Returns:
        Interval result for the mean difference.
    """
    array = _validated_vector(differences, "differences")
    if array.size < 2:
        raise ValueError("paired unit interval requires at least two units")
    count = _positive_int(draws, "draws")
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("level must be finite and between 0 and 1")
    lower, upper, estimate = _bootstrap_bounds(
        array, lambda sample: float(np.mean(sample)), 1, count, rng_seed, level
    )
    return _interval_result(
        estimate, lower, upper, level, "paired_unit_percentile", array.size, 1, count, rng_seed
    )


def _bootstrap_bounds(
    array: NDArray[np.float64],
    statistic: Callable[[NDArray[np.float64]], float],
    block_length: int,
    draws: int,
    rng_seed: int,
    level: float,
) -> tuple[float, float, float]:
    """Return (lower, upper, estimate) from the shared bootstrap engine.

    Args:
        array: Validated observations.
        statistic: Statistic applied to each resample.
        block_length: Block length passed to the engine.
        draws: Number of resamples.
        rng_seed: Generator seed.
        level: Two-sided confidence level.

    Returns:
        Lower bound, upper bound, and the observed estimate.
    """
    interval = bootstrap_ci(
        array,
        statistic,
        n_boot=draws,
        level=level,
        rng_seed=rng_seed,
        block_len=block_length,
    )
    return interval.lower, interval.upper, interval.estimate


def _interval_result(
    estimate: float,
    lower: float,
    upper: float,
    level: float,
    method: str,
    n_observations: int,
    block_length: int,
    draws: int,
    rng_seed: int,
) -> IntervalResult:
    """Assemble an ``IntervalResult`` and classify its completeness.

    Args:
        estimate: Observed statistic.
        lower: Lower percentile bound.
        upper: Upper percentile bound.
        level: Confidence level.
        method: Resampling scheme name.
        n_observations: Observations resampled.
        block_length: Block length used.
        draws: Requested resamples.
        rng_seed: Generator seed.

    Returns:
        Interval result; status is ``incomplete`` when a bound is not finite.
    """
    finite = math.isfinite(lower) and math.isfinite(upper)
    return IntervalResult(
        estimate=float(estimate),
        lower=float(lower),
        upper=float(upper),
        level=level,
        method=method,
        n_observations=n_observations,
        block_length=block_length,
        draws=draws,
        rng_seed=rng_seed,
        status="complete" if finite else "incomplete",
    )


def paired_sign_flip_test(
    differences: object,
    *,
    alternative: Alternative = "greater",
    exact_max_pairs: int = SIGN_FLIP_EXACT_MAX_PAIRS,
    monte_carlo_draws: int = SIGN_FLIP_MONTE_CARLO_DRAWS,
    rng_seed: int = DEFAULT_RNG_SEED,
) -> SignFlipResult:
    """Paired sign-flip test on the mean of independent paired differences.

    Enumerates every sign assignment for up to ``exact_max_pairs`` pairs; above
    that it uses ``monte_carlo_draws`` random assignments from ``rng_seed``.

    Args:
        differences: One treatment-minus-control difference per independent unit.
        alternative: ``greater``, ``less``, or ``two-sided``.
        exact_max_pairs: Largest pair count enumerated exactly.
        monte_carlo_draws: Random assignments when enumeration is too large.
        rng_seed: Seed for Monte Carlo sign assignments.

    Returns:
        Sign-flip result with its method label.
    """
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be two-sided, greater, or less")
    values = _validated_vector(differences, "differences")
    if values.size < 1:
        raise ValueError("sign-flip test requires at least one pair")
    observed_mean = float(values.mean())
    observed = abs(observed_mean) if alternative == "two-sided" else observed_mean
    n = int(values.size)
    if alternative == "greater" and observed_mean <= 0.0:
        return SignFlipResult(1.0, "one-sided paired sign-flip (greater)", alternative, n, True)
    if alternative == "less" and observed_mean >= 0.0:
        return SignFlipResult(1.0, "one-sided paired sign-flip (less)", alternative, n, True)

    def is_extreme(mean: float) -> bool:
        """Return whether one sign-flipped mean is at least as extreme as observed.

        Args:
            mean: Mean of one sign-flipped difference vector.

        Returns:
            True when the mean meets or exceeds the observed statistic.
        """
        if alternative == "greater":
            return mean >= observed - 1e-12
        if alternative == "less":
            return mean <= observed + 1e-12
        return abs(mean) >= observed - 1e-12

    if n <= exact_max_pairs:
        extreme = sum(
            is_extreme(float(np.mean(values * np.asarray(signs))))
            for signs in itertools.product((-1.0, 1.0), repeat=n)
        )
        label = (
            "exact two-sided paired sign-flip"
            if alternative == "two-sided"
            else f"exact one-sided paired sign-flip ({alternative})"
        )
        return SignFlipResult(extreme / (2**n), label, alternative, n, True)
    rng = np.random.default_rng(rng_seed)
    signs_matrix = rng.choice(np.array([-1.0, 1.0]), size=(monte_carlo_draws, n))
    means = (signs_matrix * values).mean(axis=1)
    if alternative == "greater":
        extreme_count = int(np.count_nonzero(means >= observed - 1e-12))
    elif alternative == "less":
        extreme_count = int(np.count_nonzero(means <= observed + 1e-12))
    else:
        extreme_count = int(np.count_nonzero(np.abs(means) >= observed - 1e-12))
    label = (
        "Monte Carlo two-sided paired sign-flip"
        if alternative == "two-sided"
        else f"Monte Carlo one-sided paired sign-flip ({alternative})"
    )
    p_value = (extreme_count + 1) / (monte_carlo_draws + 1)
    return SignFlipResult(p_value, label, alternative, n, False)


def _validated_p_values(p_values: Mapping[str, float]) -> list[tuple[str, float]]:
    """Return p-values sorted ascending after validating each one.

    Args:
        p_values: Mapping from hypothesis name to raw p-value.

    Returns:
        Name and p-value pairs sorted by p-value.
    """
    items: list[tuple[str, float]] = []
    for name, value in p_values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"p-value for {name} must be a number")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"p-value for {name} must be finite and within [0, 1]")
        items.append((name, number))
    return sorted(items, key=lambda item: item[1])


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjustment controlling the family-wise error rate.

    Args:
        p_values: Mapping from pre-named hypothesis to raw p-value.

    Returns:
        Adjusted p-values capped at one, keyed like the input.
    """
    ordered = _validated_p_values(p_values)
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[name] = running
    return adjusted


def benjamini_hochberg_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg step-up adjustment controlling the false discovery rate.

    Args:
        p_values: Mapping from pre-named hypothesis to raw p-value.

    Returns:
        Adjusted q-values capped at one, keyed like the input.
    """
    ordered = _validated_p_values(p_values)
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 1.0
    for rank in range(count, 0, -1):
        name, value = ordered[rank - 1]
        running = min(running, value * count / rank)
        adjusted[name] = running
    return adjusted


def summarize_variability(
    values: Mapping[str, float | None],
    *,
    metric: str,
    unit: str,
    expected_units: Sequence[str] | None = None,
) -> VariabilitySummary:
    """Summarise per-seed or per-fold values against the expected denominator.

    Missing and non-finite values are reported as units, never converted to
    zero. Summary statistics use only valid units; ``complete`` states whether
    the denominator is fully covered.

    Args:
        values: Mapping from unit identifier to value; None marks a missing value.
        metric: Metric name summarised.
        unit: Unit of variation, such as ``seed`` or ``fold``.
        expected_units: Units the design expects. Defaults to the keys of ``values``.

    Returns:
        Variability summary with denominator and missingness fields.
    """
    if not metric.strip() or not unit.strip():
        raise ValueError("metric and unit must be non-empty")
    expected = tuple(values) if expected_units is None else tuple(expected_units)
    if len(set(expected)) != len(expected) or not expected:
        raise ValueError("expected_units must be unique and non-empty")
    unexpected = sorted(set(values) - set(expected))
    if unexpected:
        raise ValueError(f"values contain units outside the expected denominator: {unexpected}")
    missing: list[str] = []
    non_finite: list[str] = []
    valid: list[float] = []
    for unit_id in expected:
        raw = values.get(unit_id)
        if raw is None:
            missing.append(unit_id)
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"value for {unit_id} must be a number or None")
        number = float(raw)
        if not math.isfinite(number):
            non_finite.append(unit_id)
            continue
        valid.append(number)
    array = np.asarray(valid, dtype=np.float64)
    expected_count = len(expected)
    valid_count = int(array.size)
    return VariabilitySummary(
        metric=metric,
        unit=unit,
        expected_count=expected_count,
        valid_count=valid_count,
        missing_units=tuple(missing),
        non_finite_units=tuple(non_finite),
        complete=valid_count == expected_count,
        coverage=valid_count / expected_count,
        mean=float(array.mean()) if valid_count else None,
        sample_sd=float(array.std(ddof=1)) if valid_count >= 2 else None,
        minimum=float(array.min()) if valid_count else None,
        maximum=float(array.max()) if valid_count else None,
        median=float(np.median(array)) if valid_count else None,
    )


def count_path_outcomes(
    outcomes: Sequence[str],
    *,
    expected_total: int | None = None,
) -> dict[str, int]:
    """Count every attempted path outcome, keeping zero-count categories.

    No-trade, breached, failed, and incomplete paths are counted as outcomes.
    An unknown label is rejected rather than ignored.

    Args:
        outcomes: One outcome label per attempted path.
        expected_total: Declared number of attempted paths, when known.

    Returns:
        Count per outcome label in ``PATH_OUTCOMES`` order.
    """
    unknown = sorted({label for label in outcomes if label not in PATH_OUTCOMES})
    if unknown:
        raise ValueError(f"unsupported path outcome labels: {unknown}")
    if expected_total is not None and len(outcomes) != expected_total:
        raise ValueError(
            f"outcome count {len(outcomes)} does not match expected total {expected_total}"
        )
    return {label: sum(1 for item in outcomes if item == label) for label in PATH_OUTCOMES}


__all__ = [
    "BLOCK_LENGTH_METHODS",
    "DEFAULT_BOOTSTRAP_DRAWS",
    "DEFAULT_RNG_SEED",
    "PATH_OUTCOMES",
    "SIGN_FLIP_EXACT_MAX_PAIRS",
    "SIGN_FLIP_MONTE_CARLO_DRAWS",
    "IntervalResult",
    "SignFlipResult",
    "VariabilitySummary",
    "benjamini_hochberg_adjust",
    "block_bootstrap_interval",
    "count_path_outcomes",
    "holm_adjust",
    "paired_sign_flip_test",
    "paired_unit_interval",
    "predeclared_block_length",
    "summarize_variability",
]
