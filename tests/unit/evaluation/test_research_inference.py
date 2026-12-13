"""Known-answer and reproducibility tests for predeclared inference primitives."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evaluation.metrics.inference import (
    benjamini_hochberg_adjust,
    block_bootstrap_interval,
    count_path_outcomes,
    holm_adjust,
    paired_sign_flip_test,
    paired_unit_interval,
    predeclared_block_length,
    summarize_variability,
)


@pytest.mark.parametrize(
    ("n_observations", "expected"),
    [(1, 1), (7, 1), (8, 2), (26, 2), (27, 3), (1000, 10)],
)
def test_floor_cube_root_block_length_is_exact(n_observations: int, expected: int) -> None:
    assert predeclared_block_length(n_observations) == expected


def test_fixed_block_length_requires_explicit_in_range_value() -> None:
    assert predeclared_block_length(10, method="fixed", fixed_length=5) == 5
    with pytest.raises(ValueError, match="requires fixed_length"):
        predeclared_block_length(10, method="fixed")
    with pytest.raises(ValueError, match="cannot exceed"):
        predeclared_block_length(10, method="fixed", fixed_length=11)
    with pytest.raises(ValueError, match="only valid with the fixed method"):
        predeclared_block_length(10, fixed_length=5)
    with pytest.raises(ValueError, match="unsupported block length method"):
        predeclared_block_length(10, method="chosen_on_outcomes")
    with pytest.raises(ValueError, match="positive integer"):
        predeclared_block_length(0)


def test_block_length_equal_to_sample_reproduces_the_observed_statistic() -> None:
    values = np.arange(1.0, 11.0)
    interval = block_bootstrap_interval(values, np.mean, block_length=10, draws=200)
    assert interval.estimate == pytest.approx(5.5)
    assert interval.lower == pytest.approx(5.5)
    assert interval.upper == pytest.approx(5.5)
    assert interval.status == "complete"
    assert interval.method == "moving_block_percentile"


def test_constant_series_has_degenerate_interval_at_the_constant() -> None:
    interval = paired_unit_interval([2.0, 2.0, 2.0, 2.0], draws=500)
    assert (interval.estimate, interval.lower, interval.upper) == (2.0, 2.0, 2.0)


def test_paired_unit_interval_known_answer_for_two_units() -> None:
    # Resampling two units gives means 0, 1, 2 with probabilities 1/4, 1/2, 1/4.
    # At 10,000 draws the 2.5th and 97.5th percentiles are exactly 0 and 2.
    interval = paired_unit_interval([0.0, 2.0], draws=10_000, rng_seed=42)
    assert interval.estimate == pytest.approx(1.0)
    assert interval.lower == 0.0
    assert interval.upper == 2.0
    assert interval.block_length == 1
    assert interval.method == "paired_unit_percentile"


def test_same_seed_gives_identical_intervals_and_different_seed_differs() -> None:
    rng = np.random.default_rng(7)
    series = rng.normal(size=60)
    first = block_bootstrap_interval(series, np.mean, block_length=3, draws=400, rng_seed=42)
    again = block_bootstrap_interval(series, np.mean, block_length=3, draws=400, rng_seed=42)
    other = block_bootstrap_interval(series, np.mean, block_length=3, draws=400, rng_seed=43)
    assert (first.lower, first.upper) == (again.lower, again.upper)
    assert (first.lower, first.upper) != (other.lower, other.upper)
    assert first.rng_seed == 42
    assert first.draws == 400


def test_interval_bounds_are_ordered_and_contain_the_estimate_for_centred_data() -> None:
    rng = np.random.default_rng(11)
    series = rng.normal(loc=0.0, scale=1.0, size=200)
    interval = paired_unit_interval(series, draws=2000, rng_seed=42)
    assert interval.lower <= interval.estimate <= interval.upper


def test_all_nonfinite_bootstrap_draws_are_reported_as_incomplete() -> None:
    interval = block_bootstrap_interval(
        np.arange(6.0),
        lambda _sample: float("nan"),
        block_length=2,
        draws=50,
    )
    assert interval.status == "incomplete"
    assert math.isnan(interval.lower)
    assert math.isnan(interval.upper)


def test_interval_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="at least two"):
        block_bootstrap_interval([1.0], np.mean, block_length=1)
    with pytest.raises(ValueError, match="finite"):
        paired_unit_interval([1.0, float("nan")])
    with pytest.raises(ValueError, match="between 0 and 1"):
        paired_unit_interval([1.0, 2.0], level=1.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        block_bootstrap_interval([1.0, 2.0], np.mean, block_length=3)


def test_sign_flip_exact_all_positive_known_answers() -> None:
    differences = [1.0, 1.0, 1.0, 1.0, 1.0]
    one_sided = paired_sign_flip_test(differences, alternative="greater")
    assert one_sided.p_value == pytest.approx(1 / 32)
    assert one_sided.exact is True
    assert one_sided.method_label == "exact one-sided paired sign-flip (greater)"

    two_sided = paired_sign_flip_test(differences, alternative="two-sided")
    assert two_sided.p_value == pytest.approx(2 / 32)
    assert two_sided.method_label == "exact two-sided paired sign-flip"


def test_sign_flip_returns_one_when_observed_mean_is_on_the_null_side() -> None:
    assert paired_sign_flip_test([-1.0, -2.0], alternative="greater").p_value == 1.0
    assert paired_sign_flip_test([1.0, 2.0], alternative="less").p_value == 1.0


def test_sign_flip_monte_carlo_is_reproducible_above_exact_limit() -> None:
    differences = [1.0] * 16
    first = paired_sign_flip_test(differences, monte_carlo_draws=2000, rng_seed=42)
    again = paired_sign_flip_test(differences, monte_carlo_draws=2000, rng_seed=42)
    assert first.p_value == again.p_value
    assert first.exact is False
    assert first.method_label == "Monte Carlo one-sided paired sign-flip (greater)"
    assert 0.0 < first.p_value <= 1.0
    assert first.p_value < 0.01


def test_sign_flip_rejects_unknown_alternative() -> None:
    with pytest.raises(ValueError, match="alternative"):
        paired_sign_flip_test([1.0], alternative="both")  # type: ignore[arg-type]


def test_holm_adjustment_known_answer() -> None:
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})


def test_benjamini_hochberg_adjustment_known_answer() -> None:
    adjusted = benjamini_hochberg_adjust({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"a": 0.02, "b": 0.04, "c": 0.04, "d": 0.02})


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.2, True])
def test_multiplicity_rejects_invalid_p_values(bad: float) -> None:
    with pytest.raises(ValueError, match="p-value"):
        holm_adjust({"a": bad})
    with pytest.raises(ValueError, match="p-value"):
        benjamini_hochberg_adjust({"a": bad})


def test_variability_summary_known_answer_with_full_denominator() -> None:
    summary = summarize_variability(
        {"42": 1.0, "43": 2.0, "44": 3.0}, metric="net_return", unit="seed"
    )
    assert summary.expected_count == 3
    assert summary.valid_count == 3
    assert summary.complete is True
    assert summary.coverage == 1.0
    assert summary.mean == pytest.approx(2.0)
    assert summary.sample_sd == pytest.approx(1.0)
    assert (summary.minimum, summary.maximum, summary.median) == (1.0, 3.0, 2.0)
    assert summary.missing_units == () and summary.non_finite_units == ()


def test_missing_and_nonfinite_units_are_reported_not_zeroed() -> None:
    summary = summarize_variability(
        {"42": 1.0, "43": 2.0, "44": 3.0, "45": None, "46": float("nan")},
        metric="net_return",
        unit="seed",
        expected_units=["42", "43", "44", "45", "46"],
    )
    assert summary.expected_count == 5
    assert summary.valid_count == 3
    assert summary.missing_units == ("45",)
    assert summary.non_finite_units == ("46",)
    assert summary.complete is False
    assert summary.coverage == pytest.approx(0.6)
    assert summary.mean == pytest.approx(2.0)


def test_variability_summary_with_no_valid_units_has_no_statistics() -> None:
    summary = summarize_variability(
        {"fold_1": None}, metric="net_return", unit="fold", expected_units=["fold_1", "fold_2"]
    )
    assert summary.complete is False
    assert summary.mean is None
    assert summary.sample_sd is None
    assert summary.missing_units == ("fold_1", "fold_2")


def test_variability_summary_rejects_units_outside_the_denominator() -> None:
    with pytest.raises(ValueError, match="outside the expected denominator"):
        summarize_variability({"99": 1.0}, metric="m", unit="seed", expected_units=["42"])
    with pytest.raises(ValueError, match="unique and non-empty"):
        summarize_variability({"42": 1.0}, metric="m", unit="seed", expected_units=["42", "42"])
    with pytest.raises(ValueError, match="must be a number"):
        summarize_variability({"42": True}, metric="m", unit="seed")


def test_path_outcomes_keep_no_trade_breach_and_failure_categories() -> None:
    counts = count_path_outcomes(
        ["completed", "no_trade", "no_trade", "hard_breach", "failed"], expected_total=5
    )
    assert counts == {
        "completed": 1,
        "no_trade": 2,
        "hard_breach": 1,
        "failed": 1,
        "incomplete": 0,
    }
    assert sum(counts.values()) == 5


def test_path_outcomes_reject_unknown_labels_and_total_mismatch() -> None:
    with pytest.raises(ValueError, match="unsupported path outcome"):
        count_path_outcomes(["completed", "profitable"])
    with pytest.raises(ValueError, match="does not match expected total"):
        count_path_outcomes(["completed"], expected_total=2)
