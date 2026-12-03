"""PERFORMANCE-POLICY: the promotion rule, written as code before any tuning.

A change is promoted only when every correctness gate passes and it meets the stated threshold on
measured, reproducible results. The thresholds are the planner's engineering defaults; the plan says
they are not measured, so every decision records the thresholds it used. Promotion uses the lower
bound of the 95% confidence interval of the improvement, never a single best run.

Rules, all required for a promotion:
- every correctness gate passed;
- the affected stage improved by at least ``stage_speedup`` (lower confidence bound), OR peak memory
  dropped by at least ``memory_reduction``, OR the reliability gain is at least ``reliability_gain``;
- no comparable required workload regressed by more than ``max_regression`` (upper confidence bound);
- the end-to-end improvement, where measured, meets ``integrated_speedup``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Promotion thresholds. Each is recorded with the decision that used it."""

    stage_speedup: float = 1.5
    memory_reduction: float = 0.25
    reliability_gain: float = 0.05
    max_regression: float = 0.05
    integrated_speedup: float = 1.3


@dataclass(frozen=True, slots=True)
class Measurement:
    """A paired comparison of a candidate against the existing implementation.

    Attributes:
        speedup_lower: Lower 95% bound of baseline time divided by candidate time.
        speedup_point: Point estimate of the same ratio.
        memory_reduction: Fractional peak-memory reduction (positive is better).
        reliability_gain: Fractional reduction of the failure rate (positive is better).
        worst_regression: Upper 95% bound of the largest fractional slowdown on any required workload.
    """

    speedup_lower: float
    speedup_point: float
    memory_reduction: float
    reliability_gain: float
    worst_regression: float


@dataclass(frozen=True, slots=True)
class Decision:
    """Outcome of applying the rule: promote or keep the existing implementation, with reasons."""

    promote: bool
    reasons: tuple[str, ...]
    thresholds: Thresholds = field(default_factory=Thresholds)


def decide(
    correctness_passed: bool,
    measurement: Measurement,
    thresholds: Thresholds | None = None,
    integrated_speedup_lower: float | None = None,
) -> Decision:
    """Apply the promotion rule to one candidate.

    Args:
        correctness_passed: True only when every correctness gate passed.
        measurement: The paired measurement.
        thresholds: Thresholds to apply; recorded in the decision.
        integrated_speedup_lower: Lower bound of the end-to-end speedup, when measured.

    Returns:
        The decision with the reasons for it. A rejected candidate leaves the existing
        implementation in place.
    """
    thresholds = thresholds or Thresholds()
    reasons: list[str] = []
    if not correctness_passed:
        return Decision(False, ("correctness gate failed: never weakened for speed",), thresholds)
    stage_ok = measurement.speedup_lower >= thresholds.stage_speedup
    memory_ok = measurement.memory_reduction >= thresholds.memory_reduction
    reliability_ok = measurement.reliability_gain >= thresholds.reliability_gain
    if not (stage_ok or memory_ok or reliability_ok):
        reasons.append(
            "no stage, memory or reliability win meets its threshold "
            f"(speedup lower bound {measurement.speedup_lower:.3f}, "
            f"memory {measurement.memory_reduction:.3f}, reliability {measurement.reliability_gain:.3f})"
        )
    if measurement.worst_regression > thresholds.max_regression:
        reasons.append(
            f"regression {measurement.worst_regression:.3f} exceeds {thresholds.max_regression:.3f}"
        )
    if (
        integrated_speedup_lower is not None
        and integrated_speedup_lower < thresholds.integrated_speedup
    ):
        reasons.append(
            f"end-to-end speedup lower bound {integrated_speedup_lower:.3f} is below "
            f"{thresholds.integrated_speedup:.3f}"
        )
    if reasons:
        return Decision(False, tuple(reasons), thresholds)
    return Decision(True, ("all promotion rules met on the confidence bounds",), thresholds)
