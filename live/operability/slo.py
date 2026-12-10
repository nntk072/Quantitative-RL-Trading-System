"""Service-level objectives checked against the metrics registry.

An objective names a metric and a bound. A metric that is not registered, or has no data, is reported
as ``no_data`` rather than passing, so an absent measurement can never look healthy.
"""

from __future__ import annotations

from dataclasses import dataclass

from live.operability.metrics import Counter, Gauge, Histogram, Registry


@dataclass(frozen=True, slots=True)
class Objective:
    """One objective: ``metric`` ``comparison`` ``bound``.

    For a histogram the observed value is its mean; for a counter or gauge it is the value.
    """

    name: str
    metric: str
    comparison: str
    bound: float


@dataclass(frozen=True, slots=True)
class Verdict:
    """Result of one objective: ``pass``, ``breach`` or ``no_data``."""

    name: str
    status: str
    observed: float | None


def _observed(metric: Counter | Gauge | Histogram) -> float | None:
    """Return a metric's observed value, or None when a histogram has no observations.

    Args:
        metric: Metric to read.

    Returns:
        Observed value, or None for a histogram with no observations.
    """
    if isinstance(metric, Histogram):
        return metric.total / metric.observations if metric.observations else None
    return metric.value


def evaluate(objectives: list[Objective], registry: Registry) -> list[Verdict]:
    """Evaluate every objective against the registry.

    Args:
        objectives: The objectives to check.
        registry: The metrics registry.

    Returns:
        One verdict per objective, in the same order.

    Raises:
        ValueError: If a comparison is not ``<=`` or ``>=``.
    """
    verdicts: list[Verdict] = []
    for objective in objectives:
        if objective.comparison not in {"<=", ">="}:
            raise ValueError(f"unknown comparison {objective.comparison!r}")
        try:
            observed = _observed(registry.get(objective.metric))
        except KeyError:
            observed = None
        if observed is None:
            verdicts.append(Verdict(objective.name, "no_data", None))
            continue
        ok = (
            observed <= objective.bound
            if objective.comparison == "<="
            else observed >= objective.bound
        )
        verdicts.append(Verdict(objective.name, "pass" if ok else "breach", observed))
    return verdicts
