"""In-process metrics with Prometheus text exposition. No network and no client library.

Counters only go up, gauges hold the last value, and histograms count observations into fixed
buckets. ``Registry.render`` returns the text format Prometheus scrapes, and the same values feed
the SLO checks in ``slo``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Counter:
    """Monotonic counter."""

    name: str
    help: str
    value: float = 0.0

    def inc(self, amount: float = 1.0) -> None:
        """Add a finite, non-negative amount.

        Raises:
            ValueError: If the amount is negative or not finite.

        Args:
            amount: Non-negative amount to add.
        """
        if not math.isfinite(amount):
            raise ValueError("counter increments must be finite")
        if amount < 0:
            raise ValueError("a counter cannot decrease")
        total = self.value + amount
        if not math.isfinite(total):
            raise ValueError("counter total must remain finite")
        self.value = total


@dataclass
class Gauge:
    """Last-value gauge."""

    name: str
    help: str
    value: float = 0.0

    def set(self, value: float) -> None:
        """Set the gauge to a finite ``value``.

        Raises:
            ValueError: If ``value`` is not finite.

        Args:
            value: New gauge value.
        """
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("gauge values must be finite")
        self.value = value


@dataclass
class Histogram:
    """Histogram with fixed upper bounds; one extra bucket counts values above the last bound."""

    name: str
    help: str
    bounds: tuple[float, ...]
    counts: list[int] = field(default_factory=list)
    total: float = 0.0
    observations: int = 0

    def __post_init__(self) -> None:
        """Validate the histogram bounds and size the bucket counts."""
        if not self.bounds or list(self.bounds) != sorted(self.bounds):
            raise ValueError("histogram bounds must be non-empty and increasing")
        if not self.counts:
            self.counts = [0] * (len(self.bounds) + 1)

    def observe(self, value: float) -> None:
        """Record one observation.

        Raises:
            ValueError: If the value is not finite.

        Args:
            value: Observation to record.
        """
        if not math.isfinite(value):
            raise ValueError("histogram observations must be finite")
        index = next((i for i, bound in enumerate(self.bounds) if value <= bound), len(self.bounds))
        self.counts[index] += 1
        self.total += value
        self.observations += 1


class Registry:
    """Holds named metrics and renders them in the Prometheus text format."""

    def __init__(self) -> None:
        """Create an empty metric registry."""
        self._metrics: dict[str, Counter | Gauge | Histogram] = {}

    def _add(self, metric: Counter | Gauge | Histogram) -> None:
        """Register a metric, refusing a duplicate name.

        Args:
            metric: Metric to register.
        """
        if metric.name in self._metrics:
            raise ValueError(f"metric {metric.name} is already registered")
        self._metrics[metric.name] = metric

    def counter(self, name: str, help: str) -> Counter:
        """Create and register a counter.

        Args:
            name: Metric name.
            help: Help text for the metric.

        Returns:
            The registered counter.
        """
        metric = Counter(name, help)
        self._add(metric)
        return metric

    def gauge(self, name: str, help: str) -> Gauge:
        """Create and register a gauge.

        Args:
            name: Metric name.
            help: Help text for the metric.

        Returns:
            The registered gauge.
        """
        metric = Gauge(name, help)
        self._add(metric)
        return metric

    def histogram(self, name: str, help: str, bounds: tuple[float, ...]) -> Histogram:
        """Create and register a histogram.

        Args:
            name: Metric name.
            help: Help text for the metric.
            bounds: Increasing upper bucket bounds.

        Returns:
            The registered histogram.
        """
        metric = Histogram(name, help, bounds)
        self._add(metric)
        return metric

    def get(self, name: str) -> Counter | Gauge | Histogram:
        """Return a registered metric by name.

        Raises:
            KeyError: If the metric is not registered.

        Args:
            name: Name of the metric.

        Returns:
            The registered metric.
        """
        return self._metrics[name]

    def render(self) -> str:
        """Return every metric in the Prometheus text exposition format, sorted by name.

        Returns:
            Metrics in Prometheus text exposition format, sorted by name.
        """
        lines: list[str] = []
        for name in sorted(self._metrics):
            metric = self._metrics[name]
            if isinstance(metric, Histogram):
                kind = "histogram"
            elif isinstance(metric, Gauge):
                kind = "gauge"
            else:
                kind = "counter"
            lines.append(f"# HELP {name} {metric.help}")
            lines.append(f"# TYPE {name} {kind}")
            if isinstance(metric, Histogram):
                running = 0
                for bound, count in zip(metric.bounds, metric.counts, strict=False):
                    running += count
                    lines.append(f'{name}_bucket{{le="{bound}"}} {running}')
                running += metric.counts[-1]
                lines.append(f'{name}_bucket{{le="+Inf"}} {running}')
                lines.append(f"{name}_sum {metric.total}")
                lines.append(f"{name}_count {metric.observations}")
            else:
                lines.append(f"{name} {metric.value}")
        return "\n".join(lines) + "\n"
