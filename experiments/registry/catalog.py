"""Metric dictionary of the result registry: names, units and definition text.

The names and definitions come from :class:`evaluation.ledger.record.EpisodeMetrics`.
Definitions are read from that class's own docstring, so the registry cannot
describe a metric differently from the code that computes it. The units are
declared here; a test checks that every computed field has one.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from evaluation.ledger.record import EpisodeMetrics

EPISODE_AGGREGATION: Final = "episode"

# Availability reason fields and the metric fields each one qualifies.
AVAILABILITY_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "breach_event_count_availability": ("breach_event_count",),
    "breach_rate_availability": ("breach_rate",),
    "daily_return_availability": (
        "daily_return_count",
        "daily_return_mean_pct",
        "daily_return_std_pct",
        "daily_return_min_pct",
        "daily_return_max_pct",
    ),
    "time_to_ruin_availability": ("time_to_ruin_sessions",),
}

METRIC_UNITS: Final[Mapping[str, str]] = {
    "sharpe": "ratio",
    "sortino": "ratio",
    "calmar": "ratio",
    "max_drawdown": "fraction",
    "total_return_pct": "percent",
    "total_pnl": "account_currency",
    "profit_factor": "ratio",
    "win_rate": "fraction",
    "expectancy": "account_currency",
    "n_trades": "count",
    "fill_count": "count",
    "incomplete_positions": "count",
    "breach_count": "count",
    "breach_event_count": "count",
    "breach_session_count": "sessions",
    "breach_rate": "fraction",
    "turnover": "positions_per_observation",
    "max_consec_loss": "count",
    "avg_trade": "account_currency",
    "daily_return_count": "count",
    "daily_return_mean_pct": "percent",
    "daily_return_std_pct": "percent",
    "daily_return_min_pct": "percent",
    "daily_return_max_pct": "percent",
    "time_to_ruin_sessions": "sessions",
    "ruin_event_observed": "bool",
    "ruin_time_censored": "bool",
    "periods_per_year": "periods",
}

_DEFINITION_LINE = re.compile(r"^ {8}([a-z_0-9]+): (.+)$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    """One episode-level metric the registry stores in long form.

    Attributes:
        name: Field name on ``EpisodeMetrics``.
        unit: Declared unit.
        definition: Definition text taken from the ``EpisodeMetrics`` docstring.
        availability_field: Availability reason field that qualifies this metric, or ``None``.
    """

    name: str
    unit: str
    definition: str
    availability_field: str | None


def _definitions_from_docstring() -> dict[str, str]:
    """Return the attribute definitions written in the ``EpisodeMetrics`` docstring.

    Returns:
        Mapping from field name to its one-line definition.
    """
    doc = EpisodeMetrics.__doc__ or ""
    return {match.group(1): match.group(2).strip() for match in _DEFINITION_LINE.finditer(doc)}


def metric_catalog() -> tuple[MetricDefinition, ...]:
    """Return every numeric or boolean metric field in declaration order.

    Availability strings are not metrics; each is attached to the metrics it qualifies.

    Returns:
        Metric definitions in ``EpisodeMetrics`` field order.

    Raises:
        KeyError: If a metric field lacks a unit or a docstring definition.
    """
    definitions = _definitions_from_docstring()
    owner_of = {
        metric: field for field, metrics in AVAILABILITY_FIELDS.items() for metric in metrics
    }
    catalog: list[MetricDefinition] = []
    for field in dataclasses.fields(EpisodeMetrics):
        if field.name in AVAILABILITY_FIELDS:
            continue
        catalog.append(
            MetricDefinition(
                name=field.name,
                unit=METRIC_UNITS[field.name],
                definition=definitions[field.name],
                availability_field=owner_of.get(field.name),
            )
        )
    return tuple(catalog)


METRIC_CATALOG: Final[tuple[MetricDefinition, ...]] = metric_catalog()
METRIC_CATALOG_BY_NAME: Final[Mapping[str, MetricDefinition]] = {
    metric.name: metric for metric in METRIC_CATALOG
}
