"""Unit tests for live operability: metrics, SLO verdicts, structured logs and the halt file."""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import pytest

from live.operability.halt import EmergencyHalt
from live.operability.logging import StructuredLogger
from live.operability.metrics import Counter, Gauge, Histogram, Registry
from live.operability.slo import Objective, Verdict, evaluate

# --- metrics ---------------------------------------------------------------------------------


def test_counter_adds_non_negative_amounts() -> None:
    """A counter accumulates non-negative increments."""
    counter = Counter("c_total", "C")
    counter.inc()
    counter.inc(2.5)
    assert counter.value == 3.5


def test_counter_refuses_negative_increment() -> None:
    """A counter refuses to decrease."""
    with pytest.raises(ValueError, match="cannot decrease"):
        Counter("c_total", "C").inc(-1)


@pytest.mark.parametrize("amount", [math.nan, math.inf, -math.inf])
def test_counter_refuses_non_finite_increment_without_mutation(amount: float) -> None:
    """A rejected increment leaves the counter's last finite value intact."""
    counter = Counter("c_total", "C", value=2.0)
    with pytest.raises(ValueError, match="finite"):
        counter.inc(amount)
    assert counter.value == 2.0


def test_counter_refuses_overflow_without_mutation() -> None:
    """Finite increments cannot overflow the stored counter total."""
    counter = Counter("c_total", "C", value=1e308)
    with pytest.raises(ValueError, match="total must remain finite"):
        counter.inc(1e308)
    assert counter.value == 1e308


def test_gauge_stores_its_last_value_as_float() -> None:
    """A gauge keeps the last value set, as a float."""
    gauge = Gauge("g", "G")
    gauge.set(3)
    assert gauge.value == 3.0
    assert isinstance(gauge.value, float)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_gauge_refuses_non_finite_value_without_mutation(value: float) -> None:
    """A rejected gauge update leaves its last finite value intact."""
    gauge = Gauge("g", "G", value=2.0)
    with pytest.raises(ValueError, match="finite"):
        gauge.set(value)
    assert gauge.value == 2.0


def test_histogram_requires_non_empty_increasing_bounds() -> None:
    """Empty or decreasing histogram bounds are refused."""
    with pytest.raises(ValueError, match="increasing"):
        Histogram("h", "H", ())
    with pytest.raises(ValueError, match="increasing"):
        Histogram("h", "H", (2.0, 1.0))


def test_histogram_buckets_include_the_overflow_bucket() -> None:
    """Values go to the first bound they do not exceed; larger values land in overflow."""
    histogram = Histogram("h", "H", (1.0, 10.0))
    for value in (0.5, 1.0, 5.0, 50.0):
        histogram.observe(value)
    assert histogram.counts == [2, 1, 1]
    assert histogram.observations == 4
    assert histogram.total == 56.5


def test_histogram_keeps_supplied_bucket_counts() -> None:
    """Bucket counts passed in explicitly are kept rather than resized."""
    histogram = Histogram("h", "H", (1.0,), counts=[3, 4])
    assert histogram.counts == [3, 4]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_histogram_refuses_non_finite_observations(value: float) -> None:
    """NaN and infinite observations are refused."""
    histogram = Histogram("h", "H", (1.0,))
    with pytest.raises(ValueError, match="finite"):
        histogram.observe(value)


def test_registry_returns_metrics_and_refuses_duplicate_names() -> None:
    """Registered metrics can be fetched by name; a second registration is refused."""
    registry = Registry()
    counter = registry.counter("x_total", "X")
    assert registry.get("x_total") is counter
    assert isinstance(registry.gauge("g", "G"), Gauge)
    assert isinstance(registry.histogram("h", "H", (1.0,)), Histogram)
    with pytest.raises(ValueError, match="already registered"):
        registry.gauge("x_total", "X")


def test_registry_get_unknown_name_raises_key_error() -> None:
    """Fetching a metric that was never registered raises KeyError."""
    with pytest.raises(KeyError):
        Registry().get("missing")


def test_registry_renders_sorted_prometheus_text() -> None:
    """Every metric kind renders with HELP, TYPE and cumulative histogram buckets, sorted by name."""
    registry = Registry()
    registry.gauge("a_gauge", "A").set(2)
    registry.counter("b_total", "B").inc()
    histogram = registry.histogram("c_hist", "C", (1.0, 10.0))
    histogram.observe(0.5)
    histogram.observe(50.0)
    assert registry.render() == (
        "# HELP a_gauge A\n# TYPE a_gauge gauge\na_gauge 2.0\n"
        "# HELP b_total B\n# TYPE b_total counter\nb_total 1.0\n"
        "# HELP c_hist C\n# TYPE c_hist histogram\n"
        'c_hist_bucket{le="1.0"} 1\n'
        'c_hist_bucket{le="10.0"} 1\n'
        'c_hist_bucket{le="+Inf"} 2\n'
        "c_hist_sum 50.5\n"
        "c_hist_count 2\n"
    )


# --- service-level objectives ----------------------------------------------------------------


def _slo_registry() -> Registry:
    """Return a registry with one counter, one gauge, a histogram with data, and an empty one."""
    registry = Registry()
    registry.counter("refused", "refused").inc(3)
    registry.gauge("breach", "breach").set(1.0)
    lag = registry.histogram("lag", "lag", (1.0,))
    lag.observe(0.5)
    lag.observe(1.5)
    registry.histogram("empty_lag", "empty", (1.0,))
    return registry


def test_evaluate_passes_breaches_and_reports_no_data() -> None:
    """Each objective is passed, breached, or reported no_data, in input order."""
    objectives = [
        Objective("refusals", "refused", "<=", 5),
        Objective("breach_gauge", "breach", "<=", 0),
        Objective("lag_mean", "lag", ">=", 1.0),
        Objective("lag_low", "lag", "<=", 0.5),
        Objective("refusals_floor", "refused", ">=", 4),
        Objective("missing", "nope", "<=", 1),
        Objective("empty", "empty_lag", "<=", 1),
    ]
    verdicts = evaluate(objectives, _slo_registry())
    assert verdicts == [
        Verdict("refusals", "pass", 3.0),
        Verdict("breach_gauge", "breach", 1.0),
        Verdict("lag_mean", "pass", 1.0),
        Verdict("lag_low", "breach", 1.0),
        Verdict("refusals_floor", "breach", 3.0),
        Verdict("missing", "no_data", None),
        Verdict("empty", "no_data", None),
    ]


def test_evaluate_refuses_unknown_comparison_even_for_missing_metric() -> None:
    """An unknown comparison is an error, checked before the metric is looked up."""
    with pytest.raises(ValueError, match="unknown comparison"):
        evaluate([Objective("x", "missing", "==", 1)], Registry())


def test_evaluate_with_no_objectives_returns_no_verdicts() -> None:
    """An empty objective list yields an empty verdict list."""
    assert evaluate([], _slo_registry()) == []


# --- structured logging ----------------------------------------------------------------------


def test_event_writes_one_sorted_json_line_with_correlation_id() -> None:
    """Each event is one JSON line with sorted keys and the run's correlation id."""
    stream = io.StringIO()
    logger = StructuredLogger(stream=stream, correlation_id="run-1")
    logger.event("order_refused", reason="stale", client_order_id="c1")
    line = stream.getvalue()
    assert line.endswith("\n")
    assert line.count("\n") == 1
    record = json.loads(line)
    assert record == {
        "client_order_id": "c1",
        "correlation_id": "run-1",
        "event": "order_refused",
        "level": "info",
        "reason": "stale",
    }
    assert list(record) == sorted(record)


def test_default_correlation_id_and_warning_level() -> None:
    """A random 32-character correlation id is generated and the level can be set."""
    stream = io.StringIO()
    logger = StructuredLogger(stream=stream)
    assert len(logger.correlation_id) == 32
    logger.event("halt", level="warning")
    assert json.loads(stream.getvalue())["level"] == "warning"


def test_default_stream_is_standard_error() -> None:
    """Without a stream the logger writes to standard error."""
    assert StructuredLogger().stream is sys.stderr


def test_unknown_level_is_refused() -> None:
    """A level outside debug, info, warning and error is refused and nothing is written."""
    stream = io.StringIO()
    with pytest.raises(ValueError, match="unknown log level 'fatal'"):
        StructuredLogger(stream=stream).event("x", level="fatal")
    assert stream.getvalue() == ""


@pytest.mark.parametrize(
    "field", ["password", "api_token", "Secret_value", "API_KEY", "credential_id"]
)
def test_secret_like_field_names_are_refused(field: str) -> None:
    """A field whose name contains a secret word is refused before anything is written."""
    stream = io.StringIO()
    with pytest.raises(ValueError, match="looks like a secret"):
        StructuredLogger(stream=stream).event("x", **{field: "value"})
    assert stream.getvalue() == ""


def test_non_json_field_values_are_written_as_strings() -> None:
    """Values JSON cannot encode are written as their string form."""
    stream = io.StringIO()
    StructuredLogger(stream=stream).event("x", path=Path("run", "out"))
    assert json.loads(stream.getvalue())["path"] == str(Path("run", "out"))


# --- emergency halt file ---------------------------------------------------------------------


def test_halt_file_lifecycle(tmp_path: Path) -> None:
    """The halt file is created with its reason, reported active, and removed on clear."""
    switch = EmergencyHalt(tmp_path / "ops" / "HALT")
    assert not switch.active()
    switch.clear()
    switch.raise_halt("operator drill")
    assert switch.active()
    assert (tmp_path / "ops" / "HALT").read_text(encoding="utf-8") == "operator drill\n"
    switch.clear()
    assert not switch.active()
