"""Differential check: the episode-ledger engine against the existing evaluation path.

Each fixture is written once as a chunked ledger for the engine and handed as
identical Python data to the existing ``compute_metrics`` and the pandas
``calculate_metrics`` adapter. Valid episodes must agree field by field, and
invalid episodes must be preserved as ``invalid`` by the engine where the
existing path raises.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from evaluation.ledger import EpisodeMetrics, evaluate_episode_ledger
from evaluation.metrics.performance import PerformanceMetrics
from tests.unit.evaluation.ledger_engine_support import (
    Fixture,
    existing_compute_metrics,
    existing_metrics,
    lifecycle,
    same_value,
    snapshot,
    spec,
    write,
)

# time_to_ruin_availability is a reason label, not a metric: the engine names the missing breach
# history and the existing path names the missing account trace. Both refuse the same value.
SHARED_FIELDS = tuple(
    field.name
    for field in fields(EpisodeMetrics)
    if field.name in {f.name for f in fields(PerformanceMetrics)}
    and field.name != "time_to_ruin_availability"
)


def valid_fixtures() -> list[Fixture]:
    """Return valid episodes that exercise every branch of the existing definitions.

    Returns:
        Fixtures with a complete, breached, incomplete, no-trade, or unavailable outcome.
    """
    return [
        Fixture(
            name="mixed_positions",
            spec=spec(n_sessions=2, n_breach_sessions=0, breach_count=0),
            equity=[105.0, 103.0, 110.0, 98.0, 101.0, 115.0],
            trades=[
                lifecycle("p1", "open"),
                lifecycle("p1", "tp_partial_close", pnl=2.0, net_pnl=2.0),
                lifecycle("p1", "close", pnl=3.0, net_pnl=3.0, complete=True, position_net=5.0),
                lifecycle("p2", "open"),
                lifecycle("p2", "stop_close", pnl=-4.0, net_pnl=-4.0, complete=True),
                lifecycle(None, "close", pnl=1.5, net_pnl=1.5),
                lifecycle("p3", "open"),
            ],
            account_state=[
                snapshot(0, 105.0, 100.0),
                snapshot(0, 103.0, 100.0),
                snapshot(0, 110.0, 100.0),
                snapshot(1, 98.0, 110.0),
                snapshot(1, 101.0, 110.0),
                snapshot(1, 115.0, 110.0),
            ],
            breach_events=[],
        ),
        Fixture(
            name="payout_boundary_ambiguous",
            spec=spec(n_sessions=2),
            equity=[100.0, 102.0, 104.0, 101.0],
            trades=[lifecycle("p1", "close", pnl=3.0, net_pnl=3.0, complete=True)],
            account_state=[
                snapshot(0, 100.0, 100.0, 0.0),
                snapshot(0, 102.0, 100.0, 0.0),
                snapshot(1, 104.0, 102.0, 5.0),
                snapshot(1, 101.0, 102.0, 5.0),
            ],
            breach_events=[],
        ),
        Fixture(
            name="breach_then_ruin",
            spec=spec(n_sessions=3, n_breach_sessions=1, breach_count=1),
            equity=[100.0, 97.0, 90.0, 90.0],
            trades=[
                lifecycle("p1", "open"),
                lifecycle("p1", "stop_close", pnl=-10.0, net_pnl=-10.0, complete=True),
            ],
            account_state=[
                snapshot(0, 100.0, 100.0),
                snapshot(1, 97.0, 100.0),
                snapshot(1, 90.0, 100.0),
                snapshot(2, 90.0, 90.0),
            ],
            breach_events=[{"session_id": 1}],
        ),
        Fixture(
            name="flat_no_trade",
            spec=spec(n_sessions=1, n_breach_sessions=0),
            equity=[100.0, 100.0, 100.0],
            account_state=[snapshot(0, 100.0, 100.0), snapshot(0, 100.0, 100.0)],
            breach_events=[],
        ),
        Fixture(
            name="incomplete_split",
            spec=spec(n_sessions=1, completed=False),
            equity=[100.0, 101.0, 99.0],
            trades=[lifecycle("p1", "close", pnl=1.0, net_pnl=1.0, complete=True)],
            account_state=[snapshot(0, 101.0, 100.0), snapshot(0, 99.0, 100.0)],
            breach_events=[],
        ),
        Fixture(
            name="trace_incomplete",
            spec=spec(n_sessions=1, trace_complete=False),
            equity=[100.0, 104.0],
            trades=[lifecycle("p1", "close", pnl=4.0, net_pnl=4.0, complete=True)],
            account_state=[snapshot(0, 104.0, 100.0)],
            breach_events=[],
        ),
        Fixture(
            name="breach_events_unrecorded",
            spec=spec(n_sessions=1, n_breach_sessions=None, breach_count=1),
            equity=[100.0, 95.0],
            account_state=[snapshot(0, 95.0, 100.0)],
            breach_events=None,
        ),
        Fixture(
            name="breach_count_without_events",
            spec=spec(n_sessions=1, n_breach_sessions=None, breach_count=2),
            equity=[100.0, 98.0, 97.0],
            account_state=[snapshot(0, 98.0, 100.0), snapshot(0, 97.0, 100.0)],
            breach_events=[],
        ),
        Fixture(
            name="breach_session_not_in_trace",
            spec=spec(n_sessions=1, n_breach_sessions=1, breach_count=1),
            equity=[100.0, 99.0],
            account_state=[snapshot(0, 99.0, 100.0)],
            breach_events=[{"session_id": 7}],
        ),
        Fixture(
            name="non_contiguous_sessions",
            spec=spec(n_sessions=2),
            equity=[100.0, 101.0, 102.0],
            account_state=[
                snapshot(0, 100.0, 100.0),
                snapshot(1, 101.0, 100.0),
                snapshot(0, 102.0, 100.0),
            ],
            breach_events=[],
        ),
        Fixture(
            name="losses_only",
            spec=spec(n_sessions=1),
            equity=[100.0, 95.0, 90.0],
            trades=[
                lifecycle("p1", "close", pnl=-5.0, net_pnl=-5.0, complete=True),
                lifecycle("p2", "close", pnl=-5.0, net_pnl=-5.0, complete=True),
            ],
            account_state=[snapshot(0, 95.0, 100.0), snapshot(0, 90.0, 100.0)],
            breach_events=[],
        ),
        Fixture(
            name="breakeven_only",
            spec=spec(n_sessions=1),
            equity=[100.0, 100.0],
            trades=[lifecycle("p1", "close", pnl=0.0, net_pnl=0.0, complete=True)],
            breach_events=[],
        ),
        Fixture(
            name="nonpositive_session_opening",
            spec=spec(n_sessions=1),
            equity=[100.0, 95.0],
            trades=[lifecycle("p1", "close", pnl=-5.0, net_pnl=-5.0, complete=True)],
            account_state=[snapshot(0, 95.0, 0.0)],
            breach_events=[],
        ),
    ]


def invalid_fixtures() -> list[Fixture]:
    """Return episodes whose equity cannot support metrics.

    Returns:
        Fixtures with zero, negative, missing, or infinite equity.
    """
    return [
        Fixture(name="equity_zero", spec=spec(), equity=[100.0, 0.0]),
        Fixture(name="equity_negative", spec=spec(), equity=[100.0, -5.0]),
        Fixture(name="equity_missing", spec=spec(), equity=[100.0, None]),
        Fixture(name="equity_infinite", spec=spec(), equity=[100.0, float("inf")]),
    ]


def _assert_fields_match(engine: EpisodeMetrics, existing: PerformanceMetrics) -> None:
    """Assert that every shared metric field agrees between the two paths.

    Args:
        engine: Metrics from the episode-ledger engine.
        existing: Metrics from the existing evaluation path.
    """
    mismatches = [
        (name, getattr(engine, name), getattr(existing, name))
        for name in SHARED_FIELDS
        if not same_value(getattr(engine, name), getattr(existing, name))
    ]
    assert mismatches == []


@pytest.mark.parametrize("fixture", valid_fixtures(), ids=lambda f: f.name)
def test_engine_matches_compute_metrics_on_the_same_ledger(
    tmp_path: Path, fixture: Fixture
) -> None:
    """The engine reproduces ``compute_metrics`` for every valid fixture episode.

    Args:
        tmp_path: Pytest temporary directory.
        fixture: Episode written to the chunked ledger and to the existing path.
    """
    record = evaluate_episode_ledger(write(fixture, tmp_path))

    assert record.metrics is not None
    _assert_fields_match(record.metrics, existing_compute_metrics(fixture))


@pytest.mark.parametrize(
    "fixture",
    [f for f in valid_fixtures() if f.spec.breach_count == (f.spec.n_breach_sessions or 0)],
    ids=lambda f: f.name,
)
def test_engine_matches_pandas_adapter_on_the_same_ledger(tmp_path: Path, fixture: Fixture) -> None:
    """The engine also matches the pandas adapter used by the training and reporting path.

    The adapter derives its compatibility breach count from the session count, so this
    check is limited to fixtures where that count is consistent.

    Args:
        tmp_path: Pytest temporary directory.
        fixture: Episode written to the chunked ledger and to the adapter.
    """
    record = evaluate_episode_ledger(write(fixture, tmp_path))
    existing = existing_metrics(fixture)

    assert record.metrics is not None
    _assert_fields_match(record.metrics, existing)
    assert record.metrics.fill_count == int(existing.extras["fill_count"])
    assert record.metrics.incomplete_positions == int(existing.extras["incomplete_positions"])


@pytest.mark.parametrize("fixture", invalid_fixtures(), ids=lambda f: f.name)
def test_invalid_equity_is_preserved_where_the_existing_path_raises(
    tmp_path: Path, fixture: Fixture
) -> None:
    """Invalid equity raises in the existing path but yields a preserved invalid record.

    Args:
        tmp_path: Pytest temporary directory.
        fixture: Episode with unusable equity.
    """
    with pytest.raises(ValueError):
        existing_compute_metrics(fixture)

    record = evaluate_episode_ledger(write(fixture, tmp_path))

    assert record.status == "invalid"
    assert record.is_invalid
    assert record.metrics is None
    assert record.is_negative is None
    assert record.reasons
