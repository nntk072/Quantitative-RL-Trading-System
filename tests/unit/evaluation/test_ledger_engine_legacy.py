"""Legacy run artifacts converted to a v1 ledger, and the completion-marker rule.

The CSV files are written with the same pandas calls the run writer uses for
``equity.csv``, ``trades.csv``, ``account_state_trace.csv`` and
``breach_events.csv``. Each converted ledger must evaluate to the same metrics as
the existing pandas path on the same episode. A legacy trade table without a
``position_complete`` column must follow the legacy completion-inference rule.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pandas as pd
import pytest

from evaluation.ledger import (
    EpisodeLedgerError,
    EpisodeLedgerSpec,
    EpisodeMetrics,
    convert_legacy_run_artifacts,
    evaluate_episode_ledger,
    open_episode_ledger,
    write_episode_ledger,
)
from evaluation.metrics.performance import PerformanceMetrics, completed_position_trade_pnls
from tests.unit.evaluation.ledger_engine_support import (
    Fixture,
    existing_metrics,
    lifecycle,
    same_value,
    snapshot,
    spec,
)

SHARED_FIELDS = tuple(
    field.name
    for field in fields(EpisodeMetrics)
    if field.name in {f.name for f in fields(PerformanceMetrics)}
)


def _write_run(
    run_dir: Path,
    fixture: Fixture,
    *,
    marker: bool = True,
    account: bool = True,
    breach: bool = True,
) -> Path:
    """Write one fixture as the legacy CSV tables of a split.

    Args:
        run_dir: Split directory to create.
        fixture: Episode to write.
        marker: Whether ``trades.csv`` keeps its ``position_complete`` column.
        account: Whether ``account_state_trace.csv`` is written.
        breach: Whether ``breach_events.csv`` is written.

    Returns:
        The split directory.
    """
    run_dir.mkdir(parents=True)
    pd.Series(list(fixture.equity), dtype=float).to_csv(run_dir / "equity.csv", header=["equity"])
    trades = pd.DataFrame(list(fixture.trades))
    if not marker:
        trades = trades.drop(columns=["position_complete"])
    trades.to_csv(run_dir / "trades.csv", index=False)
    if account:
        pd.DataFrame(list(fixture.account_state)).to_csv(
            run_dir / "account_state_trace.csv", index=False
        )
    if breach and fixture.breach_events is not None:
        pd.DataFrame(list(fixture.breach_events), columns=["session_id"]).to_csv(
            run_dir / "breach_events.csv", index=False
        )
    return run_dir


def _complete_fixtures() -> list[Fixture]:
    """Return valid legacy-shaped episodes with complete account traces.

    Returns:
        Fixtures covering a complete, a breached, and an incomplete outcome.
    """
    return [
        Fixture(
            name="complete",
            spec=spec(n_sessions=2),
            equity=[105.0, 103.0, 110.0, 98.0, 101.0, 115.0],
            trades=[
                lifecycle("p1", "open"),
                lifecycle("p1", "tp_partial_close", pnl=2.0, net_pnl=2.0),
                lifecycle("p1", "close", pnl=3.0, net_pnl=3.0, complete=True, position_net=5.0),
                lifecycle("p2", "open"),
                lifecycle("p2", "stop_close", pnl=-4.0, net_pnl=-4.0, complete=True),
                lifecycle(None, "close", pnl=1.5, net_pnl=1.5),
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
            name="breached",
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
            name="incomplete",
            spec=spec(n_sessions=1, completed=False),
            equity=[100.0, 102.0, 101.0],
            trades=[lifecycle("p1", "open"), lifecycle("p1", "tp_partial_close", pnl=2.0)],
            account_state=[
                snapshot(0, 100.0, 100.0),
                snapshot(0, 102.0, 100.0),
                snapshot(0, 101.0, 100.0),
            ],
            breach_events=[],
        ),
    ]


@pytest.mark.parametrize("fixture", _complete_fixtures(), ids=lambda f: f.name)
def test_legacy_csv_round_trip_matches_the_existing_path(tmp_path: Path, fixture: Fixture) -> None:
    run = _write_run(tmp_path / "run", fixture)

    ledger_dir = convert_legacy_run_artifacts(run, tmp_path / "ledger", fixture.spec)
    record = evaluate_episode_ledger(ledger_dir.parent)
    reference = existing_metrics(fixture)

    assert record.metrics is not None
    for name in SHARED_FIELDS:
        assert same_value(getattr(record.metrics, name), getattr(reference, name)), name
    assert record.ledger_rows["equity"] == len(fixture.equity)


def test_legacy_trades_without_marker_follow_completion_inference(tmp_path: Path) -> None:
    rows = [
        lifecycle("p1", "open"),
        lifecycle("p1", "close", pnl=5.0, net_pnl=5.0),
        lifecycle(None, "close", pnl=1.0, net_pnl=1.0),
    ]
    fixture = Fixture(name="legacy", spec=spec(n_sessions=1), equity=[100.0, 106.0], trades=rows)
    run = _write_run(tmp_path / "run", fixture, marker=False, account=False, breach=False)

    ledger_dir = convert_legacy_run_artifacts(
        run, tmp_path / "ledger", spec(n_sessions=1, trace_complete=False)
    )
    record = evaluate_episode_ledger(ledger_dir.parent)

    records_without_key = [
        {k: v for k, v in row.items() if k != "position_complete"} for row in rows
    ]
    pnls, fills, incomplete = completed_position_trade_pnls(records_without_key)
    assert record.metrics is not None
    assert record.metrics.n_trades == len(pnls) == 2
    assert record.metrics.fill_count == fills
    assert record.metrics.incomplete_positions == incomplete
    manifest = json.loads((ledger_dir.parent / "ledger.json").read_text(encoding="utf-8"))
    assert manifest["trades_completion_marker_recorded"] is False


def test_null_marker_is_not_legacy_inference(tmp_path: Path) -> None:
    rows = [lifecycle("p1", "open"), lifecycle("p1", "close", pnl=5.0, net_pnl=5.0)]
    marked = Fixture(name="marked", spec=spec(n_sessions=1), equity=[100.0, 106.0], trades=rows)
    run = _write_run(tmp_path / "run", marked, account=False, breach=False)

    ledger_dir = convert_legacy_run_artifacts(
        run, tmp_path / "ledger", spec(n_sessions=1, trace_complete=False)
    )
    record = evaluate_episode_ledger(ledger_dir.parent)

    # The marker column is present but empty, so the explicit marker is missing.
    # The row is not counted as a completed position, unlike a legacy row with no marker.
    assert record.metrics is not None
    assert record.metrics.n_trades == 0
    assert open_episode_ledger(ledger_dir.parent).trades_completion_marker_recorded is True


def test_writer_refuses_marker_values_when_the_marker_is_cleared(tmp_path: Path) -> None:
    with pytest.raises(EpisodeLedgerError, match="completion marker"):
        write_episode_ledger(
            tmp_path / "bad",
            spec(),
            equity=[100.0, 101.0],
            trades=[lifecycle("p1", "close", pnl=1.0, complete=True)],
            trades_completion_marker_recorded=False,
        )


def test_default_ledgers_keep_their_manifest_and_identity_shape(tmp_path: Path) -> None:
    manifest_path = write_episode_ledger(tmp_path / "plain", spec(), equity=[100.0, 101.0])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "trades_completion_marker_recorded" not in manifest
    assert open_episode_ledger(tmp_path / "plain").trades_completion_marker_recorded is True


def test_legacy_run_without_equity_file_becomes_an_invalid_episode(tmp_path: Path) -> None:
    empty_run = tmp_path / "run"
    empty_run.mkdir()

    ledger_dir = convert_legacy_run_artifacts(
        empty_run, tmp_path / "ledger", spec(trace_complete=False)
    )
    record = evaluate_episode_ledger(ledger_dir.parent)

    assert record.status == "invalid"
    assert record.reasons == ("no_equity_observations",)


def test_breach_file_absent_means_breaches_are_not_recorded(tmp_path: Path) -> None:
    fixture = _complete_fixtures()[0]
    run = _write_run(tmp_path / "run", fixture, breach=False)

    ledger_dir = convert_legacy_run_artifacts(run, tmp_path / "ledger", fixture.spec)

    assert open_episode_ledger(ledger_dir.parent).breach_events_recorded is False


def test_complete_spec_without_account_trace_file_is_refused(tmp_path: Path) -> None:
    fixture = _complete_fixtures()[0]
    run = _write_run(tmp_path / "run", fixture, account=False)

    with pytest.raises(EpisodeLedgerError, match="account_state_trace.csv is absent"):
        convert_legacy_run_artifacts(run, tmp_path / "ledger", fixture.spec)


@pytest.mark.parametrize(
    ("pnl_cell", "complete_cell", "message"),
    [
        ("1.0", "maybe", "position_complete must be a boolean"),
        ("not-a-number", "True", "numeric ledger cell"),
    ],
)
def test_malformed_trade_cells_are_refused(
    tmp_path: Path, pnl_cell: str, complete_cell: str, message: str
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "equity.csv").write_text(",equity\n0,100.0\n1,101.0\n", encoding="utf-8")
    (run / "trades.csv").write_text(
        "position_id,type,pnl,net_pnl,position_complete,position_net_pnl\n"
        f"p1,close,{pnl_cell},1.0,{complete_cell},\n",
        encoding="utf-8",
    )

    with pytest.raises(EpisodeLedgerError, match=message):
        convert_legacy_run_artifacts(run, tmp_path / "ledger", spec(trace_complete=False))


def test_fractional_session_identifier_is_refused(tmp_path: Path) -> None:
    fixture = _complete_fixtures()[0]
    run = _write_run(tmp_path / "run", fixture)
    (run / "account_state_trace.csv").write_text(
        "session_id,equity,session_start_equity,cumulative_payouts\n0.5,105.0,100.0,0.0\n",
        encoding="utf-8",
    )

    with pytest.raises(EpisodeLedgerError, match="session_id must be an integer"):
        convert_legacy_run_artifacts(run, tmp_path / "ledger", fixture.spec)


def test_equity_file_without_equity_column_is_refused(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    pd.Series([100.0], dtype=float).to_csv(run / "equity.csv", header=["value"])

    with pytest.raises(EpisodeLedgerError, match="no equity column"):
        convert_legacy_run_artifacts(run, tmp_path / "ledger", spec(trace_complete=False))


def test_converted_spec_is_the_spec_the_caller_declared(tmp_path: Path) -> None:
    fixture = _complete_fixtures()[1]
    run = _write_run(tmp_path / "run", fixture)
    declared: EpisodeLedgerSpec = fixture.spec

    ledger_dir = convert_legacy_run_artifacts(run, tmp_path / "ledger", declared)
    ledger = open_episode_ledger(ledger_dir.parent)

    assert ledger.spec == declared
    assert ledger.breach_events_recorded is True
