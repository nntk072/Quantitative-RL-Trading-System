"""Schema v1 sidecar: written once, read back verified, and refused when a digest or count differs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evaluation.ledger.v1_store import SIDECAR_NAME, read_v1_tables, write_v1_tables
from evaluation.ledger.v1_tables import (
    DecisionRow,
    EpisodeTables,
    FillRow,
    OrderRow,
    ReconciliationError,
)


def _tables() -> EpisodeTables:
    return EpisodeTables(
        decisions=(DecisionRow("d1", "ep", 0, "1"),),
        orders=(OrderRow("o1", "d1", "BUY", 2.0),),
        fills=(FillRow("p1", "o1", 2.0, 100.0),),
        risk=(),
        exits=(),
    )


def test_tables_round_trip_verified_and_reconciled(tmp_path: Path) -> None:
    write_v1_tables(tmp_path, _tables())
    assert read_v1_tables(tmp_path) == _tables()


def test_a_second_write_is_refused(tmp_path: Path) -> None:
    write_v1_tables(tmp_path, _tables())
    with pytest.raises(FileExistsError):
        write_v1_tables(tmp_path, _tables())


def test_a_changed_row_fails_its_digest(tmp_path: Path) -> None:
    write_v1_tables(tmp_path, _tables())
    path = tmp_path / SIDECAR_NAME
    document = json.loads(path.read_text(encoding="utf-8"))
    document["tables"]["fills"]["data"][0]["price"] = 999.0
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ReconciliationError, match="digest does not match"):
        read_v1_tables(tmp_path)


def test_a_missing_or_foreign_document_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ReconciliationError, match="no v1 tables"):
        read_v1_tables(tmp_path)
    (tmp_path / SIDECAR_NAME).write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    with pytest.raises(ReconciliationError, match="wrong schema"):
        read_v1_tables(tmp_path)


def test_rows_that_do_not_reconcile_are_not_written(tmp_path: Path) -> None:
    bad = EpisodeTables(
        decisions=(DecisionRow("d1", "ep", 0, "1"),),
        orders=(OrderRow("o1", "missing", "BUY", 2.0),),
        fills=(),
        risk=(),
        exits=(),
    )
    with pytest.raises(ReconciliationError, match="unknown decision"):
        write_v1_tables(tmp_path, bad)
    assert not (tmp_path / SIDECAR_NAME).exists()


def test_daily_loss_risk_rows_are_derived_with_a_strict_breach_rule() -> None:
    from evaluation.ledger.v1_derive import derive_risk_rows

    rows: list[dict[str, Any]] = [
        {"equity": 1000.0, "session_start_equity": 1000.0},
        {"equity": 975.0, "session_start_equity": 1000.0},
        {"equity": 950.0, "session_start_equity": 1000.0},
        {"equity": None, "session_start_equity": 1000.0},
    ]
    risk = derive_risk_rows(rows, episode_id="ep", daily_loss_limit=50.0)
    assert [row.step for row in risk] == [0, 1, 2]
    assert [row.breached for row in risk] == [False, False, False]
    worse = derive_risk_rows(rows[1:3], episode_id="ep", daily_loss_limit=49.0)
    assert [row.breached for row in worse] == [False, True]
    assert all(row.measure == "daily_loss" for row in risk)


def test_risk_rows_round_trip_through_the_sidecar(tmp_path: Path) -> None:
    from evaluation.ledger.v1_derive import derive_risk_rows

    rows = [{"equity": 950.0, "session_start_equity": 1000.0}]
    tables = EpisodeTables(
        decisions=(),
        orders=(),
        fills=(),
        risk=derive_risk_rows(rows, episode_id="ep", daily_loss_limit=40.0),
        exits=(),
    )
    write_v1_tables(tmp_path, tables)
    restored = read_v1_tables(tmp_path)
    assert restored == tables
    assert restored.risk[0].breached is True


def test_trailing_drawdown_and_equity_floor_follow_the_guardrail_rules() -> None:
    from evaluation.ledger.v1_derive import derive_drawdown_rows

    rows: list[dict[str, Any]] = [
        {"equity": 1000.0},
        {"equity": 1100.0},
        {"equity": 1050.0},
        {"equity": 950.0},
    ]
    trailing = derive_drawdown_rows(rows, episode_id="ep", trailing_cap=100.0)
    # Peak 1100; drawdowns 0, 0, 50, 150. The cap breaches at >= 100, so only the last row does.
    assert [row.value for row in trailing] == [0.0, 0.0, 50.0, 150.0]
    assert [row.breached for row in trailing] == [False, False, False, True]
    at_cap = derive_drawdown_rows(rows[1:3], episode_id="ep", trailing_cap=50.0)
    assert at_cap[-1].breached is True  # 50 == 50 breaches under >=
    floor = derive_drawdown_rows(rows, episode_id="ep", equity_floor=1000.0)
    assert [row.breached for row in floor] == [False, False, False, True]  # only 950 is below 1000
    assert all(row.measure == "equity_floor" for row in floor)


def test_lifecycle_only_trade_log_writes_no_v1_sidecar_and_says_so(tmp_path: Path) -> None:
    from evaluation.rollout.ledger_episode import run_episode_to_ledger
    from tests.unit.evaluation.test_ledger_engine_rollout import FakeEnv, _winning_trade_log

    result = run_episode_to_ledger(
        FakeEnv([100.0, 101.0, 99.0, 104.0], trade_log=_winning_trade_log()),
        lambda observation: 0,
        tmp_path / "ledger",
    )

    assert result.v1_sidecar_written is False
    assert not (tmp_path / "ledger" / "v1_tables.json").exists()
