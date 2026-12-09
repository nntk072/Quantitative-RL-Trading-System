"""Command-line DuckDB run metrics for a chunked episode ledger (DATA-QUERY)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from research_tools.market_data.market_data import query_episode_ledger as query

from evaluation.ledger.schema import EpisodeLedgerSpec
from evaluation.ledger.writer import write_episode_ledger

EQUITY: list[float | None] = [100.0, 105.0, None, 98.0, 110.0, 104.0, 120.0]
TRADES: list[dict[str, Any]] = [
    {
        "position_id": "p1",
        "type": "exit",
        "pnl": 5.0,
        "net_pnl": 4.0,
        "position_complete": True,
        "position_net_pnl": 4.0,
    },
    {
        "position_id": "p2",
        "type": "exit",
        "pnl": -2.0,
        "net_pnl": -3.0,
        "position_complete": False,
        "position_net_pnl": None,
    },
]


def _write(directory: Path) -> Path:
    spec = EpisodeLedgerSpec(
        initial_balance=100.0,
        periods_per_year=252,
        n_sessions=1,
        n_breach_sessions=0,
        breach_count=0,
        completed_data_split=True,
        account_state_trace_complete=True,
    )
    write_episode_ledger(directory, spec, equity=EQUITY, trades=TRADES, chunk_rows=3)
    return directory


def test_main_prints_run_metrics_matching_pandas(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = _write(tmp_path / "ledger")
    assert query.main([str(directory)]) == 0
    report = json.loads(capsys.readouterr().out)
    series = pd.Series(EQUITY, dtype=float)
    assert report["engine"] == "duckdb"
    assert report["equity"]["rows"] == len(EQUITY)
    assert report["equity"]["valued_rows"] == int(series.notna().sum())
    assert report["equity"]["first_equity"] == 100.0
    assert report["equity"]["last_equity"] == 120.0
    assert report["equity"]["max_drawdown"] == pytest.approx(
        float((series.cummax() - series).max())
    )
    assert report["trades"]["trade_rows"] == 2
    assert report["trades"]["positions"] == 2
    assert report["trades"]["net_pnl_sum"] == pytest.approx(1.0)
    assert report["trades"]["complete_rows"] == 1
    assert report["trades"]["losing_rows"] == 1


def test_main_rejects_a_tampered_chunk_with_exit_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = _write(tmp_path / "ledger")
    chunk = sorted((directory / "equity").glob("*.parquet"))[0]
    chunk.write_bytes(chunk.read_bytes() + b"\0")
    assert query.main([str(directory)]) == 2
    assert "checksum mismatch" in capsys.readouterr().err


def test_main_rejects_a_directory_without_a_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "not_a_ledger"
    empty.mkdir()
    assert query.main([str(empty)]) == 2
    assert "error:" in capsys.readouterr().err
