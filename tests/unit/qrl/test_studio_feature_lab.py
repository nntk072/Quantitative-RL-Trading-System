"""Unit and HTTP contract tests for QRL Studio Feature Lab, Alerts, and Symbol Search."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

import duckdb
import pytest
from qrl.studio.alerts import StudioAlertEngine
from qrl.studio.feature_lab import (
    ResearchFeatureStore,
    compute_expression_series,
    evaluate_feature_research,
)
from qrl.studio.market_feed import load_studio_candles, search_studio_symbols
from qrl.studio.server import StudioState, serve_studio

from artifacts.invariants import InvariantViolationError


def _sample_candles(count: int = 80) -> list[dict[str, Any]]:
    """Generate deterministic synthetic OHLCV bars for unit tests.

    Args:
        count: Number of bars to return.

    Returns:
        List of synthetic candle dicts from the offline demo feed.
    """
    feed = load_studio_candles(
        Path.cwd(), source="demo", symbol="US100.cash", timeframe="M15", limit=count
    )
    return list(feed["candles"])


def test_compute_expression_series_rejects_unsafe_ast_and_negative_lag() -> None:
    """Verify AST whitelist blocks arbitrary code execution and future lookahead."""
    candles = _sample_candles(30)
    vals = compute_expression_series(candles, "zscore(close, 10) + 0.5 * wick_ratio()")
    assert len(vals) == 30

    with pytest.raises(InvariantViolationError):
        compute_expression_series(candles, "lag(close, -1)")
    with pytest.raises(InvariantViolationError):
        compute_expression_series(candles, "__import__('os').system('echo hi')")
    with pytest.raises(InvariantViolationError):
        compute_expression_series(candles, "close.real")


def test_evaluate_feature_research_proves_causality_and_metrics() -> None:
    """Verify causal audit passes and IC/quintile metrics populate for causal formula."""
    candles = _sample_candles(80)
    audit = evaluate_feature_research(
        candles,
        name="mom_z20",
        expression="zscore(close, 20)",
        pane="sub",
    )
    assert audit["causal_passed"] is True
    assert audit["causal_max_diff"] == 0.0
    assert len(audit["values"]) == 80
    assert len(audit["timestamps"]) == 80
    assert audit["ic_5"] is not None
    assert audit["rank_ic_5"] is not None


def test_research_feature_store_duckdb_lifecycle(tmp_path: Path) -> None:
    """Verify DuckDB register, list, promote, export, and research-run persistence."""
    store = ResearchFeatureStore(tmp_path)
    saved = store.register_feature(
        name="ema_spread",
        expression="ema(close, 8) - ema(close, 21)",
        pane="sub",
        description="Fast minus slow EMA",
    )
    assert saved["source"] == "custom_duckdb"
    assert saved["name"] == "ema_spread"

    candles = _sample_candles(60)
    audit = evaluate_feature_research(candles, name="ema_spread", expression=saved["expression"])
    run_id = store.record_research_run(audit, symbol="US100.cash", timeframe="M15")
    assert len(run_id) == 12

    with pytest.raises(InvariantViolationError, match="registered feature evidence"):
        store.promote_feature(name="ema_spread", promoted=True)
    with pytest.raises(InvariantViolationError, match="verified"):
        store.register_feature(name="bypass", expression="close", promoted_to_rl=True)
    assert not any(f["name"] == "ema_spread" and f["promoted_to_rl"] for f in store.list_features())

    runs = store.list_research_runs(limit=10)
    assert len(runs) == 1
    assert runs[0]["feature_name"] == "ema_spread"


def _legacy_studio_database(root: Path) -> Path:
    path = root / "logs/studio/research.duckdb"
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as conn:
        conn.execute(
            "CREATE TABLE feature_definitions (name VARCHAR PRIMARY KEY, expression VARCHAR NOT NULL, "
            "pane VARCHAR NOT NULL, sha256 VARCHAR NOT NULL, promoted_to_rl BOOLEAN NOT NULL, "
            "description VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
        )
        conn.execute(
            "INSERT INTO feature_definitions VALUES "
            "('legacy', 'close', 'sub', 'fixture-hash', false, 'kept', '2026-01-01')"
        )
    return path


def test_studio_schema_upgrade_preserves_legacy_rows_and_is_idempotent(tmp_path: Path) -> None:
    path = _legacy_studio_database(tmp_path)
    with duckdb.connect(str(path)) as conn:
        conn.execute(
            "CREATE TABLE feature_research_runs (run_id VARCHAR PRIMARY KEY, "
            "feature_name VARCHAR NOT NULL, symbol VARCHAR NOT NULL, timeframe VARCHAR NOT NULL, "
            "causal_passed BOOLEAN NOT NULL, ic_1 DOUBLE, ic_5 DOUBLE, ic_15 DOUBLE, "
            "rank_ic_5 DOUBLE, quintile_spread_bps DOUBLE, sha256 VARCHAR NOT NULL, "
            "created_at_utc VARCHAR NOT NULL)"
        )
        conn.execute(
            "INSERT INTO feature_research_runs VALUES "
            "('old-run', 'legacy', 'US100', 'M15', false, NULL, NULL, NULL, NULL, NULL, "
            "'fixture-hash', '2026-01-01')"
        )
        conn.execute(
            "CREATE TABLE trade_journal (entry_id VARCHAR PRIMARY KEY, trade_id INTEGER NOT NULL, "
            "symbol VARCHAR NOT NULL, side VARCHAR NOT NULL, pnl_usd DOUBLE NOT NULL, "
            "tags VARCHAR NOT NULL, note VARCHAR NOT NULL, updated_at_utc VARCHAR NOT NULL)"
        )
        conn.execute(
            "INSERT INTO trade_journal VALUES "
            "('old-entry', 1, 'US100', 'buy', 0, '[]', 'kept', '2026-01-01')"
        )
    first = ResearchFeatureStore(tmp_path).list_features()
    legacy = next(row for row in first if row["name"] == "legacy")
    assert legacy["description"] == "kept"
    assert ResearchFeatureStore(tmp_path).list_features() == first
    with duckdb.connect(str(path), read_only=True) as conn:
        for table, column in (
            ("feature_definitions", "promotion_study_id"),
            ("feature_research_runs", "provenance_json"),
            ("trade_journal", "context_json"),
        ):
            columns = {row[1] for row in conn.execute(f"PRAGMA table_info('{table}')").fetchall()}
            assert column in columns
        assert conn.execute(
            "SELECT feature_name, provenance_json FROM feature_research_runs WHERE run_id = 'old-run'"
        ).fetchone() == ("legacy", None)
        assert conn.execute(
            "SELECT note, context_json FROM trade_journal WHERE entry_id = 'old-entry'"
        ).fetchone() == ("kept", None)
    store = ResearchFeatureStore(tmp_path)
    new_id = store.record_research_run(
        {"name": "legacy", "causal_passed": False, "sha256": "fixture-hash"},
        symbol="US100",
        timeframe="M15",
    )
    assert {row["run_id"] for row in store.list_research_runs()} == {"old-run", new_id}


def test_failed_studio_schema_upgrade_rolls_back(tmp_path: Path) -> None:
    path = _legacy_studio_database(tmp_path)
    with duckdb.connect(str(path)) as conn:
        conn.execute("CREATE VIEW trade_journal AS SELECT 1 AS incompatible")
    with pytest.raises(duckdb.Error):
        ResearchFeatureStore(tmp_path)
    with duckdb.connect(str(path), read_only=True) as conn:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info('feature_definitions')").fetchall()
        }
        assert "promotion_study_id" not in columns
        assert conn.execute("SELECT description FROM feature_definitions").fetchone() == ("kept",)


def test_studio_startup_reports_another_process_holding_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from qrl.studio.server import main

    path = _legacy_studio_database(tmp_path)
    script = (
        "import duckdb, sys; conn = duckdb.connect(sys.argv[1]); "
        "print('ready', flush=True); sys.stdin.read(); conn.close()"
    )
    with subprocess.Popen(
        [sys.executable, "-c", script, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as holder:
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "ready"
            monkeypatch.chdir(tmp_path)
            with pytest.raises(SystemExit) as failure:
                main(["--port", "0"])
            assert failure.value.code == 2
            assert "another Studio process" in capsys.readouterr().err
        finally:
            if holder.stdin is not None:
                holder.stdin.close()
            holder.wait(timeout=10)
    assert any(row["name"] == "legacy" for row in ResearchFeatureStore(tmp_path).list_features())


def test_studio_alert_engine_trigger_and_delete() -> None:
    """Verify price-cross alert evaluation, once deactivation, and deletion."""
    engine = StudioAlertEngine()
    rule = engine.create_rule(
        symbol="BTCUSDT",
        condition="crosses_above",
        target_price=100.0,
        message="Breakout",
        once=True,
    )
    assert engine.evaluate_price(symbol="BTCUSDT", prev_price=98.0, current_price=99.5) == []
    hits = engine.evaluate_price(symbol="BTCUSDT", prev_price=99.5, current_price=100.5)
    assert len(hits) == 1
    assert hits[0]["alert_id"] == rule["alert_id"]
    assert hits[0]["active"] is False
    # Once rule must not fire a second time.
    assert engine.evaluate_price(symbol="BTCUSDT", prev_price=99.0, current_price=102.0) == []
    assert engine.delete_rule(rule["alert_id"]) is True
    assert engine.list_rules() == []


def test_symbol_search_and_research_http_endpoints(tmp_path: Path) -> None:
    """Verify ``/api/symbols/search``, ``/api/alerts/*``, and ``/api/research/features/*``."""
    symbols = search_studio_symbols(tmp_path, "btc")
    assert any(s["ticker"] == "BTCUSDT" and s["source"] == "binance" for s in symbols)

    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/api/symbols/search?q=ndx", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert len(data["symbols"]) >= 1

        req = urllib.request.Request(
            f"{base}/api/chart/load",
            data=json.dumps(
                {"source": "demo", "symbol": "US100.cash", "timeframe": "M15", "limit": 60}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200

        req_eval = urllib.request.Request(
            f"{base}/api/research/features/evaluate",
            data=json.dumps(
                {"name": "z20", "expression": "zscore(close, 20)", "pane": "sub"}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_eval, timeout=5) as resp:
            audit = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert audit["causal_passed"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_causal_audit_records_multiple_cutoffs_and_unverified_identity() -> None:
    candles = _sample_candles(80)
    audit = evaluate_feature_research(candles, name="test", expression="ema(close, 8)")
    assert len(audit["causal_checks"]) >= 3
    assert all(c["passed"] for c in audit["causal_checks"])
    assert audit["provenance"]["dataset_sha256"]
    assert audit["provenance"]["evidence_status"] == "exploratory_unverified"
    altered = [dict(c) for c in candles]
    altered[-1]["close"] *= 1.01
    other = evaluate_feature_research(altered, name="test", expression="ema(close, 8)")
    assert other["provenance"]["dataset_sha256"] != audit["provenance"]["dataset_sha256"]
