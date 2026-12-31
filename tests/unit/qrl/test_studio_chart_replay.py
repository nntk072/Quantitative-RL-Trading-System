from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from qrl.studio import StudioState, serve_studio
from qrl.studio.market_feed import load_studio_candles
from qrl.studio.replay import StudioPaperSession, run_auto_strategy_backtest
from qrl.studio.telemetry import list_training_runs, load_training_run_telemetry

from artifacts.invariants import InvariantViolationError


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_market_feed_demo_and_local_csv_round_trip(tmp_path: Path) -> None:
    demo = load_studio_candles(
        tmp_path, source="demo", symbol="US100.cash", timeframe="M15", limit=60
    )
    assert demo["bar_count"] == 60
    assert demo["is_synthetic_demo"] is True
    assert len(demo["overlays"]["ema20"]) == 60
    assert len(demo["sha256"]) == 64

    csv_path = tmp_path / "data" / "bars.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2025.01.02\t14:30:00\t100.0\t102.0\t99.0\t101.0\t10\t0\t1\n"
        "2025.01.02\t14:45:00\t101.0\t104.0\t100.5\t103.0\t12\t0\t1\n",
        encoding="utf-8",
    )
    local = load_studio_candles(
        tmp_path, source="local_csv", symbol="TEST", file_path="data/bars.csv", limit=50
    )
    assert local["bar_count"] == 2
    assert local["is_synthetic_demo"] is False

    with pytest.raises(InvariantViolationError, match="escapes repository root"):
        load_studio_candles(tmp_path, source="local_csv", symbol="TEST", file_path="../outside.csv")


def test_auto_backtest_and_manual_replay_oco_hit(tmp_path: Path) -> None:
    demo = load_studio_candles(tmp_path, source="demo", symbol="NQ", timeframe="M5", limit=100)
    candles = demo["candles"]
    bt = run_auto_strategy_backtest(candles, strategy="breakout", initial_equity=50_000.0)
    assert len(bt["equity_curve"]) == 100
    assert len(bt["valuation"]["valuation_sha256"]) == 64

    # Construct deterministic bars where a long TP is hit on bar 2.
    seq = [
        {"time": 100, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
        {"time": 160, "open": 100.0, "high": 102.0, "low": 99.5, "close": 101.5},
        {"time": 220, "open": 101.5, "high": 106.0, "low": 101.0, "close": 105.0},
    ]
    session = StudioPaperSession(initial_equity=10_000.0)
    session.place_manual_order(
        side="long",
        bar_idx=0,
        entry_time=100,
        entry_price=100.0,
        stop_price=98.0,
        target_price=105.0,
        qty=10.0,
    )
    snap = session.step_to(seq, 2)
    assert snap["open_position"] is None
    assert len(snap["trades"]) == 1
    assert snap["trades"][0]["exit_reason"] == "target"
    assert snap["trades"][0]["pnl_usd"] == pytest.approx(50.0)


def test_telemetry_discovers_and_reads_progress_csv(tmp_path: Path) -> None:
    run_dir = tmp_path / "outputs" / "demo_run"
    run_dir.mkdir(parents=True)
    (run_dir / "progress.csv").write_text(
        "time/total_timesteps,rollout/ep_rew_mean,train/value_loss\n100,1.5,0.2\n200,2.7,0.1\n",
        encoding="utf-8",
    )
    runs = list_training_runs(tmp_path)
    assert len(runs) == 1
    detail = load_training_run_telemetry(tmp_path, runs[0]["path"])
    assert detail["series"]["steps"] == [100.0, 200.0]
    assert detail["series"]["rewards"] == [1.5, 2.7]


def test_studio_chart_replay_and_backtest_http_round_trip(tmp_path: Path) -> None:
    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert "QRL Studio v5" in html and "/assets/" in html

        code, loaded = _post_json(
            f"{base}/api/chart/load",
            {"source": "demo", "symbol": "US100.cash", "timeframe": "M15", "limit": 80},
        )
        assert code == 200 and loaded["bar_count"] == 80
        assert len(loaded["overlays"]["bb_upper"]) == 80
        assert "fvg_count" in loaded["summary"]

        code, bt = _post_json(f"{base}/api/backtest/run", {"strategy": "mean_reversion"})
        assert code == 200 and "valuation_sha256" in bt["valuation"]

        with urllib.request.urlopen(f"{base}/api/compute/resources", timeout=10) as resp:
            hw = json.loads(resp.read().decode("utf-8"))
            assert hw["cpu_count"] >= 1 and "recommendations" in hw

        with urllib.request.urlopen(f"{base}/api/config/schema", timeout=10) as resp:
            schema = json.loads(resp.read().decode("utf-8"))
            assert "defaults" in schema and "variants" in schema

        code, blocked = _post_json(
            f"{base}/api/train/launch",
            {"timesteps": 1000, "period_role": "locked_oos_2026", "dry_run": True},
        )
        assert code == 400 and "locked/report" in blocked["error"]

        code, dry = _post_json(
            f"{base}/api/train/launch",
            {"timesteps": 1000, "period_role": "development_validation", "dry_run": True},
        )
        assert code == 200 and dry["dry_run"] is True and dry["validated"] is False

        entry = loaded["candles"][5]["close"]
        code, placed = _post_json(
            f"{base}/api/trade/manual",
            {
                "action": "open",
                "side": "long",
                "bar_idx": 5,
                "entry_price": entry,
                "stop_price": entry - 50.0,
                "target_price": entry + 100.0,
                "qty": 1.0,
            },
        )
        assert code == 409 and "scoped paper ticket" in placed["error"]

        code, stepped = _post_json(f"{base}/api/trade/replay-step", {"bar_idx": 10})
        assert code == 200 and stepped["cursor_idx"] == 10

        code, reset = _post_json(f"{base}/api/trade/reset", {"initial_equity": 100_000.0})
        assert code == 200 and reset["open_position"] is None

        with urllib.request.urlopen(f"{base}/api/runs", timeout=10) as resp:
            assert json.loads(resp.read().decode("utf-8"))["runs"] == []
    finally:
        server.shutdown()
        server.server_close()


def test_watchlist_does_not_invent_missing_prices(tmp_path: Path) -> None:
    from qrl.studio.market_feed import get_watchlist_quotes

    quotes = get_watchlist_quotes(
        tmp_path,
        [
            {"ticker": "BTCUSDT", "source": "binance"},
            {"ticker": "TEST", "source": "local_csv", "file_path": "data/missing.csv"},
            {"ticker": "US100.cash", "source": "demo"},
        ],
    )
    for quote in quotes[:2]:
        assert quote["actual_source"] is None
        assert quote["last"] is None and quote["sparkline"] == []
        assert not quote["is_synthetic_demo"]
    assert quotes[2]["actual_source"] == "demo" and quotes[2]["is_synthetic_demo"]


def test_chart_candle_bounds_and_source_clock(tmp_path: Path) -> None:
    demo = load_studio_candles(tmp_path, timeframe="M15", limit=20)
    first = demo["candles"][0]
    assert first["close_time"] - first["time"] == 900
    assert demo["actual_source"] == "demo"
    assert demo["clock"] == "simulated"
    assert demo["candles"][1]["time"] == first["close_time"]
    assert first["candle_id"] != demo["candles"][1]["candle_id"]
    assert first["candle_id"] == load_studio_candles(tmp_path, limit=30)["candles"][0]["candle_id"]


def test_unverified_actions_and_missing_backtest_are_not_success(tmp_path: Path) -> None:
    from urllib.error import HTTPError

    state = StudioState(repo_root=tmp_path)
    with serve_studio(state, port=0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            for route in ("performance", "report.html"):
                with pytest.raises(HTTPError) as error:
                    urllib.request.urlopen(f"{base}/api/stats/{route}?source=backtest", timeout=5)
                assert error.value.code == 409
            code, result = _post_json(
                f"{base}/api/train/launch", {"dry_run": True, "timesteps": 1000}
            )
            assert code == 200 and result["executed"] is False
            assert result["validated"] is False
            assert state.job_manager is not None and not state.job_manager.list_jobs()
        finally:
            server.shutdown()
            thread.join()


def test_training_preview_binds_actual_period_and_rejects_unregistered_study(
    tmp_path: Path,
) -> None:
    from qrl.studio.server import _build_training_launch_plan

    (tmp_path / "config/base").mkdir(parents=True)
    (tmp_path / "config/base/default.yaml").write_bytes(
        Path("config/base/default.yaml").read_bytes()
    )
    state = StudioState(repo_root=tmp_path)
    draft = _build_training_launch_plan(
        state, {"study_id": "missing.study", "period_role": "development_validation"}
    )
    assert draft["can_submit"] is False
    assert draft["actual_period_role"] == "final_report_only"
    assert any("registered" in msg for msg in draft["blocking_reasons"])
    assert any("report" in msg for msg in draft["blocking_reasons"])
    assert not (tmp_path / "outputs").exists()
