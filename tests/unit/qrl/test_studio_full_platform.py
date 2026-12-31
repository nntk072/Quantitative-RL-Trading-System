from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from qrl.studio import StudioState, serve_studio
from qrl.studio.feature_inspector import inspect_candle_features
from qrl.studio.live_bridge import check_broker_env_readiness
from qrl.studio.market_feed import load_studio_candles
from qrl.studio.slurm_bridge import render_slurm_batch_script
from qrl.studio.strategy_builder import (
    list_strategy_presets,
    save_strategy_preset,
    sweep_dom_order,
)
from qrl.studio.stream import compare_training_runs, format_sse_event
from qrl.studio.tearsheet import build_backtest_tearsheet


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


def test_feature_inspector_tearsheet_and_strategy_presets(tmp_path: Path) -> None:
    candles = load_studio_candles(tmp_path, source="demo", symbol="NQ", limit=60)["candles"]
    audit = inspect_candle_features(candles)
    assert audit["all_finite"] is True
    assert audit["bar_count"] == 60
    assert len(audit["top_correlations"]) > 0

    trades = [
        {
            "trade_id": 1,
            "mode": "auto",
            "side": "long",
            "entry_idx": 1,
            "exit_idx": 5,
            "entry_time": 1735828200,
            "exit_time": 1735831800,
            "entry_price": 100.0,
            "exit_price": 110.0,
            "stop_price": 95.0,
            "target_price": 110.0,
            "qty": 10.0,
            "pnl_usd": 100.0,
            "r_multiple": 2.0,
            "exit_reason": "target",
        },
        {
            "trade_id": 2,
            "mode": "auto",
            "side": "short",
            "entry_idx": 6,
            "exit_idx": 9,
            "entry_time": 1735835400,
            "exit_time": 1735839000,
            "entry_price": 110.0,
            "exit_price": 115.0,
            "stop_price": 115.0,
            "target_price": 100.0,
            "qty": 10.0,
            "pnl_usd": -50.0,
            "r_multiple": -1.0,
            "exit_reason": "stop",
        },
    ]
    ts = build_backtest_tearsheet(10_000.0, [10_000.0, 10_100.0, 10_050.0], trades)
    assert ts["max_consecutive_wins"] == 1
    assert ts["max_consecutive_losses"] == 1
    assert ts["avg_win_usd"] == pytest.approx(100.0)
    assert ts["avg_loss_usd"] == pytest.approx(-50.0)
    assert len(ts["tearsheet_sha256"]) == 64

    saved = save_strategy_preset(tmp_path, "EMA Cross", {"name": "EMA Cross"})
    assert saved["name"] == "EMA_Cross"
    presets = list_strategy_presets(tmp_path)
    assert len(presets) == 1 and presets[0]["sha256"] == saved["sha256"]


def test_sse_slurm_broker_readiness_and_dom_sweep(tmp_path: Path) -> None:
    frame = format_sse_event("status", {"ok": True}).decode("utf-8")
    assert frame.startswith("event: status\ndata: ") and frame.endswith("\n\n")

    run_a = tmp_path / "outputs" / "run_a"
    run_a.mkdir(parents=True)
    (run_a / "progress.csv").write_text(
        "time/total_timesteps,rollout/ep_rew_mean\n100,1.2\n200,2.4\n", encoding="utf-8"
    )
    cmp = compare_training_runs(tmp_path, ["outputs/run_a"])
    assert cmp["runs"][0]["last_reward"] == pytest.approx(2.4)

    script = render_slurm_batch_script(
        job_name="qrl-test",
        partition="gpu-h200-141g-short",
        gpus=1,
        cpus=8,
        mem_gb=32,
        time_limit="02:00:00",
        command="qrl-study validate",
    )
    assert "#SBATCH --gpus=1" in script and "scancel" not in script

    fixture_value = "fixture-value-42"
    readiness = check_broker_env_readiness({"DATABENTO_API_KEY": fixture_value})
    db_row = next(r for r in readiness if r["broker_id"] == "databento")
    assert db_row["configured"] is True
    assert fixture_value not in json.dumps(readiness)

    sweep = sweep_dom_order(21000.0, is_buy=True, qty=25.0, tick_size=0.25, levels=6)
    assert sweep["synthetic"] is True
    assert sweep["filled_qty"] == pytest.approx(25.0)
    assert sweep["unfilled_qty"] == pytest.approx(0.0)


def test_full_platform_http_endpoints(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    bar_text = (
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2025.01.02\t14:30:00\t100.0\t102.0\t99.0\t101.0\t10\t0\t1\n"
        "2025.01.02\t14:45:00\t101.0\t103.0\t100.0\t102.0\t12\t0\t1\n"
    )
    (data / "A_M15.csv").write_text(bar_text, encoding="utf-8")
    (data / "B_M15.csv").write_text(bar_text, encoding="utf-8")

    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/api/catalog", timeout=10) as resp:
            assert len(json.loads(resp.read().decode("utf-8"))["entries"]) == 2

        with urllib.request.urlopen(f"{base}/api/live/brokers", timeout=10) as resp:
            brokers = json.loads(resp.read().decode("utf-8"))["brokers"]
            assert any(b["broker_id"] == "mt5" for b in brokers)

        with urllib.request.urlopen(f"{base}/api/compute/slurm/inventory", timeout=10) as resp:
            assert "available" in json.loads(resp.read().decode("utf-8"))

        with urllib.request.urlopen(f"{base}/api/stream/status", timeout=10) as resp:
            assert resp.headers["Content-Type"].startswith("text/event-stream")
            assert "event: status" in resp.read().decode("utf-8")

        code, rec = _post_json(
            f"{base}/api/reconcile/files",
            {"primary_path": "data/A_M15.csv", "reference_path": "data/B_M15.csv"},
        )
        assert code == 200 and rec["passed"] is True

        code, _ = _post_json(f"{base}/api/chart/load", {"source": "demo", "limit": 60})
        assert code == 200
        code, feat = _post_json(f"{base}/api/features/inspect", {})
        assert code == 200 and feat["all_finite"] is True

        code, sweep = _post_json(f"{base}/api/dom/sweep", {"is_buy": True, "qty": 15.0})
        assert code == 200 and sweep["filled_qty"] == pytest.approx(15.0)

        code, preset = _post_json(
            f"{base}/api/strategy/presets", {"name": "TestPreset", "spec": {"x": 1}}
        )
        assert code == 201 and preset["name"] == "TestPreset"

        code, slurm = _post_json(
            f"{base}/api/compute/slurm/script",
            {"job_name": "demo", "partition": "cpu", "gpus": 0, "cpus": 4, "mem_gb": 8},
        )
        assert code == 200 and "#SBATCH --cpus-per-task=4" in slurm["script"]
    finally:
        server.shutdown()
        server.server_close()
