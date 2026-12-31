"""Unit and integration tests for QRL Studio v5 backend and self-hosted dist bundle."""

from __future__ import annotations

import base64
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from qrl.studio.copy_trader import CopyTraderManager
from qrl.studio.disk_browser import (
    create_workspace_folder,
    delete_workspace_paths,
    get_linux_disk_summary,
    list_disk_directory,
    preview_disk_file,
    read_workspace_download,
    rename_workspace_path,
    upload_workspace_file,
    write_workspace_file,
)
from qrl.studio.feature_lab import ResearchFeatureStore, screen_all_features
from qrl.studio.market_feed import (
    _resample_candles,
    get_watchlist_quotes,
    load_studio_candles,
    save_candles_to_local_archive,
)
from qrl.studio.model_trader import ModelChartRunner
from qrl.studio.replay import StudioPaperSession, compute_position_size
from qrl.studio.script_engine import run_qrl_script
from qrl.studio.server import StudioState, serve_studio
from qrl.studio.tearsheet import run_monte_carlo_simulation, run_parameter_grid_sweep

from artifacts.invariants import InvariantViolationError
from live.control_plane.api import ControlPlaneController

_DIST_DIR = Path(__file__).resolve().parents[3] / "qrl" / "studio" / "static" / "dist"


def _bars(count: int = 80) -> list[dict[str, Any]]:
    """Return deterministic offline demo OHLCV candles.

    Args:
        count: Number of bars to generate.

    Returns:
        List of candle dicts.
    """
    return list(
        load_studio_candles(
            Path.cwd(), source="demo", symbol="US100.cash", timeframe="M15", limit=count
        )["candles"]
    )


def test_pending_orders_breakeven_partial_close_and_size_calc() -> None:
    """Verify pending limit trigger, breakeven move, partial scale-out, and position sizing."""
    sizing = compute_position_size(
        equity=100_000.0, risk_pct=1.0, entry_price=20_000.0, stop_price=19_900.0
    )
    assert sizing["risk_usd"] == 1000.0
    assert sizing["qty"] == 10.0

    session = StudioPaperSession(initial_equity=100_000.0)
    session.set_cost_model(commission_per_unit=1.0, slippage_points=0.5)
    session.place_pending_order(
        side="long",
        order_type="limit",
        trigger_price=100.0,
        stop_price=95.0,
        target_price=110.0,
        qty=4.0,
    )
    bars = [
        {"time": 1, "open": 102.0, "high": 103.0, "low": 99.5, "close": 101.0},
        {"time": 2, "open": 101.0, "high": 105.0, "low": 100.5, "close": 104.0},
    ]
    snap = session.step_to(bars, 0)
    assert snap["open_position"] is not None
    assert snap["pending_orders"] == []

    be_snap = session.move_stop_to_breakeven()
    assert be_snap["open_position"]["stop_price"] == 100.0

    part_snap = session.partial_close_open_position(
        fraction=0.5, bar_idx=1, exit_time=2, exit_price=104.0
    )
    assert part_snap["open_position"]["qty"] == 2.0
    assert len(part_snap["trades"]) == 1
    assert part_snap["trades"][0]["exit_reason"] == "partial_close"


def test_model_chart_runner_respects_control_plane_and_live_lock(tmp_path: Path) -> None:
    """Verify paper_auto is blocked when paused and live_shadow_locked never executes."""
    candles = _bars(60)
    session = StudioPaperSession(initial_equity=100_000.0)
    cp = ControlPlaneController()
    runner = ModelChartRunner()

    runner.attach(
        repo_root=tmp_path,
        mode="live_shadow_locked",
        source="auto_strategy",
        strategy_name="breakout",
        symbol="US100.cash",
    )
    res_locked = runner.step_bar(
        candles=candles, bar_idx=25, paper_session=session, control_plane=cp
    )
    assert res_locked["decision"]["executed"] is False
    assert res_locked["decision"]["execution_note"] == "live_dispatch_locked_fail_closed"

    cp.pause()
    runner.attach(
        repo_root=tmp_path,
        mode="paper_auto",
        source="auto_strategy",
        strategy_name="breakout",
        symbol="US100.cash",
    )
    res_paused = runner.step_bar(
        candles=candles, bar_idx=25, paper_session=session, control_plane=cp
    )
    assert res_paused["decision"]["executed"] is False


def test_monte_carlo_grid_sweep_screening_and_readonly_sql(tmp_path: Path) -> None:
    """Verify Monte Carlo, 2D sweep, batch screening, DuckDB journal/templates, and SQL guard."""
    candles = _bars(80)
    mc = run_monte_carlo_simulation(
        100_000.0,
        [
            {
                "trade_id": i,
                "mode": "auto",
                "side": "long",
                "entry_idx": i,
                "exit_idx": i + 1,
                "entry_time": i,
                "exit_time": i + 1,
                "entry_price": 100.0,
                "exit_price": 101.0,
                "stop_price": 99.0,
                "target_price": 102.0,
                "qty": 1.0,
                "pnl_usd": 100.0 if i % 2 == 0 else -50.0,
                "r_multiple": 1.0 if i % 2 == 0 else -0.5,
                "exit_reason": "target",
            }
            for i in range(12)
        ],
        iterations=50,
        seed=7,
    )
    assert mc["iterations"] == 50
    assert mc["equity_p95"] >= mc["equity_p5"]

    sweep = run_parameter_grid_sweep(candles, risk_pcts=(0.005, 0.01), rr_ratios=(1.5, 2.0))
    assert len(sweep["cells"]) == 4

    store = ResearchFeatureStore(tmp_path)
    ranked = screen_all_features(candles, store, symbol="US100.cash", timeframe="M15")
    assert len(ranked) >= 5
    assert ranked[0]["causal_passed"] is True

    store.save_journal_entry(
        trade_id=1, symbol="US100.cash", side="long", pnl_usd=250.0, tags="ny", note="clean"
    )
    assert len(store.list_journal_entries()) == 1

    store.save_template(name="Dark MTF", payload={"theme": "dark", "multiChart": True})
    assert store.list_templates()[0]["name"] == "Dark MTF"

    qr = store.query_readonly_sql("SELECT name FROM workspace_templates")
    assert qr["row_count"] == 1
    with pytest.raises(InvariantViolationError):
        store.query_readonly_sql("DROP TABLE workspace_templates")

    archived = save_candles_to_local_archive(
        tmp_path, source="demo", symbol="US100.cash", timeframe="M15", limit=40
    )
    assert (tmp_path / archived["path"]).is_file()
    assert (tmp_path / archived["manifest_path"]).is_file()


def test_self_hosted_dist_bundle_has_zero_external_cdn_urls(tmp_path: Path) -> None:
    """Verify compiled React/TS bundle exists, serves on ``/``, and embeds zero CDN URLs."""
    index_file = _DIST_DIR / "index.html"
    assert index_file.is_file()
    for asset in _DIST_DIR.rglob("*"):
        if asset.is_file() and asset.suffix in {".html", ".js", ".css"}:
            text = asset.read_text(encoding="utf-8", errors="ignore")
            assert "cdn.jsdelivr.net" not in text
            assert "unpkg.com" not in text

    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "QRL Studio v5" in html
            assert "/assets/" in html
        with urllib.request.urlopen(f"{base}/api/model-trader/status", timeout=5) as resp:
            status = json.loads(resp.read().decode("utf-8"))
            assert status["live_broker_locked"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_topstepx_demo_account_live_tick_reverse_brackets_and_persistence(tmp_path: Path) -> None:
    """Verify TopstepX demo account presets, live-tick fills/breach latch, reverse, and drag move."""
    session = StudioPaperSession(initial_equity=100_000.0)
    snap = session.configure_account(account_preset="50k_combine", reset_session=True)
    assert snap["account"]["initial_equity"] == 50_000.0
    assert snap["account"]["daily_loss_limit_usd"] == 1_000.0
    assert snap["account"]["trailing_max_dd_usd"] == 2_000.0

    # Pending limit order + drag-move shifts trigger, SL, and TP together
    session.place_pending_order(
        side="long",
        order_type="limit",
        trigger_price=20_000.0,
        stop_price=19_900.0,
        target_price=20_200.0,
        qty=2.0,
    )
    moved = session.update_pending_order("P1", trigger_price=20_010.0)
    assert moved["pending_orders"][0]["trigger_price"] == 20_010.0
    assert moved["pending_orders"][0]["stop_price"] == 19_910.0
    assert moved["pending_orders"][0]["target_price"] == 20_210.0

    # Live tick fills limit order at 20,005
    filled = session.on_live_tick(price=20_005.0, timestamp=100)
    assert filled["open_position"] is not None
    assert filled["pending_orders"] == []

    # Modify SL/TP brackets
    mod = session.update_open_brackets(stop_price=19_950.0, target_price=20_150.0)
    assert mod["open_position"]["stop_price"] == 19_950.0
    assert mod["open_position"]["target_price"] == 20_150.0

    # Reverse position closes Long and opens Short
    rev = session.reverse_open_position(bar_idx=1, timestamp=105, price=20_050.0)
    assert rev["open_position"]["side"] == "short"
    assert len(rev["trades"]) == 1

    # DLL breach auto-flattens and latches lockout (cannot unlock until reset)
    session.update_open_brackets(stop_price=22_000.0, target_price=19_000.0)
    breached = session.on_live_tick(price=21_000.0, timestamp=110)
    assert breached["open_position"] is None
    assert breached["account"]["breach_type"] == "daily_loss_limit"
    assert breached["account"]["lockout_active"] is True
    with pytest.raises(InvariantViolationError):
        session.set_lockout(False)

    # Verify /api/chart/load does NOT wipe existing account balance/trades
    state = StudioState(repo_root=tmp_path)
    state.paper_session.configure_account(account_preset="50k_combine", reset_session=True)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        req = urllib.request.Request(
            f"{base}/api/chart/load",
            data=json.dumps(
                {"source": "demo", "symbol": "US100.cash", "timeframe": "M15"}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["account_snapshot"]["account"]["initial_equity"] == 50_000.0
        with urllib.request.urlopen(f"{base}/api/trade/account", timeout=5) as resp:
            acct = json.loads(resp.read().decode("utf-8"))
            assert acct["account"]["account_preset"] == "50k_combine"
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(f"{base}/api/stats/performance?source=backtest", timeout=5)
        assert missing.value.code == 409
        with urllib.request.urlopen(
            f"{base}/api/stats/performance?source=paper", timeout=5
        ) as resp:
            stats = json.loads(resp.read().decode("utf-8"))
            assert stats["source_used"] == "paper"
            assert "daily_pnl" in stats
            assert "session_pnl" in stats
            assert "weekday_pnl" in stats
            assert "consistency" in stats
            assert len(stats["session_pnl"]) == 4
            assert len(stats["weekday_pnl"]) == 7
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_disk_batch_delete_and_rename_with_guardrails(tmp_path: Path) -> None:
    """Verify multi-folder/file deletion, rename, and refusal of protected repo paths."""
    create_workspace_folder(tmp_path, "logs/studio/notes/dir_a")
    create_workspace_folder(tmp_path, "logs/studio/notes/dir_b")
    write_workspace_file(tmp_path, "logs/studio/notes/dir_a/note.txt", "hello")
    (tmp_path / "qrl").mkdir()

    renamed = rename_workspace_path(tmp_path, "logs/studio/notes/dir_b", "dir_b_renamed")
    assert renamed["new_path"] == "logs/studio/notes/dir_b_renamed"
    assert (tmp_path / "logs/studio/notes/dir_b_renamed").is_dir()

    res = delete_workspace_paths(
        tmp_path, ["logs/studio/notes/dir_a", "logs/studio/notes/dir_b_renamed", "qrl"]
    )
    assert res["deleted_count"] == 2
    assert not (tmp_path / "logs/studio/notes/dir_a").exists()
    assert not (tmp_path / "logs/studio/notes/dir_b_renamed").exists()
    assert (tmp_path / "qrl").is_dir()
    assert len(res["errors"]) == 1

    with pytest.raises(InvariantViolationError):
        delete_workspace_paths(tmp_path, ["qrl"])
    with pytest.raises(InvariantViolationError):
        rename_workspace_path(tmp_path, "qrl", "qrl_bad")


def test_watchlist_quotes_and_persistent_drawings_roundtrip(tmp_path: Path) -> None:
    """Verify fast watchlist quote snapshots and DuckDB chart drawing persistence."""
    quotes = get_watchlist_quotes(tmp_path, [{"ticker": "US100.cash", "source": "demo"}])
    assert len(quotes) == 1
    first = quotes[0]
    assert {
        "ticker",
        "group",
        "last",
        "change",
        "change_pct",
        "day_low",
        "day_high",
        "sparkline",
    } <= set(first)
    assert len(first["sparkline"]) == 20

    store = ResearchFeatureStore(tmp_path)
    assert store.load_drawings(symbol="US100.cash")["drawings"] == []
    saved = store.save_drawings(
        symbol="US100.cash",
        drawings=[{"name": "qrlRect", "points": [{"timestamp": 1, "value": 21000.0}]}],
    )
    assert saved["count"] == 1
    loaded = store.load_drawings(symbol="us100.cash")
    assert len(loaded["drawings"]) == 1
    assert loaded["drawings"][0]["name"] == "qrlRect"

    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(
            f"{base}/api/watchlist/quotes?symbols=US100.cash,BTCUSDT", timeout=5
        ) as resp:
            wl_data = json.loads(resp.read().decode("utf-8"))
            assert len(wl_data["quotes"]) == 2

        body = json.dumps(
            {
                "symbol": "US100.cash",
                "drawings": [
                    {"name": "straightLine", "points": [{"timestamp": 10, "value": 21050.5}]}
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/drawings",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["count"] == 1

        with urllib.request.urlopen(f"{base}/api/drawings?symbol=US100.cash", timeout=5) as resp:
            dr_data = json.loads(resp.read().decode("utf-8"))
            assert len(dr_data["drawings"]) == 1
            assert dr_data["drawings"][0]["name"] == "straightLine"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_qrl_script_engine_plain_english_safety_and_routes(tmp_path: Path) -> None:
    """Verify QRL script engine executes plain rules, blocks unsafe AST, and persists scripts."""
    bars = _bars(120)
    plain_code = (
        "fast = ema(close, 5)\n"
        "slow = ema(close, 15)\n"
        "plot('Fast', fast, pane='main', color='#26a69a')\n"
        "risk(pct=1.0, stop_atr=1.5, rr=2.0)\n"
        "buy when fast crosses above slow\n"
        "sell when fast crosses below slow\n"
    )
    res = run_qrl_script(bars, plain_code)
    assert res["causal_passed"] is True
    assert len(res["plots"]) == 1
    assert len(res["equity_curve"]) >= len(bars)

    with pytest.raises(InvariantViolationError):
        run_qrl_script(bars, "import os\nbuy_when = close > 0")
    with pytest.raises(InvariantViolationError):
        run_qrl_script(bars, "x = lag(close, -1)")

    store = ResearchFeatureStore(tmp_path)
    store.save_script(name="My Cross", code=plain_code)
    saved = store.list_scripts()
    assert len(saved) == 1
    assert saved[0]["name"] == "My Cross"

    state = StudioState(repo_root=tmp_path)
    state.active_candles = bars
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/api/scripts", timeout=5) as resp:
            listing = json.loads(resp.read().decode("utf-8"))
            assert len(listing["templates"]) >= 4

        save_req = urllib.request.Request(
            f"{base}/api/scripts/save",
            data=json.dumps({"name": "API Script", "code": plain_code}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(save_req, timeout=5) as resp:
            assert resp.status == 201

        run_req = urllib.request.Request(
            f"{base}/api/scripts/run",
            data=json.dumps({"code": plain_code}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(run_req, timeout=5) as resp:
            run_data = json.loads(resp.read().decode("utf-8"))
            assert run_data["causal_passed"] is True
            assert len(run_data["plots"]) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_subminute_candles_and_causal_resampling(tmp_path: Path) -> None:
    """Verify S1/S5/S15/S30 demo bars have exact monotonic spacing and resample cleanly."""
    expected_steps = {"S1": 1, "S5": 5, "S15": 15, "S30": 30}
    for tf, step in expected_steps.items():
        feed = load_studio_candles(
            tmp_path, source="demo", symbol="US100.cash", timeframe=tf, limit=25
        )
        bars = feed["candles"]
        assert len(bars) == 25
        deltas = [int(bars[i]["time"]) - int(bars[i - 1]["time"]) for i in range(1, len(bars))]
        assert all(d == step for d in deltas)
        assert ":" in bars[-1]["label"] and bars[-1]["label"].count(":") == 2

    s1 = load_studio_candles(tmp_path, source="demo", symbol="BTCUSDT", timeframe="S1", limit=30)[
        "candles"
    ]
    s5 = _resample_candles(s1, 5)
    assert len(s5) == 6
    assert int(s5[1]["time"]) - int(s5[0]["time"]) == 5
    assert s5[0]["high"] == max(b["high"] for b in s1[:5])
    assert s5[0]["low"] == min(b["low"] for b in s1[:5])


def test_copy_trader_tiers_risk_guards_and_api(tmp_path: Path) -> None:
    """Verify Copy Trader symbol mapping, sizing, risk guards, anti-hedge, and live lock."""
    mgr = CopyTraderManager()
    accounts = mgr.list_accounts()
    assert len(accounts) == 3

    # Trigger fan-out in paper_sim
    rec = mgr.fanout_order(
        symbol="NQ=F",
        side="long",
        qty=2.0,
        entry_price=21000.0,
        stop_price=20950.0,
        target_price=21100.0,
        include_leader=True,
    )
    assert rec["live_broker_locked"] is True
    assert rec["filled_count"] == 3
    by_id = {r["account_id"]: r for r in rec["results"]}
    assert by_id["follower_lucid_50k"]["symbol"] == "MNQ=F"
    assert by_id["follower_lucid_50k"]["qty"] == 1.0  # 2.0 * 0.5x
    assert by_id["follower_mt5_25k"]["qty"] == 2.0  # fixed 2

    # Anti-hedge blocks opposite side while long is open
    hedge = mgr.fanout_order(symbol="NQ=F", side="short", qty=1.0, entry_price=21000.0)
    assert hedge["filled_count"] == 0
    assert all(r["reason"] == "ANTI_HEDGE" for r in hedge["results"])

    # Live mode is refused
    with pytest.raises(InvariantViolationError):
        mgr.fanout_order(symbol="NQ=F", side="long", qty=1.0, entry_price=21000.0, mode="live")

    mgr.flatten_all(price=21000.0, symbol="NQ=F")
    mgr.upsert_account(
        {
            "account_id": "locked_dl",
            "label": "Hit Daily Loss",
            "tier_name": "25k",
            "daily_pnl_usd": -600.0,
            "daily_loss_limit_usd": 500.0,
        }
    )
    mgr.upsert_account(
        {
            "account_id": "locked_pt",
            "label": "Hit Target",
            "tier_name": "25k",
            "daily_pnl_usd": 2000.0,
            "profit_target_lock_usd": 1500.0,
        }
    )
    rec2 = mgr.fanout_order(symbol="NQ=F", side="long", qty=1.0, entry_price=21000.0)
    by_id2 = {r["account_id"]: r for r in rec2["results"]}
    assert by_id2["locked_dl"]["reason"] == "DAILY_LOSS_LIMIT"
    assert by_id2["locked_pt"]["reason"] == "PROFIT_TARGET_LOCK"


def test_disk_browser_file_manager_and_secret_protection(tmp_path: Path) -> None:
    """Verify Linux disk summary, mkdir/write/upload/download, and secret/lockfile refusal."""
    summary = get_linux_disk_summary(tmp_path)
    assert len(summary["mounts"]) >= 1

    created = create_workspace_folder(tmp_path, "logs/studio/notes/sub")
    assert created["created"] is True
    written = write_workspace_file(tmp_path, "logs/studio/notes/sub/plan.md", "# Hello Triton")
    assert written["size_bytes"] > 0

    listing = list_disk_directory(tmp_path, "logs/studio/notes/sub")
    assert listing["entries"][0]["name"] == "plan.md"

    preview = preview_disk_file(tmp_path, "logs/studio/notes/sub/plan.md")
    assert "# Hello Triton" in preview["content"]

    b64 = base64.b64encode(b"time,open,high,low,close\n1,10,11,9,10.5\n").decode("ascii")
    uploaded = upload_workspace_file(tmp_path, "logs/studio/notes", "sample.csv", b64)
    assert uploaded["rel_path"] == "logs/studio/notes/sample.csv"

    fname, raw = read_workspace_download(tmp_path, "logs/studio/notes/sample.csv")
    assert fname == "sample.csv"
    assert b"10.5" in raw

    # Secret, lockfile, .git, and traversal refusals
    (tmp_path / ".env").write_text("SECRET=abc", encoding="utf-8")
    with pytest.raises(InvariantViolationError):
        preview_disk_file(tmp_path, ".env")
    with pytest.raises(InvariantViolationError):
        read_workspace_download(tmp_path, ".env")
    with pytest.raises(InvariantViolationError):
        write_workspace_file(tmp_path, "uv.lock", "bad")
    with pytest.raises(InvariantViolationError):
        write_workspace_file(tmp_path, ".git/config", "bad")
    with pytest.raises(InvariantViolationError):
        write_workspace_file(tmp_path, "../escape.txt", "bad")
