from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from qrl.studio import StudioState, serve_studio


def _get(url: str, *, headers: dict[str, str] | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8")


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_studio_end_to_end_apis_and_auth_guards(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "sample.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "config" / "base").mkdir(parents=True)
    (tmp_path / "config" / "base" / "default.yaml").write_text("mode: test\n", encoding="utf-8")

    token = "studio-secret-token"
    state = StudioState(repo_root=tmp_path, bearer_token=token)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    auth = {"Authorization": f"Bearer {token}"}
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"

        # Public shell & health probes
        code, html = _get(f"{base}/")
        assert code == 200 and "QRL Studio" in html
        assert _get(f"{base}/healthz")[0] == 200
        assert _get(f"{base}/readyz")[0] == 200
        assert _get(f"{base}/metrics")[0] == 401
        assert _get(f"{base}/metrics", headers=auth)[0] == 200

        # Auth enforced on /api/*
        assert _get(f"{base}/api/overview")[0] == 401
        code, body = _get(f"{base}/api/overview", headers=auth)
        assert code == 200 and "python_version" in json.loads(body)

        # File browser allows data/ and blocks path traversal
        code, body = _get(f"{base}/api/files?root=data", headers=auth)
        assert code == 200 and "data/sample.csv" in json.loads(body)["entries"]
        assert _get(f"{base}/api/files?root=../etc", headers=auth)[0] == 400

        # Config viewer
        code, cfg = _get(f"{base}/api/config?name=default", headers=auth)
        assert code == 200 and "mode: test" in cfg

        # Multi-vendor bar reconciliation
        code, rec = _post_json(
            f"{base}/api/reconcile/bars",
            {
                "primary_source": "mt5",
                "reference_source": "databento",
                "primary_bars": [
                    {
                        "ts": "2025-01-02T14:30:00Z",
                        "open": 100,
                        "high": 102,
                        "low": 99,
                        "close": 101,
                    }
                ],
                "reference_bars": [
                    {
                        "ts": "2025-01-02T14:30:00Z",
                        "open": 100,
                        "high": 102,
                        "low": 99,
                        "close": 101,
                    }
                ],
            },
            headers=auth,
        )
        assert code == 200 and rec["passed"] is True

        # Purged walk-forward HPO + locked-OOS rejection
        code, hpo = _post_json(
            f"{base}/api/hpo/run",
            {
                "n_trials": 5,
                "seed": 7,
                "period_role": "development_validation",
                "param_space": [{"name": "lr", "kind": "float", "low": 1e-4, "high": 1e-2}],
            },
            headers=auth,
        )
        assert code == 200 and hpo["n_trials"] == 5 and len(hpo["provenance_sha256"]) == 64

        code, err = _post_json(
            f"{base}/api/hpo/run",
            {
                "n_trials": 3,
                "period_role": "locked_oos_report_2026",
                "param_space": [{"name": "lr", "kind": "float", "low": 1e-4, "high": 1e-2}],
            },
            headers=auth,
        )
        assert code == 400 and err["error"] == "request failed"

        # Portfolio allocator + cross-margin
        code, port = _post_json(
            f"{base}/api/portfolio/evaluate",
            {
                "equity_usd": 100_000,
                "profiles": [
                    {"strategy_id": "a", "symbol": "US100", "annualized_vol": 0.2},
                    {"strategy_id": "b", "symbol": "US500", "annualized_vol": 0.1},
                ],
                "positions": [
                    {
                        "symbol": "NQ",
                        "notional_usd": 100_000,
                        "initial_margin_rate": 0.05,
                        "maintenance_margin_rate": 0.04,
                    }
                ],
            },
            headers=auth,
        )
        assert code == 200 and port["cross_margin"]["liquidation_triggered"] is False

        # Execution slicer
        code, sched = _post_json(
            f"{base}/api/execution/schedule",
            {"algo": "vwap", "total_qty": 100, "volume_profile": [1, 3, 1]},
            headers=auth,
        )
        assert code == 200 and sum(s["quantity"] for s in sched["slices"]) == pytest.approx(100.0)

        # Drift & kill-switch + dry-run alert
        code, drift = _post_json(
            f"{base}/api/drift/assess",
            {
                "baseline_returns": [0.001, 0.002, 0.0015, 0.0005, 0.0025],
                "live_returns": [-0.03, -0.04, -0.02, -0.03, -0.05],
                "live_slippage": [5.0, 6.0],
            },
            headers=auth,
        )
        assert code == 200 and drift["kill_switch_triggered"] is True

        code, alert = _post_json(
            f"{base}/api/alerts/dry-run",
            {"title": "Test", "message": "Hello", "severity": "warning", "provider": "slack"},
            headers=auth,
        )
        assert code == 200 and alert["delivered"] is True

        # Control plane + traces + allow-list job refusal
        assert _post_json(f"{base}/api/control/pause", {}, headers=auth)[1]["paused"] is True
        assert _post_json(f"{base}/api/control/flatten", {}, headers=auth)[1]["flattened"] is True
        assert _post_json(f"{base}/api/control/resume", {}, headers=auth)[1]["paused"] is False
        assert _get(f"{base}/api/traces", headers=auth)[0] == 200
        assert _post_json(f"{base}/api/jobs", {"kind": "rm_rf_evil"}, headers=auth)[0] == 400
    finally:
        server.shutdown()
        server.server_close()
