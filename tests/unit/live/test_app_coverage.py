"""Unit tests for the live CLI: paper, status, halt, resume and product-gate commands.

The paper command writes its artifacts before it prints the verdicts. The verdicts are serialized
with ``dataclasses.asdict``, because ``Verdict`` is a slots dataclass without ``__dict__``.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

from live import app
from live.contract.event_log import EventLog

QUOTES = (
    "symbol,bid_ticks,ask_ticks,time_ns\n"
    "US100,100,101,1000000000\n"
    "US100,100,101,2000000000\n"
    "US100,100,101,3000000000\n"
)
INTENTS: list[dict[str, object]] = [
    {
        "at_ns": 2_000_000_000,
        "client_order_id": "A1",
        "symbol": "US100",
        "side": "buy",
        "kind": "market",
        "lots": 1,
    },
    {
        "at_ns": 2_000_000_000,
        "client_order_id": "BAD",
        "symbol": "US100",
        "side": "buy",
        "kind": "market",
        "lots": 0,
    },
    {
        "at_ns": 999,
        "client_order_id": "NEVER",
        "symbol": "US100",
        "side": "sell",
        "kind": "market",
        "lots": 1,
    },
]


def _paper_argv(
    tmp_path: Path,
    *,
    quotes: str = QUOTES,
    intents: list[dict[str, object]] | None = None,
    max_refusals: int = 1,
) -> tuple[list[str], Path]:
    """Write the quote and intent inputs and return the paper argv and output directory."""
    quote_path = tmp_path / "quotes.csv"
    quote_path.write_text(quotes, encoding="utf-8")
    intent_path = tmp_path / "intents.json"
    intent_path.write_text(json.dumps(INTENTS if intents is None else intents), encoding="utf-8")
    out = tmp_path / "run"
    argv = [
        "paper",
        "--quotes",
        str(quote_path),
        "--intents",
        str(intent_path),
        "--out",
        str(out),
        "--start-equity-cents",
        "10000",
        "--daily-loss-limit-cents",
        "500",
        "--max-lots",
        "5",
        "--max-quote-age-ns",
        "1000000000",
        "--max-clock-skew-ns",
        "1000",
        "--max-heartbeat-gap-ns",
        "1000000000",
        "--max-orders-per-minute",
        "10",
        "--max-refusals",
        str(max_refusals),
        "--max-mean-quote-lag-ns",
        "1000000000",
    ]
    return argv, out


def test_paper_session_passes_and_writes_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unclassified app intents are refused while paper artifacts are still written."""
    argv, out = _paper_argv(tmp_path, max_refusals=2)
    assert app.main(argv) == 0
    verdicts = json.loads(capsys.readouterr().out)
    assert [(v["name"], v["status"]) for v in verdicts] == [
        ("refusals_bounded", "pass"),
        ("quote_lag_bounded", "pass"),
    ]
    records = EventLog(out / "events.jsonl").records
    refused = [record for record in records if record.kind == "refused"]
    assert len(refused) == 2
    assert all(record.payload["reason"] == "dispatch_action_unclassified" for record in refused)
    metrics = (out / "metrics.prom").read_text(encoding="utf-8")
    assert "qrl_orders_sent_total 0.0" in metrics
    assert "qrl_orders_refused_total 2.0" in metrics


def test_paper_session_exits_two_when_refusals_exceed_bound(tmp_path: Path) -> None:
    """A refusal count above the configured bound exits with status 2."""
    argv, _ = _paper_argv(tmp_path, max_refusals=0)
    assert app.main(argv) == 2


def test_paper_session_without_quotes_reports_no_data_and_exits_two(tmp_path: Path) -> None:
    """With no quotes there is no lag measurement, so the objective reports no_data and fails."""
    argv, _ = _paper_argv(tmp_path, quotes="symbol,bid_ticks,ask_ticks,time_ns\n")
    assert app.main(argv) == 2


def test_status_verifies_a_good_log_and_counts_kinds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A verified log exits 0 and reports its record count and per-kind totals."""
    path = tmp_path / "events.jsonl"
    log = EventLog(path)
    log.append("intent", {"a": 1})
    log.append("fill", {"b": 2})
    log.append("intent", {"c": 3})
    assert app.main(["status", "--log", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {"kinds": {"fill": 1, "intent": 2}, "records": 3, "verified": True}


def test_status_reports_a_corrupt_log_and_exits_three(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A log that fails verification exits 3 and says why."""
    path = tmp_path / "events.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    assert app.main(["status", "--log", str(path)]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report == {"reason": "record 0 is not JSON", "verified": False}


def test_halt_raises_the_halt_file_with_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The halt command writes the halt file and prints the reason."""
    halt_file = tmp_path / "ops" / "HALT"
    assert app.main(["halt", "--halt-file", str(halt_file), "--reason", "drill"]) == 0
    assert halt_file.read_text(encoding="utf-8") == "drill\n"
    assert json.loads(capsys.readouterr().out) == {"halted": True, "reason": "drill"}


def test_resume_clears_the_halt_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The resume command removes the halt file and reports it cleared."""
    halt_file = tmp_path / "HALT"
    halt_file.write_text("drill\n", encoding="utf-8")
    assert app.main(["resume", "--halt-file", str(halt_file)]) == 0
    assert not halt_file.exists()
    assert json.loads(capsys.readouterr().out) == {"halted": False}


def _populate_repo(root: Path) -> None:
    """Create every runbook and source artifact the product gate requires under ``root``."""
    for name in app.REQUIRED_RUNBOOKS:
        target = root / "docs" / "operations" / "runbooks" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("runbook\n", encoding="utf-8")
    for required in (
        "live/contract/runtime.py",
        "live/contract/risk_gate.py",
        "live/contract/reconcile.py",
        "live/control_plane/migrations/0001_init.sql",
        "live/operability/slo.py",
    ):
        target = root / required
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")


def test_product_gate_lists_every_missing_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With nothing present the gate exits 4 and names all eleven missing artifacts."""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(app, "REPO", empty)
    assert app.main(["product-gate"]) == 4
    report = json.loads(capsys.readouterr().out)
    assert report["ready"] is False
    assert len(report["missing"]) == len(app.REQUIRED_RUNBOOKS) + 5
    assert "runbook:emergency_halt.md" in report["missing"]
    assert "live/operability/slo.py" in report["missing"]


def test_product_gate_is_ready_when_all_artifacts_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With every artifact present the gate exits 0 with no missing entries."""
    _populate_repo(tmp_path)
    monkeypatch.setattr(app, "REPO", tmp_path)
    assert app.main(["product-gate"]) == 0
    assert json.loads(capsys.readouterr().out) == {"missing": [], "ready": True}


def test_parser_defaults_tick_size_to_one() -> None:
    """The paper command defaults the tick size to one tick when none is given."""
    args = app.build_parser().parse_args(
        [
            "paper",
            "--quotes",
            "q",
            "--intents",
            "i",
            "--out",
            "o",
            "--start-equity-cents",
            "1",
            "--daily-loss-limit-cents",
            "1",
            "--max-lots",
            "1",
            "--max-quote-age-ns",
            "1",
            "--max-clock-skew-ns",
            "1",
            "--max-heartbeat-gap-ns",
            "1",
            "--max-orders-per-minute",
            "1",
            "--max-refusals",
            "0",
            "--max-mean-quote-lag-ns",
            "0",
        ]
    )
    assert args.tick_size_ticks == 1
    assert args.command == "paper"


def test_parser_requires_a_command() -> None:
    """Running with no command is a usage error."""
    with pytest.raises(SystemExit):
        app.main([])


def test_module_entry_point_exits_with_the_command_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running the module as a script exits with the status of the command it ran."""
    log = tmp_path / "events.jsonl"
    EventLog(log).append("intent", {"a": 1})
    monkeypatch.setattr(sys, "argv", ["qrl-live", "status", "--log", str(log)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(app.__file__)), run_name="__main__")
    assert exit_info.value.code == 0


def test_watchdog_cli_subprocess_allows_healthy_and_refuses_faults(tmp_path: Path) -> None:
    """Separate-process watchdog CLI allows healthy evidence and fails closed on faults."""
    import subprocess

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "heartbeat_max_age_seconds": 5.0,
                "market_data_max_age_seconds": 5.0,
                "oms_max_age_seconds": 5.0,
            }
        ),
        encoding="utf-8",
    )

    healthy_path = tmp_path / "healthy.json"
    healthy_path.write_text(
        json.dumps(
            {
                "evaluated_at": "2026-12-25T15:00:10+00:00",
                "heartbeat": {
                    "source_id": "broker-hb",
                    "value": True,
                    "observed_at": "2026-12-25T15:00:08+00:00",
                },
                "market_data": {
                    "source_id": "md-feed",
                    "value": True,
                    "observed_at": "2026-12-25T15:00:09+00:00",
                },
                "oms_ready": {
                    "source_id": "oms",
                    "value": True,
                    "observed_at": "2026-12-25T15:00:09+00:00",
                },
                "hard_latch_active": False,
                "drift_status": "healthy",
            }
        ),
        encoding="utf-8",
    )
    ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "live.app",
            "watchdog",
            "--policy",
            str(policy_path),
            "--snapshot",
            str(healthy_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0
    ok_payload = json.loads(ok.stdout)
    assert ok_payload["entry_dispatch_allowed"] is True
    assert ok_payload["reasons"] == []

    # Fault injection: stale heartbeat + hard latch + drift warmup must refuse with exit 2.
    fault_path = tmp_path / "fault.json"
    fault_path.write_text(
        json.dumps(
            {
                "evaluated_at": "2026-12-25T15:00:30+00:00",
                "heartbeat": {
                    "source_id": "broker-hb",
                    "value": True,
                    "observed_at": "2026-12-25T15:00:00+00:00",
                },
                "market_data": {
                    "source_id": "md-feed",
                    "value": True,
                    "observed_at": "2026-12-25T15:00:29+00:00",
                },
                "oms_ready": {
                    "source_id": "oms",
                    "value": True,
                    "observed_at": "2026-12-25T15:00:29+00:00",
                },
                "hard_latch_active": True,
                "drift_status": "warmup",
            }
        ),
        encoding="utf-8",
    )
    refused = subprocess.run(
        [
            sys.executable,
            "-m",
            "live.app",
            "watchdog",
            "--policy",
            str(policy_path),
            "--snapshot",
            str(fault_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2
    refused_payload = json.loads(refused.stdout)
    assert refused_payload["entry_dispatch_allowed"] is False
    assert refused_payload["reasons"]

    # Missing/malformed snapshot fails closed with exit 2 and invalid_watchdog_input.
    missing = subprocess.run(
        [
            sys.executable,
            "-m",
            "live.app",
            "watchdog",
            "--policy",
            str(policy_path),
            "--snapshot",
            str(tmp_path / "does_not_exist.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode == 2
    missing_payload = json.loads(missing.stdout)
    assert missing_payload["entry_dispatch_allowed"] is False
    assert missing_payload["reasons"] == ["invalid_watchdog_input"]
