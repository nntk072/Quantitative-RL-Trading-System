from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from experiments.runs import attempt_reverification as reverification

FINGERPRINT = "f" * 64


def _run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "runs" / "attempts" / "variant__seed42" / "attempt1").mkdir(parents=True)
    record = {
        "timesteps": 2000000,
        "fingerprint": FINGERPRINT,
        "jobs": [
            {
                "key": "variant__seed42",
                "status": "failed",
                "exit_code": 0,
                "attempts": 1,
                "failure_reason": "missing valid training record/checkpoint at requested 2000000 steps",
            }
        ],
    }
    (run / "experiment_run.json").write_text(json.dumps(record), encoding="utf-8")
    return run


def test_reverify_passes_the_run_identity_and_keeps_the_original_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_dir(tmp_path)
    before = (run / "experiment_run.json").read_bytes()
    calls: list[tuple[Any, ...]] = []

    def fake_verify(*args: Any, **kwargs: Any) -> tuple[bool, str]:
        calls.append((args, kwargs))
        return True, ""

    monkeypatch.setattr(reverification, "verify_run_artifacts", fake_verify)
    record = reverification.reverify_attempt(run, "variant__seed42")
    assert calls == [
        (
            (
                run / "runs" / "attempts" / "variant__seed42" / "attempt1",
                "variant__seed42",
                2000000,
            ),
            {"expected_fingerprint": FINGERPRINT, "expected_attempt": 1},
        )
    ]
    assert record["admitted"] is True
    assert record["reason"] == ""
    assert record["original"]["status"] == "failed"
    assert record["original"]["record_sha256"] == hashlib.sha256(before).hexdigest()
    assert record["validator"]["sha256"]
    path = reverification.write_reverification(run, record)
    assert path == run / "reports" / "attempt_reverifications" / "variant__seed42__attempt1.json"
    assert json.loads(path.read_text(encoding="utf-8"))["admitted"] is True
    assert (run / "experiment_run.json").read_bytes() == before


def test_refused_verdict_is_recorded_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_dir(tmp_path)
    reason = "missing valid training record/checkpoint at requested 2000000 steps"
    monkeypatch.setattr(reverification, "verify_run_artifacts", lambda *a, **k: (False, reason))
    record = reverification.reverify_attempt(run, "variant__seed42")
    assert record["admitted"] is False
    assert record["reason"] == reason


def test_a_reverification_is_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_dir(tmp_path)
    monkeypatch.setattr(reverification, "verify_run_artifacts", lambda *a, **k: (True, ""))
    record = reverification.reverify_attempt(run, "variant__seed42")
    path = reverification.write_reverification(run, record)
    first = path.read_bytes()
    with pytest.raises(FileExistsError):
        reverification.write_reverification(run, record)
    assert path.read_bytes() == first


def test_unknown_job_key_is_refused(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    with pytest.raises(KeyError, match="no job 'other__seed1'"):
        reverification.reverify_attempt(run, "other__seed1")
