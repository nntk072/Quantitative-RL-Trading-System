"""Manager admission: CPU non-overlap, RAM headroom with reservations, and oversize rejection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from compute.slurm import worker_dispatch as worker_dispatch

_GiB = 1024**3
_HEADROOM = 64 * _GiB


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"request_id": "r", "cpu_ids": [2, 4], "argv": ["python"]}
    payload.update(overrides)
    return payload


def _verdict(
    payload: dict[str, Any],
    *,
    running_cpus: frozenset[int] = frozenset(),
    reserved: int = 0,
    limit: int | None = 512 * _GiB,
    current: int | None = 0,
) -> tuple[str, str]:
    result = worker_dispatch._admission_verdict(
        payload,
        running_cpus=running_cpus,
        reserved_memory_bytes=reserved,
        memory_limit_bytes=limit,
        memory_current_bytes=current,
        headroom_bytes=_HEADROOM,
    )
    return result.action, result.reason


def test_request_without_memory_budget_is_admitted_even_when_memory_is_unmeasured() -> None:
    assert _verdict(_payload(), limit=None, current=None)[0] == "admit"


def test_cpu_overlap_with_a_running_worker_defers_the_request() -> None:
    assert _verdict(_payload(cpu_ids=[4, 5]), running_cpus=frozenset({4}))[0] == "defer"


def test_disjoint_cpus_do_not_block_admission() -> None:
    assert _verdict(_payload(cpu_ids=[6]), running_cpus=frozenset({4}))[0] == "admit"


@pytest.mark.parametrize("cpu_ids", [None, "0", ["a"], [1.5]])
def test_malformed_cpu_ids_are_rejected(cpu_ids: object) -> None:
    payload = _payload(cpu_ids=cpu_ids)
    if cpu_ids is None:
        del payload["cpu_ids"]
    assert _verdict(payload)[0] == "reject"


@pytest.mark.parametrize("memory", [0, -1, True, "4G", 2.5])
def test_invalid_memory_budget_is_rejected(memory: object) -> None:
    assert _verdict(_payload(memory_bytes=memory))[0] == "reject"


def test_memory_budget_with_unmeasured_limit_or_usage_is_rejected() -> None:
    assert _verdict(_payload(memory_bytes=_GiB), limit=None)[0] == "reject"
    assert _verdict(_payload(memory_bytes=_GiB), current=None)[0] == "reject"


def test_budget_above_limit_minus_headroom_can_never_run() -> None:
    action, reason = _verdict(_payload(memory_bytes=500 * _GiB), limit=512 * _GiB)
    assert action == "reject"
    assert "exceeds usable limit" in reason


def test_budget_that_fits_only_after_running_workers_release_is_deferred() -> None:
    # 512 GiB limit, 64 GiB headroom, 300 GiB in use, 100 GiB reserved by a running child.
    action, _ = _verdict(
        _payload(memory_bytes=100 * _GiB),
        limit=512 * _GiB,
        current=300 * _GiB,
        reserved=100 * _GiB,
    )
    assert action == "defer"


def test_budget_within_remaining_headroom_is_admitted() -> None:
    action, _ = _verdict(
        _payload(memory_bytes=40 * _GiB),
        limit=512 * _GiB,
        current=300 * _GiB,
        reserved=100 * _GiB,
    )
    assert action == "admit"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, None), ("", None), ("   ", None), ("1024", 1024), (" 4096 ", 4096)],
)
def test_memory_request_env_is_optional_and_parsed(raw: str | None, expected: int | None) -> None:
    assert worker_dispatch._parse_memory_request(raw) == expected


@pytest.mark.parametrize("raw", ["0", "-5", "4G", "1.5"])
def test_memory_request_env_must_be_a_positive_integer(raw: str) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        worker_dispatch._parse_memory_request(raw)


def _manager_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path, Path]:
    queue = tmp_path / "queue"
    node = "gpuarm1"
    done_marker = tmp_path / "allocation.done"
    done_marker.touch()
    monkeypatch.setenv("SLURM_JOB_ID", "2001")
    monkeypatch.setenv("EXPERIMENT_RUN_WORKER_QUEUE", str(queue))
    monkeypatch.setenv("SLURMD_NODENAME", node)
    monkeypatch.setenv("EXPERIMENT_RUN_OUT_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("EXPERIMENT_RUN_ALLOCATION_DONE_MARKER", str(done_marker))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {2, 4, 6})
    monkeypatch.setattr(
        worker_dispatch, "available_resources", lambda: {"memory_limit_bytes": 1024}
    )
    monkeypatch.setattr(worker_dispatch, "gpu_memory_inventory", lambda: [])
    pending, _claimed, results, _ready = worker_dispatch._paths(queue, node)
    pending.mkdir(parents=True)
    return pending, results, done_marker


def _request(request_id: str, **overrides: Any) -> dict[str, Any]:
    request: dict[str, Any] = {
        "request_id": request_id,
        "node": "gpuarm1",
        "cpu_ids": [2],
        "gpu_count": 0,
        "gpu_id": 0,
        "argv": ["python", "worker.py"],
        "env": {},
        "cwd": "/",
        "stdout_path": "",
    }
    request.update(overrides)
    return request


def test_manager_refuses_oversized_memory_request_without_launching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending, results, _done = _manager_env(monkeypatch, tmp_path)
    (pending / "big.json").write_text(
        json.dumps(_request("big", memory_bytes=10 * _GiB)), encoding="utf-8"
    )
    monkeypatch.setattr(worker_dispatch, "_memory_usage", lambda: (2 * _GiB, 0))
    monkeypatch.setattr(
        worker_dispatch, "_launch", lambda *_a: pytest.fail("oversized request was launched")
    )

    assert worker_dispatch._manager() == 0

    assert json.loads((results / "big.json").read_text(encoding="utf-8")) == {"returncode": 127}


def test_manager_holds_a_cpu_overlapping_request_until_the_running_worker_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending, results, _done = _manager_env(monkeypatch, tmp_path)
    (pending / "first.json").write_text(json.dumps(_request("first")), encoding="utf-8")
    (pending / "second.json").write_text(json.dumps(_request("second")), encoding="utf-8")
    launched: list[str] = []

    def launch(payload: dict[str, Any], _results: Path) -> SimpleNamespace:
        launched.append(payload["request_id"])
        if payload["request_id"] == "second":
            # The first worker must have been reaped before the overlapping one starts.
            assert (results / "first.json").is_file()
        return SimpleNamespace(pid=1, poll=lambda: 0)

    monkeypatch.setattr(worker_dispatch, "_launch", launch)
    monkeypatch.setattr(worker_dispatch.time, "sleep", lambda _s: None)

    assert worker_dispatch._manager() == 0

    assert launched == ["first", "second"]
    assert json.loads((results / "second.json").read_text(encoding="utf-8")) == {"returncode": 0}


def test_manager_admits_budgeted_request_when_the_inventory_has_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending, results, _done = _manager_env(monkeypatch, tmp_path)
    (pending / "fits.json").write_text(
        json.dumps(_request("fits", memory_bytes=_GiB)), encoding="utf-8"
    )
    monkeypatch.setattr(worker_dispatch, "_memory_usage", lambda: (512 * _GiB, 0))
    monkeypatch.setattr(
        worker_dispatch, "_launch", lambda *_a: SimpleNamespace(pid=1, poll=lambda: 7)
    )

    assert worker_dispatch._manager() == 0

    assert json.loads((results / "fits.json").read_text(encoding="utf-8")) == {"returncode": 7}


@pytest.mark.parametrize(
    ("env_value", "expected_memory"),
    [(None, None), ("2147483648", 2147483648)],
)
def test_shim_exports_the_optional_memory_budget_into_its_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_value: str | None,
    expected_memory: int | None,
) -> None:
    queue = tmp_path / "queue"
    node = "gpuarm1"
    monkeypatch.setenv("SLURM_JOB_ID", "3001")
    monkeypatch.setenv("EXPERIMENT_RUN_WORKER_QUEUE", str(queue))
    if env_value is None:
        monkeypatch.delenv(worker_dispatch._MEMORY_REQUEST_ENV, raising=False)
    else:
        monkeypatch.setenv(worker_dispatch._MEMORY_REQUEST_ENV, env_value)
    pending, _claimed, results, ready = worker_dispatch._paths(queue, node)
    ready.parent.mkdir(parents=True)
    ready.write_text("{}", encoding="utf-8")
    results.mkdir(parents=True)
    request_id = "0" * 32
    (results / f"{request_id}.json").write_text('{"returncode": 0}', encoding="utf-8")
    monkeypatch.setattr(worker_dispatch.uuid, "uuid4", lambda: SimpleNamespace(hex=request_id))
    monkeypatch.setattr(worker_dispatch.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        worker_dispatch.sys,
        "argv",
        [
            "worker_dispatch.py",
            "--cpus-per-task=2",
            "--cpu-bind=mask_cpu:0x3",
            "--nodes=1",
            "--ntasks=1",
            f"--nodelist={node}",
            "--chdir",
            str(tmp_path),
            "python",
            "run.py",
        ],
    )

    assert worker_dispatch._request() == 0

    request = json.loads((pending / f"{request_id}.json").read_text(encoding="utf-8"))
    if expected_memory is None:
        assert "memory_bytes" not in request
    else:
        assert request["memory_bytes"] == expected_memory
