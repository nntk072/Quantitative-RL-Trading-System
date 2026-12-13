"""Tests for the ``qrl doctor`` environment check."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest
from omegaconf import OmegaConf
from qrl import doctor
from qrl.doctor import CheckResult

EXPECTED_CHECKS = {
    "configuration",
    "python version",
    "venv architecture",
    "package numpy",
    "package pandas",
    "package torch",
    "package MetaTrader5",
    "torch cuda",
    "data.raw_dir",
    "data.cache_dir",
    "slurm tools",
}


def _required_failure(*_args: object) -> CheckResult:
    return CheckResult("python version", "fail", "forced failure", required=True)


def test_package_stub_without_spec_is_reported_as_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = ModuleType("MetaTrader5")
    monkeypatch.setitem(sys.modules, "MetaTrader5", stub)

    results = {result.name: result for result in doctor._check_packages()}

    assert results["package MetaTrader5"].status == "ok"


def test_json_run_lists_the_expected_checks(capsys: pytest.CaptureFixture[str]) -> None:
    exit_status = doctor.main(["--json"])

    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    names = {item["name"] for item in payload}
    assert names >= EXPECTED_CHECKS
    assert {item["status"] for item in payload} <= {"ok", "warn", "fail"}
    required_failed = any(item["required"] and item["status"] == "fail" for item in payload)
    assert exit_status == (1 if required_failed else 0)


def test_required_check_failure_exits_with_status_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_check_python_version", _required_failure)

    assert doctor.main([]) == 1


def test_warnings_alone_do_not_fail_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda: [
            CheckResult("configuration", "ok", "loads", required=True),
            CheckResult("python version", "ok", "new enough", required=True),
            CheckResult("slurm tools", "warn", "not on PATH"),
        ],
    )

    assert doctor.main([]) == 0


def test_failing_configuration_load_is_a_required_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import configuration

    def broken_load(*_args: object, **_kwargs: object) -> None:
        raise ValueError("bad override in default.yaml")

    monkeypatch.setattr(configuration, "load_config", broken_load)

    result = doctor._check_configuration()

    assert result.status == "fail"
    assert result.required
    assert "bad override" in result.detail
    assert doctor.main([]) == 1


def test_plain_table_prints_one_line_per_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = [
        CheckResult("configuration", "ok", "loads", required=True),
        CheckResult("slurm tools", "warn", "not on PATH: sinfo"),
    ]
    monkeypatch.setattr(doctor, "run_checks", lambda: results)

    assert doctor.main([]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["status", "check", "detail"]
    assert len(lines) == 1 + len(results)
    assert lines[1].split()[:2] == ["ok", "configuration"]
    assert lines[2].split()[:2] == ["warn", "slurm"]
    assert lines[2].endswith("not on PATH: sinfo")


@pytest.mark.parametrize(
    ("machine", "venv_name", "status"),
    [
        ("x86_64", ".venv-x86", "ok"),
        ("aarch64", ".venv-arm", "ok"),
        ("arm64", ".venv-arm", "ok"),
        ("aarch64", ".venv-x86", "warn"),
        ("x86_64", ".venv-arm", "warn"),
        ("x86_64", ".venv", "ok"),
        ("x86_64", None, "warn"),
        ("ppc64le", ".venv-x86", "warn"),
    ],
)
def test_architecture_versus_venv_follows_the_tools_check_convention(
    machine: str, venv_name: str | None, status: str
) -> None:
    result = doctor._venv_architecture_result(machine, venv_name)

    assert result.status == status
    assert not result.required


def test_architecture_mismatch_names_the_expected_venv() -> None:
    result = doctor._venv_architecture_result("aarch64", ".venv-x86")

    assert ".venv-arm" in result.detail
    assert ".venv-x86" in result.detail


@pytest.mark.parametrize(
    ("current", "requirement", "status"),
    [
        ((3, 12, 14), ">=3.12", "ok"),
        ((3, 13, 0), ">=3.12", "ok"),
        ((3, 11, 9), ">=3.12", "fail"),
        ((3, 12, 0), ">=3.12.1", "fail"),
        ((3, 12, 0), None, "warn"),
        ((3, 12, 0), "~=3.12", "warn"),
    ],
)
def test_python_version_is_compared_with_requires_python(
    current: tuple[int, ...], requirement: str | None, status: str
) -> None:
    result = doctor._python_version_result(current, requirement)

    assert result.status == status
    assert result.required


def test_torch_cuda_check_does_not_import_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    result = doctor._check_torch_cuda()

    assert result.status == "warn"
    assert "not checked" in result.detail
    assert "torch" not in sys.modules


def test_data_directories_are_reported_without_being_created(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    cfg = OmegaConf.create({"data": {"raw_dir": "raw", "cache_dir": "cache/missing"}})

    results = {item.name: item for item in doctor._data_directory_results(cfg, tmp_path)}

    assert results["data.raw_dir"].status == "ok"
    assert results["data.cache_dir"].status == "warn"
    assert "not created" in results["data.cache_dir"].detail
    assert not (tmp_path / "cache").exists()


def test_slurm_tools_missing_from_path_only_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)

    result = doctor._check_slurm()

    assert result.status == "warn"
    assert not result.required
    assert "sinfo" in result.detail
