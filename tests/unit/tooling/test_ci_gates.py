from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.requirements import Requirement
from tools.quality import ci_gates

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _workflow() -> Any:
    workflow: Any = yaml.safe_load(
        (REPOSITORY_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    return workflow


def test_registry_mirrors_every_job_the_ci_success_gate_requires() -> None:
    required = set(_workflow()["jobs"]["ci-success"]["needs"])

    assert {gate.job for gate in ci_gates.REQUIRED_GATES} | ci_gates.HOSTED_ONLY_JOBS == required
    assert ci_gates.HOSTED_ONLY_JOBS.isdisjoint(gate.job for gate in ci_gates.REQUIRED_GATES)


def test_rust_gate_runs_native_python_binding_checks() -> None:
    steps = _workflow()["jobs"]["rust-quality"]["steps"]
    assert any("tools.quality.native_python_ci" in step.get("run", "") for step in steps)
    check_text = (REPOSITORY_ROOT / "tools/check").read_text(encoding="utf-8")
    assert re.search(
        r"rust-quality\)\s+run_module tools\.quality\.rust_ci check"
        r"\s+sync_dev\s+run_module tools\.quality\.native_python_ci",
        check_text,
    )
    assert ci_gates.gate_by_name("rust-quality").target == "rust-quality"


def test_compatibility_and_database_jobs_are_required() -> None:
    jobs = _workflow()["jobs"]
    required = {"python-compatibility", "postgres-integration", "studio-browser-engines"}
    assert required <= set(jobs["ci-success"]["needs"])
    assert required <= ci_gates.HOSTED_ONLY_JOBS
    assert jobs["python-compatibility"]["strategy"]["matrix"]["python"] == ["3.12", "3.13"]
    database = jobs["postgres-integration"]
    assert database["services"]["postgres"]["image"] == "postgres:16"
    commands = "\n".join(step.get("run", "") for step in database["steps"])
    assert "--junitxml" in commands and 'case.find("skipped")' in commands
    browser = "\n".join(step.get("run", "") for step in jobs["studio-browser-engines"]["steps"])
    assert "chromium firefox webkit" in browser and "--engine" in browser


def test_unit_shard_gates_match_the_ci_matrix_paths() -> None:
    matrix = _workflow()["jobs"]["unit-shards"]["strategy"]["matrix"]["include"]
    expected = {f"unit-shard:{entry['shard']}": entry["paths"].split() for entry in matrix}

    actual = {
        gate.name: list(gate.args)
        for gate in ci_gates.REQUIRED_GATES
        if gate.target == "unit-shard"
    }

    assert actual == expected


def test_only_the_sphinx_half_of_the_docs_job_runs_alone() -> None:
    docs = {gate.name: gate.exclusive for gate in ci_gates.REQUIRED_GATES if gate.job == "docs"}
    check_text = (REPOSITORY_ROOT / "tools/check").read_text(encoding="utf-8")

    assert docs == {"docs-checks": False, "docs-build": True}
    assert "run_docs() {\n  run_docs_checks\n  run_docs_build\n}" in check_text


def test_every_gate_target_is_a_tools_check_case() -> None:
    check_text = (REPOSITORY_ROOT / "tools/check").read_text(encoding="utf-8")

    for gate in ci_gates.REQUIRED_GATES:
        assert re.search(rf"^\s+{re.escape(gate.target)}\)", check_text, re.MULTILINE), gate.name


def test_runner_runs_every_gate_and_records_each_exit_status(tmp_path: Path) -> None:
    check = tmp_path / "tools" / "check"
    check.parent.mkdir()
    check.write_text(
        '#!/usr/bin/env bash\ncase "$1" in broken) exit 3 ;; esac\necho "ran $1"\n',
        encoding="utf-8",
    )
    check.chmod(0o755)
    gates = (
        ci_gates.Gate("first", "first", "ok"),
        ci_gates.Gate("second", "second", "broken"),
        ci_gates.Gate("third", "third", "ok"),
    )

    results = ci_gates.run_gates(
        gates,
        root=tmp_path,
        log_dir=tmp_path / "logs",
        environ={"PATH": os.environ.get("PATH", "")},
    )

    assert [result.returncode for result in results] == [0, 3, 0]
    assert "ran ok" in (tmp_path / "logs" / "third.log").read_text(encoding="utf-8")
    assert ci_gates.format_summary(results).splitlines()[-1] == "2 of 3 gates passed"


def test_unknown_gate_name_is_rejected_before_anything_runs() -> None:
    assert ci_gates.main(["--only", "no-such-gate"]) == 2


def _fake_uv(path: Path, version: str) -> str:
    path.write_text(f'#!/bin/sh\necho "uv {version} (test)"\n', encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def test_pinned_uv_version_is_read_from_the_ci_action() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", ci_gates.pinned_uv_version())


def test_resolve_uv_takes_the_first_candidate_with_the_pinned_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrong_dir = tmp_path / "path"
    wrong_dir.mkdir()
    _fake_uv(wrong_dir / "uv", "0.13.9")
    right = _fake_uv(tmp_path / "uv-0.12.17", "0.12.17")
    monkeypatch.setenv("PATH", str(wrong_dir))
    monkeypatch.setattr(ci_gates, "UV_FALLBACK", Path(right))

    assert ci_gates.resolve_uv("0.12.17", None) == right


def test_resolve_uv_rejects_an_explicit_qrl_uv_with_another_version(tmp_path: Path) -> None:
    wrong = _fake_uv(tmp_path / "uv", "0.13.9")

    with pytest.raises(RuntimeError, match="QRL_UV"):
        ci_gates.resolve_uv("0.12.17", wrong)


def test_resolve_uv_fails_when_no_candidate_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(ci_gates, "UV_FALLBACK", tmp_path / "missing-uv")

    with pytest.raises(RuntimeError, match="CI pins uv 0.12.17"):
        ci_gates.resolve_uv("0.12.17", None)


def _timed_check(root: Path) -> Path:
    """Write a fake ``tools/check`` that logs start and end events to one file, then sleeps."""
    check = root / "tools" / "check"
    check.parent.mkdir(parents=True, exist_ok=True)
    events = root / "events.txt"
    check.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "start $1" >> "{events}"\n'
        "sleep 0.4\n"
        f'echo "end $1" >> "{events}"\n',
        encoding="utf-8",
    )
    check.chmod(0o755)
    return events


def test_sequential_runner_keeps_the_given_order(tmp_path: Path) -> None:
    events = _timed_check(tmp_path)
    gates = (
        ci_gates.Gate("a", "a", "a"),
        ci_gates.Gate("b", "b", "b"),
        ci_gates.Gate("c", "c", "c", after=("a",)),
    )

    ci_gates.run_gates(
        gates,
        root=tmp_path,
        log_dir=tmp_path / "logs",
        environ={"PATH": os.environ.get("PATH", "")},
    )

    assert events.read_text(encoding="utf-8").splitlines() == [
        "start a",
        "end a",
        "start b",
        "end b",
        "start c",
        "end c",
    ]


def test_parallel_runner_overlaps_independent_gates_and_honours_after_and_exclusive(
    tmp_path: Path,
) -> None:
    events = _timed_check(tmp_path)
    gates = (
        ci_gates.Gate("a", "a", "a"),
        ci_gates.Gate("b", "b", "b"),
        ci_gates.Gate("c", "c", "c", after=("a",)),
        ci_gates.Gate("x", "x", "x", exclusive=True),
    )

    results = ci_gates.run_gates(
        gates,
        root=tmp_path,
        log_dir=tmp_path / "logs",
        environ={"PATH": os.environ.get("PATH", "")},
        jobs=2,
    )

    lines = events.read_text(encoding="utf-8").splitlines()
    assert [result.gate.name for result in results] == ["a", "b", "c", "x"]
    assert all(result.passed for result in results)
    assert set(lines[:2]) == {"start a", "start b"}
    assert lines.index("start c") > lines.index("end a")
    assert lines[-2:] == ["start x", "end x"]


def test_studio_launcher_syntax_checks_are_wired_to_native_jobs() -> None:
    jobs = _workflow()["jobs"]
    linux = "\n".join(step.get("run", "") for step in jobs["studio-browser"]["steps"])
    windows = "\n".join(step.get("run", "") for step in jobs["studio-windows"]["steps"])

    assert "bash -n scripts/start_studio.sh" in linux
    assert "Parser]::ParseFile(" in windows
    assert "scripts/start_studio.ps1" in windows
    assert "$parseErrors.Count" in windows


def test_windows_pip_accepts_the_locked_mplfinance_release() -> None:
    project = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = [Requirement(value) for value in project["project"]["dependencies"]]
    requirement = next(item for item in requirements if item.name == "mplfinance")
    assert requirement.specifier.contains("0.12.10b0")


def test_language_quality_and_frontend_lints_are_required() -> None:
    jobs = _workflow()["jobs"]
    assert ci_gates.gate_by_name("language-quality").target == "language-quality"
    assert all(
        not step.get("continue-on-error", False) for step in jobs["language-quality"]["steps"]
    )
    commands = {step.get("run") for step in jobs["studio-frontend"]["steps"]}
    assert {"npm run lint", "npm run lint:styles", "npm run lint:html"} <= commands
    windows_steps = jobs["studio-windows"]["steps"]
    assert any("Invoke-ScriptAnalyzer" in step.get("run", "") for step in windows_steps)
