"""Positive and negative source fixtures for advisory static analyzers."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from tools.quality.local_checks.run_evidence import ROOT, run_quality_process


def _tool(name: str) -> str:
    """Resolve an optional scanner from the isolated analyzer environment."""
    configured = os.environ.get("QRL_ANALYZER_BIN")
    candidate = Path(configured, name) if configured else None
    executable = str(candidate) if candidate and candidate.is_file() else shutil.which(name)
    if executable is None:
        pytest.skip(f"{name} is not installed in this test environment")
    return executable


def _scan(
    command: list[str], log: Path, *, findings_codes: tuple[int, ...] = (1,)
) -> dict[str, object]:
    return run_quality_process(command, log, 90, findings_codes=findings_codes)


def test_bandit_clean_and_unsafe_shell_fixtures(tmp_path: Path) -> None:
    """Bandit accepts ordinary Python and flags an unsafe shell call."""
    executable = _tool("bandit")
    clean = tmp_path / "clean.py"
    clean.write_text("def add(left: int, right: int) -> int:\n    return left + right\n")
    unsafe = tmp_path / "unsafe.py"
    unsafe.write_text("import os\n\ndef run(command: str) -> int:\n    return os.system(command)\n")
    report = tmp_path / "bandit.json"

    assert (
        _scan(
            [executable, "-q", "-f", "json", "-o", str(report), str(clean)], tmp_path / "clean.log"
        )["status"]
        == "ok"
    )
    result = _scan(
        [executable, "-q", "-f", "json", "-o", str(report), str(unsafe)],
        tmp_path / "unsafe.log",
    )
    assert result["status"] == "findings"
    assert any(row["test_id"] == "B605" for row in json.loads(report.read_text())["results"])


def test_semgrep_clean_and_future_shift_fixtures(tmp_path: Path) -> None:
    """The project Semgrep rules accept clean code and flag a future feature shift."""
    executable = _tool("semgrep")
    fixture_dir = ROOT / "outputs/quality-local" / f"semgrep-controls-{tmp_path.name}"
    fixture_dir.mkdir(parents=True, exist_ok=False)
    clean = fixture_dir / "clean.py"
    clean.write_text("def value(frame):\n    return frame.shift(1)\n")
    leaking = fixture_dir / "future.py"
    leaking.write_text("def value(frame):\n    return frame.shift(-1)\n")
    command = [
        executable,
        "scan",
        "--config",
        str(ROOT / "tools/quality/local_checks/semgrep.yml"),
        "--metrics=off",
        "--disable-version-check",
        "--json",
        "--error",
        "--no-git-ignore",
    ]

    try:
        clean_result = _scan([*command, str(clean)], tmp_path / "clean.log")
        assert clean_result["status"] == "ok"
        result = _scan([*command, str(leaking)], tmp_path / "future.log")
        assert result["status"] == "findings"
        report = json.loads((tmp_path / "future.log").read_text())
        assert any(
            row["check_id"].endswith("qrl-future-feature-shift") for row in report["results"]
        )
    finally:
        shutil.rmtree(fixture_dir)


def test_vulture_clean_and_unused_function_fixtures(tmp_path: Path) -> None:
    """Vulture distinguishes a referenced function from an unused helper."""
    executable = _tool("vulture")
    clean = tmp_path / "clean.py"
    clean.write_text("def used() -> int:\n    return 1\n\nprint(used())\n")
    unused = tmp_path / "unused.py"
    unused.write_text("def unused_helper() -> int:\n    return 1\n")

    assert (
        _scan(
            [executable, str(clean), "--min-confidence", "60"],
            tmp_path / "clean.log",
            findings_codes=(3,),
        )["status"]
        == "ok"
    )
    assert (
        _scan(
            [executable, str(unused), "--min-confidence", "60"],
            tmp_path / "unused.log",
            findings_codes=(3,),
        )["status"]
        == "findings"
    )


def test_radon_and_xenon_clean_and_complexity_fixtures(tmp_path: Path) -> None:
    """Radon reports measured complexity and Xenon rejects a high-complexity function."""
    radon = _tool("radon")
    xenon = _tool("xenon")
    clean = tmp_path / "clean.py"
    clean.write_text("def value(flag: bool) -> int:\n    return 1 if flag else 0\n")
    complex_source = tmp_path / "complex.py"
    branches = "\n".join(f"    if value == {index}:\n        return {index}" for index in range(12))
    complex_source.write_text(f"def choose(value: int) -> int:\n{branches}\n    return -1\n")

    reports: dict[str, dict[str, list[dict[str, object]]]] = {}
    for source in (clean, complex_source):
        log = tmp_path / f"radon-{source.stem}.log"
        result = _scan(
            [radon, "cc", "-j", "-s", str(source)],
            log,
        )
        assert result["status"] == "ok"
        reports[source.stem] = json.loads(log.read_text())

    assert next(iter(reports["clean"].values()))[0]["rank"] == "A"
    block = next(iter(reports["complex"].values()))[0]
    complexity = block["complexity"]
    assert isinstance(complexity, int) and complexity >= 12
    result = _scan(
        [
            xenon,
            "--max-absolute",
            "B",
            "--max-modules",
            "B",
            "--max-average",
            "A",
            str(complex_source),
        ],
        tmp_path / "xenon.log",
    )
    assert result["status"] == "findings"


def test_actionlint_clean_and_invalid_workflow_fixtures(tmp_path: Path) -> None:
    """Actionlint accepts a minimal workflow and rejects a job without a runner."""
    executable = _tool("actionlint")
    clean = tmp_path / "clean.yml"
    clean.write_text(
        "name: fixture\non: push\njobs:\n  check:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - run: echo ok\n"
    )
    invalid = tmp_path / "invalid.yml"
    invalid.write_text(
        "name: invalid\non: push\njobs:\n  check:\n    steps:\n      - run: echo bad\n"
    )

    assert _scan([executable, "-oneline", str(clean)], tmp_path / "clean.log")["status"] == "ok"
    assert (
        _scan([executable, "-oneline", str(invalid)], tmp_path / "invalid.log")["status"]
        == "findings"
    )


def test_shellcheck_clean_and_unsafe_quoting_fixtures(tmp_path: Path) -> None:
    """ShellCheck accepts quoted shell input and flags unquoted expansion."""
    executable = _tool("shellcheck")
    clean = tmp_path / "clean.sh"
    clean.write_text('#!/bin/sh\nset -eu\nprintf "%s\\n" "${1:-ok}"\n')
    unsafe = tmp_path / "unsafe.sh"
    unsafe.write_text("#!/bin/sh\necho $1\n")

    assert (
        _scan([executable, "--format=json", str(clean)], tmp_path / "clean.log")["status"] == "ok"
    )
    result = _scan([executable, "--format=json", str(unsafe)], tmp_path / "unsafe.log")
    assert result["status"] == "findings"
    assert any(row["code"] == 2086 for row in json.loads((tmp_path / "unsafe.log").read_text()))


def test_gitleaks_clean_and_synthetic_credential_fixtures(tmp_path: Path) -> None:
    """Gitleaks accepts clean text and detects a generated fake GitHub token."""
    executable = _tool("gitleaks")
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "sample.txt").write_text("ordinary project note\n")
    secret_dir = tmp_path / "secret"
    secret_dir.mkdir()
    fake_token = "ghp_" + "AbCdEf0123456789" + "AbCdEf0123456789" + "AbCdEf01"
    (secret_dir / "sample.txt").write_text(f"token={fake_token}\n")

    def scan(source: Path, report: Path) -> dict[str, object]:
        return _scan(
            [
                executable,
                "dir",
                str(source),
                "--redact=100",
                "--report-format",
                "sarif",
                "--report-path",
                str(report),
            ],
            tmp_path / f"{source.name}.log",
        )

    assert scan(clean_dir, tmp_path / "clean.sarif")["status"] == "ok"
    result = scan(secret_dir, tmp_path / "secret.sarif")
    assert result["status"] == "findings"
    report = json.loads((tmp_path / "secret.sarif").read_text())
    assert report["runs"][0]["results"]
    assert fake_token not in (tmp_path / "secret.sarif").read_text()


def test_checkov_clean_and_missing_healthcheck_fixtures(tmp_path: Path) -> None:
    """Checkov distinguishes a Dockerfile with a healthcheck from one without it."""
    executable = _tool("checkov")
    clean = tmp_path / "clean.Dockerfile"
    clean.write_text(
        "FROM ubuntu:22.04\nHEALTHCHECK --interval=30s --timeout=3s "
        "CMD curl -f http://localhost/ || exit 1\n"
    )
    unsafe = tmp_path / "unsafe.Dockerfile"
    unsafe.write_text("FROM ubuntu:22.04\nRUN echo app\n")

    command = [
        executable,
        "--framework",
        "dockerfile",
        "--check",
        "CKV_DOCKER_2",
        "--skip-download",
        "-o",
        "json",
        "-f",
    ]
    assert _scan([*command, str(clean)], tmp_path / "clean.log")["status"] == "ok"
    assert _scan([*command, str(unsafe)], tmp_path / "unsafe.log")["status"] == "findings"
