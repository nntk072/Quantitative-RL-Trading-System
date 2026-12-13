"""Tests for the ``qrl config validate`` aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from qrl import config_validate
from qrl.config_validate import CheckResult, Status

CHECK_NAMES = {
    "_check_configuration": "configuration",
    "_check_studies": "studies",
    "_check_profiles": "profiles",
    "_check_rules": "rules",
}


def _patch_checks(monkeypatch: pytest.MonkeyPatch, statuses: dict[str, Status]) -> None:
    """Replace every individual check with a fixed result built from ``statuses``."""
    for function_name, name in CHECK_NAMES.items():

        def fixed(name: str = name, status: Status = statuses[name]) -> CheckResult:
            return CheckResult(name, status, f"{name} detail")

        monkeypatch.setattr(config_validate, function_name, fixed)


def _all(status: Status) -> dict[str, Status]:
    return dict.fromkeys(CHECK_NAMES.values(), status)


def test_exit_status_is_one_when_one_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    statuses = _all("ok")
    statuses["studies"] = "fail"
    _patch_checks(monkeypatch, statuses)

    assert config_validate.main([]) == 1


def test_exit_status_is_zero_when_every_check_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_checks(monkeypatch, _all("ok"))

    assert config_validate.main([]) == 0


def test_skipped_check_does_not_fail_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    statuses = _all("ok")
    statuses["profiles"] = "skipped"
    statuses["rules"] = "skipped"
    _patch_checks(monkeypatch, statuses)

    assert config_validate.main([]) == 0


def test_text_output_has_one_line_per_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    statuses = _all("ok")
    statuses["rules"] = "fail"
    _patch_checks(monkeypatch, statuses)

    config_validate.main([])

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(CHECK_NAMES)
    assert lines[-1].split()[0] == "fail"
    assert "rules detail" in lines[-1]


def test_json_output_is_a_list_of_name_status_detail_dicts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    statuses = _all("ok")
    statuses["configuration"] = "fail"
    _patch_checks(monkeypatch, statuses)

    exit_status = config_validate.main(["--json"])

    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    assert all(isinstance(item, dict) for item in payload)
    assert all(set(item) == {"name", "status", "detail"} for item in payload)
    assert [item["name"] for item in payload] == list(CHECK_NAMES.values())
    assert payload[0] == {
        "name": "configuration",
        "status": "fail",
        "detail": "configuration detail",
    }
    assert exit_status == 1


def test_raising_check_is_reported_as_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_checks(monkeypatch, _all("ok"))

    def broken() -> CheckResult:
        raise RuntimeError("catalog unreadable")

    monkeypatch.setattr(config_validate, "_check_studies", broken)

    results = config_validate.run_checks()

    studies = next(result for result in results if result.name == "studies")
    assert studies.status == "fail"
    assert "catalog unreadable" in studies.detail
    assert config_validate.main([]) == 1


def test_missing_tools_directory_skips_the_agent_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(config_validate, "_source_root", lambda: tmp_path)

    profiles = config_validate._check_profiles()
    rules = config_validate._check_rules()

    assert profiles.status == "skipped"
    assert rules.status == "skipped"
    assert "tools/ is missing" in profiles.detail


def _write_agent_script(root: Path, name: str, body: str) -> None:
    script = root / "tools" / "agent" / name
    script.parent.mkdir(parents=True)
    script.write_text(body, encoding="utf-8")


def test_agent_validator_success_is_reported_ok(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_agent_script(
        tmp_path,
        "validate-rules",
        "def main():\n"
        "    print('validated 2 agent-facing Markdown files')\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
    )
    monkeypatch.setattr(config_validate, "_source_root", lambda: tmp_path)

    result = config_validate._check_rules()

    assert result == CheckResult("validate-rules", "ok", "validated 2 agent-facing Markdown files")


def test_agent_validator_failure_reports_its_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_agent_script(
        tmp_path,
        "validate-profiles",
        "import sys\n"
        "def main():\n"
        "    print('Claude roles differ', file=sys.stderr)\n"
        "    print('platform role sets do not match', file=sys.stderr)\n"
        "    return 1\n",
    )
    monkeypatch.setattr(config_validate, "_source_root", lambda: tmp_path)

    result = config_validate._check_profiles()

    assert result.status == "fail"
    assert result.detail == "Claude roles differ; platform role sets do not match"
