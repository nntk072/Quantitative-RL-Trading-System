"""Contracts for read-only Studio study browsing and dry-run planning."""

from pathlib import Path
from unittest.mock import patch

from qrl.studio.governance import list_studio_studies, preview_study_dry_run


def make_study_fixture(root: Path) -> Path:
    directory = root / "config/studies"
    (directory / "profiles").mkdir(parents=True)
    (root / "config/base").mkdir(parents=True)
    (root / "config/base/default.yaml").write_text("value: 1\n")
    (directory / "default.yaml").write_text(
        "profile_dir: profiles\nruntime: {config: config/base/default.yaml}\n"
        "workflow: {research: {enabled: true, modules: [training]}}\n"
        "modules: {training: {enabled: true, studies: {}}}\n"
    )
    profile = directory / "profiles/training.yaml"
    profile.write_text(
        "module_id: training\nstudies:\n"
        "  - id: training.example\n    type: empirical\n    question: Does it work?\n"
        "    arms: [{id: control, config_paths: [config/base/default.yaml], factors: [baseline]}]\n"
        "    replication: {seeds: [42, 43]}\n"
        "  - id: training.check\n    type: code_check\n    question: Is it valid?\n"
        "    checks: [tests/example.py]\n"
    )
    return profile


def test_catalog_refreshes_profile_and_config_changes(tmp_path: Path) -> None:
    profile = make_study_fixture(tmp_path)
    first = list_studio_studies(tmp_path, query="example")["items"][0]
    assert first["question"] == "Does it work?"
    assert first["arms"][0]["factors"] == ["baseline"]
    assert first["replication"]["seeds"] == [42, 43]
    (tmp_path / "config/base/default.yaml").write_text("value: 2\n")
    second = list_studio_studies(tmp_path, query="example")["items"][0]
    assert first["config_sha256"] != second["config_sha256"]
    profile.write_text(profile.read_text().replace("Does it work?", "Changed?"))
    assert list_studio_studies(tmp_path, query="example")["items"][0]["question"] == "Changed?"


def test_empirical_and_unknown_are_never_executed(tmp_path: Path) -> None:
    make_study_fixture(tmp_path)
    with patch("research_tools.studies.study_runner.run_study_checks") as runner:
        empirical = preview_study_dry_run(tmp_path, "training.example")
        unknown = preview_study_dry_run(tmp_path, "missing")
    runner.assert_not_called()
    assert empirical["passed"] is False
    assert empirical["blocked_count"] > 0
    assert unknown["blocked_count"] > 0


def test_code_check_uses_only_dry_run(tmp_path: Path) -> None:
    make_study_fixture(tmp_path)
    raw = {
        "execution": "dry_run",
        "status": "dry_run",
        "steps": [{"id": "training.check", "status": "planned", "blocked_by": []}],
        "empirical_studies_not_run": [],
    }
    with patch("research_tools.studies.study_runner.run_study_checks", return_value=raw) as runner:
        result = preview_study_dry_run(tmp_path, "training.check")
    runner.assert_called_once_with(tmp_path.resolve(), study_id="training.check", dry_run=True)
    assert result["passed"] is False
    assert result["raw_payload"]["status"] == "dry_run"
    assert result["preflight"]["execution"] == "not_started"
