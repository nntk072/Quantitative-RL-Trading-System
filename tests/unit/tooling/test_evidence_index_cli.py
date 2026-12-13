"""Command line of the evidence index: build, check, and failure exit statuses."""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.documentation.evidence_index.cli import main, regeneration_command, run

from tests.unit.tooling.evidence_index_support import (
    clone,
    make_manifest,
    make_repository,
    write_manifest,
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repository(tmp_path / "repo")


def _args(repo: Path, out: Path, command: str = "build") -> list[str]:
    manifest = write_manifest(repo, make_manifest(repo))
    return [command, "--manifest", str(manifest), "--root", str(repo), "--out", str(out)]


def test_build_writes_the_bundle_and_check_reports_it_current(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "bundle"

    status, text = run(_args(repo, out))
    assert status == 0
    assert text.startswith("wrote ")
    assert (out / "index.json").is_file()
    assert (out / "report.md").is_file()

    status, text = run(_args(repo, out, "check"))
    assert status == 0
    assert text.startswith("current (")


def test_check_detects_a_changed_table_and_a_missing_figure(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    run(_args(repo, out))
    (out / "tables/T1.csv").write_text("tampered\n", encoding="utf-8")
    (out / "figures/F1.svg").unlink()

    status, text = run(_args(repo, out, "check"))

    assert status == 1
    assert "differs: tables/T1.csv" in text
    assert "missing: figures/F1.svg" in text


def test_main_maps_a_refused_manifest_to_exit_status_two(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = clone(make_manifest(repo))
    manifest["claims"][0]["findings"] = ["finding-ghost"]
    path = write_manifest(repo, manifest)

    status = main(
        ["build", "--manifest", str(path), "--root", str(repo), "--out", str(tmp_path / "o")]
    )

    assert status == 2
    assert "evidence index error" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_main_maps_a_missing_manifest_to_exit_status_two(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main(
        [
            "check",
            "--manifest",
            str(tmp_path / "absent.json"),
            "--root",
            str(repo),
            "--out",
            str(tmp_path),
        ]
    )
    assert status == 2
    assert capsys.readouterr().err.startswith("evidence index error")


def test_regeneration_command_is_a_shell_quoted_build_line(tmp_path: Path) -> None:
    command = regeneration_command(Path("m dir/manifest.json"), Path("repo"), Path("out"))

    assert command == (
        "python -m tools.documentation.evidence_index.cli build --manifest "
        "'m dir/manifest.json' --root repo --out out"
    )
