from __future__ import annotations

from pathlib import Path

import pytest
from tools.quality import rust_ci


def test_quality_checks_documentation_and_individual_features() -> None:
    commands = rust_ci.quality_commands()
    assert ["cargo", "test", "--locked", "--workspace", "--doc", "--all-features"] in commands
    assert [
        "cargo",
        "hack",
        "check",
        "--locked",
        "--workspace",
        "--each-feature",
    ] in commands


def make_workspace(tmp_path: Path) -> list[str]:
    (tmp_path / "Cargo.toml").write_text('[workspace]\nmembers = []\nresolver = "2"\n')
    (tmp_path / "Cargo.lock").write_text("version = 4\n")
    (tmp_path / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.85.0"\n')
    (tmp_path / "deny.toml").write_text("[advisories]\n")
    return ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "deny.toml", "src/lib.rs"]


def test_python_only_repository_marks_rust_gate_not_applicable(tmp_path: Path) -> None:
    result = rust_ci.inspect_workspace(tmp_path, ["module.py"])
    assert result == {
        "status": "not_applicable",
        "has_rust": False,
        "reason": "No Rust sources or Cargo manifests",
    }


def test_rust_source_without_manifest_fails_the_gate(tmp_path: Path) -> None:
    with pytest.raises(rust_ci.RustContractError, match="without a Cargo.toml"):
        rust_ci.inspect_workspace(tmp_path, ["native/src/lib.rs"])


@pytest.mark.parametrize(
    ("remove", "message"),
    [
        ("Cargo.lock", "tracked root Cargo.lock"),
        ("rust-toolchain.toml", "pinned root rust-toolchain"),
        ("deny.toml", "deny.toml"),
    ],
)
def test_rust_workspace_requires_reproducible_toolchain_and_dependency_policy(
    tmp_path: Path, remove: str, message: str
) -> None:
    paths = make_workspace(tmp_path)
    (tmp_path / remove).unlink()
    paths.remove(remove)
    with pytest.raises(rust_ci.RustContractError, match=message):
        rust_ci.inspect_workspace(tmp_path, paths)


def test_rust_workspace_requires_exact_toolchain_pin(tmp_path: Path) -> None:
    paths = make_workspace(tmp_path)
    (tmp_path / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "stable"\n')
    with pytest.raises(rust_ci.RustContractError, match="exact version"):
        rust_ci.inspect_workspace(tmp_path, paths)


def test_rust_workspace_is_applicable_with_pinned_inputs(tmp_path: Path) -> None:
    result = rust_ci.inspect_workspace(tmp_path, make_workspace(tmp_path))
    assert result["status"] == "applicable"
    assert result["has_rust"] is True
    assert result["toolchain"] == "1.85.0"


def test_rust_quality_gate_covers_workspace_build_test_lint_docs_and_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def record(command: list[str], **kwargs: object) -> object:
        calls.append(command)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("tools.quality.rust_ci.subprocess.run", record)
    rust_ci.run_checks(tmp_path)
    assert calls == rust_ci.quality_commands()
    assert any("clippy" in command for command in calls)
    assert any("build" in command for command in calls)
    assert any("test" in command for command in calls)
    assert any("doc" in command for command in calls)
    assert any("audit" in command for command in calls)
    assert any("deny" in command for command in calls)


def test_rust_ci_inspect_cli_returns_zero_when_workspace_is_applicable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_workspace(tmp_path)
    monkeypatch.setattr(rust_ci, "ROOT", tmp_path)
    monkeypatch.setattr(
        rust_ci,
        "inspect_workspace",
        lambda: {"status": "applicable", "has_rust": True, "toolchain": "1.85.0"},
    )
    assert rust_ci.main(["inspect"]) == 0
