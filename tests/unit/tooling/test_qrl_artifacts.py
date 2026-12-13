"""Tests for the ``qrl artifacts`` command group."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
from qrl import cli as qrl_cli

ARTIFACT_PATHS: tuple[tuple[str, ...], ...] = (
    ("artifacts", "verify"),
    ("artifacts", "final"),
    ("artifacts", "release"),
)


def _command(path: tuple[str, ...]) -> qrl_cli.Command:
    matches = [command for command in qrl_cli.COMMANDS if command.path == path]
    assert len(matches) == 1, path
    return matches[0]


def _defines_main(module_name: str) -> bool:
    """Report whether the module's source defines a top-level ``main`` without importing it."""
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin is not None, module_name
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)


@pytest.mark.parametrize("path", ARTIFACT_PATHS, ids=lambda path: " ".join(path))
def test_artifact_subcommand_is_registered(path: tuple[str, ...]) -> None:
    assert _command(path).summary


@pytest.mark.parametrize("path", ARTIFACT_PATHS, ids=lambda path: " ".join(path))
def test_artifact_target_resolves_to_a_main_callable(path: tuple[str, ...]) -> None:
    module_name, _, attribute = _command(path).target.partition(":")

    assert attribute == "main"
    assert _defines_main(module_name), module_name


def test_artifact_path_is_matched_before_the_group_token() -> None:
    matched = qrl_cli._match(["artifacts", "verify", "manifest.json", "--schema", "s.json"])

    assert matched is not None
    command, rest = matched
    assert command.path == ("artifacts", "verify")
    assert rest == ["manifest.json", "--schema", "s.json"]


@pytest.mark.parametrize(
    ("argv", "target"),
    (
        (
            ["artifacts", "verify", "manifest.json", "--skip-artifact-hashes"],
            "research_tools.artifacts.evidence.verify_result_manifest:main",
        ),
        (
            [
                "artifacts",
                "final",
                "--manifest",
                "m.json",
                "--source-commit",
                "abc123",
                "--output",
                "o.json",
            ],
            "research_tools.artifacts.audits.verify_final_research_outputs:main",
        ),
        (
            ["artifacts", "release", "--release-root", "rel", "--output", "o.json"],
            "research_tools.artifacts.audits.build_research_release_bundle:main",
        ),
    ),
)
def test_artifact_arguments_are_forwarded_to_the_tool(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], target: str
) -> None:
    targets: list[str] = []
    seen: list[list[str]] = []

    def tool() -> int:
        seen.append(list(sys.argv))
        return 0

    def fake_resolve(name: str) -> object:
        targets.append(name)
        return tool

    monkeypatch.setattr(qrl_cli, "_resolve", fake_resolve)

    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(argv)

    assert exit_info.value.code == 0
    assert targets == [target]
    assert seen == [[f"qrl {' '.join(argv[:2])}", *argv[2:]]]


def test_tool_failure_status_becomes_the_exit_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qrl_cli, "_resolve", lambda _target: lambda: 1)

    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(["artifacts", "final", "--manifest", "m", "--source-commit", "c"])

    assert exit_info.value.code == 1
