"""Tests for the umbrella ``qrl`` command dispatcher."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
from qrl import cli as qrl_cli


class _Recorder:
    """Stand-in command target that records the ``sys.argv`` it was called with."""

    def __init__(self, result: object = None) -> None:
        self.result = result
        self.seen: list[list[str]] = []

    def __call__(self) -> object:
        self.seen.append(list(sys.argv))
        return self.result


def _record_targets(
    monkeypatch: pytest.MonkeyPatch, result: object = None
) -> tuple[list[str], _Recorder]:
    targets: list[str] = []
    recorder = _Recorder(result)

    def fake_resolve(target: str) -> _Recorder:
        targets.append(target)
        return recorder

    monkeypatch.setattr(qrl_cli, "_resolve", fake_resolve)
    return targets, recorder


def test_help_lists_every_registered_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(["--help"])

    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    for command in qrl_cli.COMMANDS:
        assert " ".join(command.path) in output


def test_longest_registered_path_selects_the_live_subcommand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets, recorder = _record_targets(monkeypatch)

    qrl_cli.main(["live", "demo", "--once"])

    assert targets == ["integrations.mt5.cli.single_symbol_demo:main"]
    assert recorder.seen == [["qrl live demo", "--once"]]


def test_group_forwards_its_subcommand_token(monkeypatch: pytest.MonkeyPatch) -> None:
    targets, recorder = _record_targets(monkeypatch)

    qrl_cli.main(["train", "backtest", "--steps", "5"])

    assert targets == ["training.cli:main"]
    assert recorder.seen == [["qrl train", "backtest", "--steps", "5"]]


def test_sys_argv_is_restored_after_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_targets(monkeypatch)
    before = list(sys.argv)

    qrl_cli.main(["data", "prepare"])

    assert sys.argv == before


def test_integer_result_becomes_the_exit_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_targets(monkeypatch, result=3)

    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(["study", "check"])

    assert exit_info.value.code == 3


def test_unknown_command_exits_with_usage_status(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(["unknown"])

    assert exit_info.value.code == 2
    assert "unknown command 'unknown'" in capsys.readouterr().err


def test_every_registered_target_names_an_importable_module() -> None:
    for command in qrl_cli.COMMANDS:
        module_name, _, attribute = command.target.partition(":")
        assert attribute, command.target
        assert importlib.util.find_spec(module_name) is not None, command.target


def test_missing_optional_dependency_exits_with_its_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def needs_mt5() -> None:
        raise ModuleNotFoundError("No module named 'MetaTrader5'", name="MetaTrader5")

    monkeypatch.setattr(qrl_cli, "_resolve", lambda target: needs_mt5)

    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(["live", "demo"])

    assert exit_info.value.code == 2
    assert "could not import 'MetaTrader5'" in capsys.readouterr().err


def test_check_requires_a_source_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(qrl_cli, "ROOT", tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(["check", "docs"])

    assert "needs a source checkout" in str(exit_info.value.code)


@pytest.mark.skipif(os.name != "posix", reason="gate runner is a POSIX shell script")
def test_check_forwards_gate_arguments_and_exit_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    gate = tools / "check"
    gate.write_text('#!/bin/sh\necho "gate:$*"\nexit 4\n', encoding="utf-8")
    gate.chmod(0o755)
    monkeypatch.setattr(qrl_cli, "ROOT", tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        qrl_cli.main(["check", "docs", "--fast"])

    assert exit_info.value.code == 4
