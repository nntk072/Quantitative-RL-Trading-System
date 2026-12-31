"""Executed-code identity: hashes of the project modules a process actually loads."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from artifacts import executed_code
from artifacts.identity import file_sha256


def _load_module_from(path: Path, name: str) -> types.ModuleType:
    """Import a source file as a module registered in ``sys.modules``.

    Args:
        path: Python source file to load.
        name: Module name to register.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_root(tmp_path: Path) -> Iterator[Path]:
    """Provide an isolated repository root with a project module and a hidden folder.

    Args:
        tmp_path: Pytest temporary directory.

    Yields:
        The fake repository root.
    """
    root = tmp_path / "repo"
    (root / "projectpkg").mkdir(parents=True)
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / "projectpkg" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / ".venv" / "lib" / "hidden.py").write_text("X = 1\n", encoding="utf-8")
    yield root
    for name in ("projectpkg", "projectpkg_hidden"):
        sys.modules.pop(name, None)


def test_loaded_source_hashes_includes_project_module_and_matches_its_bytes(
    fake_root: Path,
) -> None:
    """A project module under the root is hashed by its file bytes."""
    _load_module_from(fake_root / "projectpkg" / "__init__.py", "projectpkg")

    hashes = executed_code.loaded_source_hashes(fake_root)

    assert hashes["projectpkg/__init__.py"] == file_sha256(fake_root / "projectpkg" / "__init__.py")


def test_loaded_source_hashes_skips_hidden_folders_and_modules_outside_the_root(
    fake_root: Path,
) -> None:
    """Hidden top-level folders and modules outside the root do not count as project code."""
    _load_module_from(fake_root / ".venv" / "lib" / "hidden.py", "projectpkg_hidden")

    hashes = executed_code.loaded_source_hashes(fake_root)

    assert not any(key.startswith(".venv") for key in hashes)
    assert "projectpkg_hidden" not in hashes
    assert all(not key.startswith("/") for key in hashes)


def test_loaded_source_hashes_skips_modules_whose_file_is_missing(fake_root: Path) -> None:
    """A module whose recorded file no longer exists is skipped rather than failing the run."""
    ghost = types.ModuleType("projectpkg_ghost")
    ghost.__file__ = str(fake_root / "projectpkg" / "gone.py")
    sys.modules["projectpkg_ghost"] = ghost
    try:
        hashes = executed_code.loaded_source_hashes(fake_root)
    finally:
        sys.modules.pop("projectpkg_ghost", None)

    assert "projectpkg/gone.py" not in hashes


def test_changing_a_loaded_source_changes_the_digest(fake_root: Path) -> None:
    """Editing a loaded module's source changes what the record reports."""
    module_file = fake_root / "projectpkg" / "__init__.py"
    _load_module_from(module_file, "projectpkg")
    before = hashlib.sha256(str(executed_code.loaded_source_hashes(fake_root)).encode()).hexdigest()

    module_file.write_text("VALUE = 2\n", encoding="utf-8")
    after = hashlib.sha256(str(executed_code.loaded_source_hashes(fake_root)).encode()).hexdigest()

    assert before != after


def test_write_executed_code_record_returns_digest_over_the_hashes(fake_root: Path) -> None:
    """The written record carries the hashes and a digest computed over them."""
    _load_module_from(fake_root / "projectpkg" / "__init__.py", "projectpkg")
    target = fake_root / "executed_code.json"

    record = executed_code.write_executed_code_record(target, fake_root)

    assert target.is_file()
    expected = hashlib.sha256(
        json.dumps(record["source_hashes"], sort_keys=True).encode()
    ).hexdigest()
    assert record["source_digest"] == expected
    assert isinstance(record["pid"], int)
    assert record["pid"] > 0


def test_environment_hook_writes_nothing_without_destination(
    fake_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the environment variable, the training hook leaves no record behind."""
    monkeypatch.delenv(executed_code.EXECUTED_CODE_ENV, raising=False)

    executed_code.write_executed_code_record_from_environment(fake_root)

    assert not (fake_root / "executed_code.json").exists()


def test_environment_hook_writes_record_to_named_destination(
    fake_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the environment variable set, the record is written to that path."""
    target = fake_root / "attempt" / "executed_code.json"
    target.parent.mkdir()
    monkeypatch.setenv(executed_code.EXECUTED_CODE_ENV, str(target))

    executed_code.write_executed_code_record_from_environment(fake_root)

    assert target.is_file()
    assert not (target.with_name(target.name + ".tmp")).exists()
