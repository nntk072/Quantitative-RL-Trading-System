"""Reference files resolve from the checkout first, then from the installed package."""

from __future__ import annotations

from pathlib import Path

import pytest

from configuration import reference_files
from configuration.reference_files import read_reference_text


def test_checkout_file_takes_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "registry.yaml").write_text("schema_version: test\n", encoding="utf-8")
    monkeypatch.setattr(reference_files, "_CHECKOUT_ROOT", tmp_path)

    text = read_reference_text("config/registry.yaml", "configuration", "missing.yaml")

    assert text == "schema_version: test\n"


def test_missing_checkout_and_package_file_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(reference_files, "_CHECKOUT_ROOT", tmp_path)

    with pytest.raises(FileNotFoundError):
        read_reference_text("config/absent.yaml", "configuration", "absent-resource.yaml")
