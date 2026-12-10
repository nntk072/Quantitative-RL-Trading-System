"""Declared code identities of registry attempts are verified against the source tree they name."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from experiments.registry.code_identity import (
    CODE_IDENTITY_PREFIX,
    CodeIdentityMismatchError,
    current_code_identity,
    verify_code_identity,
)
from experiments.registry.publish import attempt_rows
from experiments.registry.records import RegistryIntegrityError
from tests.integration.parity import result_registry_support as support
from training.configuration.variant_registry import attempt_key


def _tree(root: Path) -> tuple[Path, ...]:
    """Write a two-module source tree: ``seed`` imports ``dep`` and ``other`` is not on the path."""
    (root / "seed").mkdir(parents=True)
    (root / "dep").mkdir()
    (root / "seed" / "__init__.py").write_text("", encoding="utf-8")
    (root / "dep" / "__init__.py").write_text("", encoding="utf-8")
    (root / "seed" / "a.py").write_text("from dep.b import VALUE\n", encoding="utf-8")
    (root / "dep" / "b.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "other.py").write_text("UNUSED = 0\n", encoding="utf-8")
    return (root / "seed",)


def test_identity_changes_when_a_module_on_the_import_closure_changes(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    seeds = _tree(root)
    first = current_code_identity(seeds, root)
    assert first.startswith(CODE_IDENTITY_PREFIX)
    (root / "dep" / "b.py").write_text("VALUE = 2\n", encoding="utf-8")
    second = current_code_identity(seeds, root)
    assert second != first
    assert verify_code_identity(second, seed_dirs=seeds, project_root=root) == second
    with pytest.raises(CodeIdentityMismatchError):
        verify_code_identity(first, seed_dirs=seeds, project_root=root)


def test_identity_ignores_files_outside_the_closure_and_the_checkout_location(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    seeds = _tree(root)
    identity = current_code_identity(seeds, root)
    (root / "other.py").write_text("UNUSED = 1\n", encoding="utf-8")
    assert current_code_identity(seeds, root) == identity
    relocated = tmp_path / "elsewhere"
    shutil.copytree(root, relocated)
    relocated_seeds = (relocated / "seed",)
    assert current_code_identity(relocated_seeds, relocated) == identity


def test_verify_refuses_an_empty_declared_identity(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    seeds = _tree(root)
    with pytest.raises(ValueError, match="non-empty"):
        verify_code_identity("", seed_dirs=seeds, project_root=root)


def test_verify_refuses_a_mismatch_as_a_registry_integrity_error(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    seeds = _tree(root)
    forged = CODE_IDENTITY_PREFIX + "0" * 64
    with pytest.raises(RegistryIntegrityError):
        verify_code_identity(forged, seed_dirs=seeds, project_root=root)


def test_attempt_rows_publish_only_the_verified_identity(tmp_path: Path) -> None:
    _, plan, _ = support.synthetic_effective()
    identity = plan.runs[0].identity
    blobs = BlobStore(tmp_path / "blobs")
    with pytest.raises(CodeIdentityMismatchError):
        attempt_rows(
            blobs,
            identity=identity,
            attempt_number=1,
            engineering_status="failed",
            config_bytes=b"config",
            code_identity=CODE_IDENTITY_PREFIX + "1" * 64,
            failure_reason="worker exited with status 137",
        )
    assert not (tmp_path / "blobs").exists()
    rows = attempt_rows(
        blobs,
        identity=identity,
        attempt_number=1,
        engineering_status="failed",
        config_bytes=b"config",
        code_identity=current_code_identity(),
        failure_reason="worker exited with status 137",
    )
    attempt = rows["run_attempts"][0]
    assert attempt["attempt_id"] == attempt_key(identity, 1)
    assert attempt["code_identity"] == current_code_identity()
