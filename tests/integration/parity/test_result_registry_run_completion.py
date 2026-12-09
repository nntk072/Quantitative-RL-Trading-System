"""The registry computes the code identity of an attempt; a declared identity must match the tree.

The run-completion producer publishes one attempt without a caller-declared code identity. A
declared identity is still accepted, but only when it equals the source closure digest on disk, and
the stored row is the same either way, so existing record identities do not change.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from experiments.registry.code_identity import (
    CODE_IDENTITY_PREFIX,
    CodeIdentityMismatchError,
    current_code_identity,
)
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.publish import attempt_rows
from experiments.registry.records import RegistryLayout
from experiments.registry.run_completion import record_run_completion
from tests.integration.parity import result_registry_support as support
from training.configuration.variant_registry import EffectiveVariant, RunIdentity


@pytest.fixture
def run() -> tuple[EffectiveVariant, RunIdentity]:
    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    return variant, variant.run_identity(1)


def test_computed_code_identity_is_the_source_closure_digest(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    _variant, identity = run
    blobs = BlobStore(RegistryLayout(tmp_path / "registry").blobs)

    rows = attempt_rows(
        blobs,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )

    stored = rows["run_attempts"][0]["code_identity"]
    assert stored == current_code_identity()
    assert stored.startswith(CODE_IDENTITY_PREFIX)


def test_a_matching_declared_identity_stores_the_same_row_as_the_computed_one(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    _variant, identity = run
    blobs = BlobStore(RegistryLayout(tmp_path / "registry").blobs)

    computed = attempt_rows(
        blobs,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )
    declared = attempt_rows(
        blobs,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
        code_identity=current_code_identity(),
    )

    assert computed == declared


def test_a_declared_identity_that_differs_from_the_tree_is_refused(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    _variant, identity = run
    blobs = BlobStore(RegistryLayout(tmp_path / "registry").blobs)

    with pytest.raises(CodeIdentityMismatchError):
        attempt_rows(
            blobs,
            identity=identity,
            attempt_number=1,
            engineering_status="succeeded",
            config_bytes=b"{}",
            code_identity=CODE_IDENTITY_PREFIX + "0" * 64,
        )


def test_failed_completion_needs_a_reason_and_a_terminal_state(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    variant, identity = run
    root = tmp_path / "registry"

    with pytest.raises(ValueError, match="need a failure reason"):
        record_run_completion(
            root,
            effective=variant,
            identity=identity,
            attempt_number=1,
            engineering_status="failed",
            config_bytes=b"{}",
        )
    with pytest.raises(ValueError, match="terminal state"):
        record_run_completion(
            root,
            effective=variant,
            identity=identity,
            attempt_number=1,
            engineering_status="running",
            config_bytes=b"{}",
        )


def test_completion_publications_rebuild_into_a_read_model_with_the_run(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="interrupted",
        config_bytes=b'{"job": "a"}',
        failure_reason="controller ended while the worker was active",
    )
    report = rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        status = con.execute(
            "SELECT engineering_status, failure_reason FROM run_attempts"
        ).fetchall()
        runs = con.execute("SELECT run_id, variant_names FROM run_specs").fetchall()
    finally:
        con.close()

    assert report.row_counts["run_attempts"] == 1
    assert status == [("interrupted", "controller ended while the worker was active")]
    assert runs == [(identity.run_id, '["shared"]')]
