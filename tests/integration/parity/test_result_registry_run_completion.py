"""The registry computes the code identity of an attempt; a declared identity must match the tree.

The run-completion producer publishes one attempt without a caller-declared code identity. A
declared identity is still accepted, but only when it equals the source closure digest on disk, and
the stored row is the same either way, so existing record identities do not change.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from experiments.registry import queries
from experiments.registry.code_identity import (
    CODE_IDENTITY_PREFIX,
    CodeIdentityMismatchError,
    current_code_identity,
)
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.publish import attempt_rows, merge_rows, plan_rows, publish_rows
from experiments.registry.records import RegistryConflictError, RegistryLayout
from experiments.registry.run_completion import (
    record_run_attempt_started,
    record_run_attempt_terminal,
    record_run_completion,
)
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


def _publish_registered_run(layout: RegistryLayout) -> tuple[EffectiveVariant, RunIdentity]:
    """Publish the synthetic study design without creating an attempt."""
    families, plan, effective = support.synthetic_effective()
    publish_rows(
        layout,
        "planner",
        merge_rows(
            support.dataset_and_feature_rows(),
            plan_rows(families["families"], plan, effective, support.study_fields()),
        ),
    )
    variant = effective["shared"]
    return variant, variant.run_identity(1)


def test_started_attempt_is_visible_as_unresolved_before_completion(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _variant, identity = _publish_registered_run(layout)

    started = record_run_attempt_started(
        layout.root,
        identity=identity,
        attempt_number=1,
        invocation_config_bytes=b"config and CLI inputs",
        event_time_ns=100,
    )
    assert started.tables["run_attempt_events"][0]["engineering_status"] == "running"

    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        incomplete = queries.incomplete_attempts(con)
    finally:
        con.close()
    assert incomplete.rows == (
        (
            f"{identity.resume_id}/attempt-001",
            identity.run_id,
            "unresolved",
            "not_evaluated",
            "no terminal lifecycle event was recorded",
        ),
    )


def test_attempt_number_cannot_be_reused_after_a_durable_start(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _variant, identity = _publish_registered_run(layout)
    record_run_attempt_started(
        layout.root,
        identity=identity,
        attempt_number=1,
        invocation_config_bytes=b"first invocation",
        event_time_ns=100,
    )

    with pytest.raises(RegistryConflictError, match="retries need a new number"):
        record_run_attempt_started(
            layout.root,
            identity=identity,
            attempt_number=1,
            invocation_config_bytes=b"different invocation",
            event_time_ns=101,
        )


def test_terminal_attempt_event_is_ordered_idempotent_and_status_bound(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    _publish_registered_run(layout)
    record_run_attempt_started(
        layout.root,
        identity=identity,
        attempt_number=1,
        invocation_config_bytes=b"invocation",
        event_time_ns=100,
    )
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="interrupted",
        config_bytes=b"resolved config",
        failure_reason="allocation ended before the worker completed",
    )

    terminal = record_run_attempt_terminal(
        layout.root,
        identity=identity,
        attempt_number=1,
        engineering_status="interrupted",
        failure_reason="allocation ended before the worker completed",
        event_time_ns=200,
    )
    repeated = record_run_attempt_terminal(
        layout.root,
        identity=identity,
        attempt_number=1,
        engineering_status="interrupted",
        failure_reason="allocation ended before the worker completed",
        event_time_ns=300,
    )
    assert terminal.tables == repeated.tables

    with pytest.raises(RegistryConflictError, match="already ended differently"):
        record_run_attempt_terminal(
            layout.root,
            identity=identity,
            attempt_number=1,
            engineering_status="failed",
            failure_reason="different terminal state",
            event_time_ns=300,
        )

    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        events = con.execute(
            "SELECT phase, engineering_status, event_time_ns, attempt_config_sha256 "
            "FROM run_attempt_events ORDER BY phase"
        ).fetchall()
        attempt_row = con.execute(
            "SELECT config_sha256 FROM run_attempts WHERE attempt_id = ?",
            [f"{identity.resume_id}/attempt-001"],
        ).fetchone()
        assert attempt_row is not None
        attempt_config_sha256 = attempt_row[0]
    finally:
        con.close()
    assert events == [
        ("start", "running", 100, None),
        ("terminal", "interrupted", 200, attempt_config_sha256),
    ]
