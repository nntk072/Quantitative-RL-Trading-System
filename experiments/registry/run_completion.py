"""Run-completion producer: publish one experiment-run attempt to the result registry.

The experiment-run executor calls :func:`record_run_completion` when an attempt ends. The
publication holds the run's ``run_specs`` row and the attempt row, with its frozen configuration as
a blob. The code identity is computed by the registry from the source tree on disk, so the caller
declares no code identity.

Callers that need crash-visible lifecycle state write :func:`record_run_attempt_started` before
work and :func:`record_run_attempt_terminal` after it ends. Those append-only events distinguish an
unresolved start from a retained terminal attempt without replacing the canonical attempt row.

Only engineering state is recorded here. The scientific outcome stays ``not_evaluated``: an
evaluation is published separately from a committed episode ledger by
:func:`experiments.registry.publish.attempt_with_evaluation_rows`.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

from artifacts.atomic import lock_file_handle, unlock_file_handle
from artifacts.blobs import BlobStore
from training.configuration.variant_registry import EffectiveVariant, RunIdentity, attempt_key

from .code_identity import current_code_identity
from .publish import CONFIG_MEDIA_TYPE, _run_row, attempt_rows, merge_rows, publish_rows
from .records import (
    Publication,
    RegistryConflictError,
    RegistryLayout,
    list_publication_files,
    parse_publication,
    publication_from_rows,
)
from .schema import TERMINAL_ENGINEERING_STATUSES

RUN_COMPLETION_PRODUCER = "experiments.runs.execution"
SUCCEEDED = "succeeded"
ENDED_STATES = frozenset(TERMINAL_ENGINEERING_STATUSES)
ATTEMPT_LIFECYCLE_PRODUCER = "experiments.registry.attempt_lifecycle"


def _attempt_lifecycle_rows(
    layout: RegistryLayout,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read and validate canonical attempt and lifecycle rows.

    Args:
        layout: Registry whose immutable publications are inspected.

    Returns:
        Run-attempt rows and lifecycle-event rows in publication order.
    """
    attempts: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for digest, path in list_publication_files(layout):
        publication = parse_publication(path.read_bytes(), digest=digest)
        attempts.extend(publication.tables.get("run_attempts", ()))
        events.extend(publication.tables.get("run_attempt_events", ()))
    return attempts, events


def _attempt_lifecycle_lock(layout: RegistryLayout) -> TextIO:
    """Open and lock the lifecycle writer lock for one registry.

    Args:
        layout: Registry whose attempt events are being written.

    Returns:
        The open file handle held by the caller.

    Raises:
        RegistryConflictError: Another lifecycle writer holds the lock.
    """
    layout.root.mkdir(parents=True, exist_ok=True)
    lock_path = layout.root / "attempt-lifecycle.lock"
    descriptor = lock_path.open("a+")
    try:
        lock_file_handle(descriptor, non_blocking=True)
    except BlockingIOError as exc:
        descriptor.close()
        raise RegistryConflictError(
            "another attempt lifecycle writer holds the registry lock"
        ) from exc
    except BaseException:
        descriptor.close()
        raise
    return descriptor


def _close_attempt_lifecycle_lock(handle: TextIO) -> None:
    """Release an attempt lifecycle lock.

    Args:
        handle: Locked file handle.
    """
    try:
        unlock_file_handle(handle)
    finally:
        handle.close()


def record_run_attempt_started(
    root: Path,
    *,
    identity: RunIdentity,
    attempt_number: int,
    invocation_config_bytes: bytes,
    event_time_ns: int | None = None,
) -> Publication:
    """Durably register a unique attempt start before its work begins.

    Args:
        root: Canonical registry root.
        identity: Registered run identity.
        attempt_number: One-based attempt number. Each retry uses a new number.
        invocation_config_bytes: Exact config and selection inputs for the invocation.
        event_time_ns: Optional deterministic event time for tests.

    Returns:
        The immutable start-event publication.

    Raises:
        ValueError: If the attempt number or event time is invalid.
        RegistryConflictError: If this attempt number has already been used or another writer
            is publishing lifecycle state.
    """
    if type(attempt_number) is not int or attempt_number < 1:
        raise ValueError("attempt_number must be a positive integer")
    if not isinstance(invocation_config_bytes, bytes):
        raise TypeError("invocation_config_bytes must be bytes")
    occurred = time.time_ns() if event_time_ns is None else event_time_ns
    if type(occurred) is not int or occurred < 0:
        raise ValueError("event_time_ns must be a non-negative integer")

    layout = RegistryLayout(root)
    attempt_id = attempt_key(identity, attempt_number)
    descriptor = _attempt_lifecycle_lock(layout)
    try:
        attempts, events = _attempt_lifecycle_rows(layout)
        if any(row["attempt_id"] == attempt_id for row in attempts) or any(
            row["attempt_id"] == attempt_id for row in events
        ):
            raise RegistryConflictError(
                f"attempt {attempt_id} already has durable state; retries need a new number"
            )

        blobs = BlobStore(layout.blobs)
        config_ref = blobs.put_bytes(invocation_config_bytes, media_type=CONFIG_MEDIA_TYPE)
        config_path = blobs.verified_path(config_ref.sha256)
        code_identity = current_code_identity()
        event = {
            "attempt_id": attempt_id,
            "phase": "start",
            "run_id": identity.run_id,
            "resume_id": identity.resume_id,
            "attempt_number": attempt_number,
            "engineering_status": "running",
            "event_time_ns": occurred,
            "failure_reason": None,
            "invocation_config_sha256": config_ref.sha256,
            "attempt_config_sha256": None,
            "code_identity": code_identity,
        }
        rows = {
            "artifact_refs": [
                {
                    "sha256": config_ref.sha256,
                    "media_type": config_ref.media_type,
                    "size_bytes": config_path.stat().st_size,
                }
            ],
            "run_attempt_events": [event],
        }
        try:
            return publish_rows(layout, ATTEMPT_LIFECYCLE_PRODUCER, rows)
        except Exception:
            # A caller may see an exception after the immutable publication landed. Reuse it
            # only when every start field matches this invocation exactly.
            _, published_events = _attempt_lifecycle_rows(layout)
            if any(row == event for row in published_events):
                return publication_from_rows(ATTEMPT_LIFECYCLE_PRODUCER, rows)
            raise
    finally:
        _close_attempt_lifecycle_lock(descriptor)


def record_run_attempt_terminal(
    root: Path,
    *,
    identity: RunIdentity,
    attempt_number: int,
    engineering_status: str,
    failure_reason: str | None = None,
    event_time_ns: int | None = None,
) -> Publication:
    """Durably close an attempt that already has a start event.

    Args:
        root: Canonical registry root.
        identity: Registered run identity.
        attempt_number: One-based attempt number.
        engineering_status: Terminal engineering status.
        failure_reason: Required explanation for non-success statuses.
        event_time_ns: Optional deterministic event time for tests.

    Returns:
        The immutable terminal-event publication.

    Raises:
        ValueError: If status or event time is invalid.
        RegistryConflictError: If there is no compatible start, the attempt already ended
            differently, or another lifecycle writer holds the lock.
    """
    if type(attempt_number) is not int or attempt_number < 1:
        raise ValueError("attempt_number must be a positive integer")
    if engineering_status not in ENDED_STATES:
        raise ValueError(f"run attempt terminal state must be one of {sorted(ENDED_STATES)}")
    if engineering_status == SUCCEEDED and failure_reason is not None:
        raise ValueError("successful attempts cannot have a failure reason")
    if engineering_status != SUCCEEDED and not failure_reason:
        raise ValueError(f"{engineering_status} attempts need a failure reason")
    occurred = time.time_ns() if event_time_ns is None else event_time_ns
    if type(occurred) is not int or occurred < 0:
        raise ValueError("event_time_ns must be a non-negative integer")

    layout = RegistryLayout(root)
    attempt_id = attempt_key(identity, attempt_number)
    descriptor = _attempt_lifecycle_lock(layout)
    try:
        attempts, events = _attempt_lifecycle_rows(layout)
        start = next(
            (row for row in events if row["attempt_id"] == attempt_id and row["phase"] == "start"),
            None,
        )
        if start is None:
            raise RegistryConflictError(f"attempt {attempt_id} has no durable start event")
        if start["run_id"] != identity.run_id or start["resume_id"] != identity.resume_id:
            raise RegistryConflictError(f"attempt {attempt_id} start identity differs from caller")
        terminal = next(
            (
                row
                for row in events
                if row["attempt_id"] == attempt_id and row["phase"] == "terminal"
            ),
            None,
        )
        existing_attempt = next((row for row in attempts if row["attempt_id"] == attempt_id), None)
        if (
            existing_attempt is not None
            and existing_attempt["engineering_status"] != engineering_status
        ):
            raise RegistryConflictError(
                f"attempt {attempt_id} already ended differently from its registered attempt"
            )
        if existing_attempt is not None and existing_attempt["failure_reason"] != failure_reason:
            raise RegistryConflictError(
                f"attempt {attempt_id} already ended differently from its registered attempt"
            )
        if terminal is not None:
            for field in (
                "run_id",
                "resume_id",
                "attempt_number",
                "invocation_config_sha256",
                "code_identity",
            ):
                if terminal[field] != start[field]:
                    raise RegistryConflictError(
                        f"attempt {attempt_id} terminal event disagrees with its start event"
                    )
            if terminal["event_time_ns"] < start["event_time_ns"]:
                raise RegistryConflictError(
                    f"attempt {attempt_id} terminal event precedes its start event"
                )
            if (
                terminal["engineering_status"] == engineering_status
                and terminal["failure_reason"] == failure_reason
                and terminal["attempt_config_sha256"]
                == (existing_attempt["config_sha256"] if existing_attempt is not None else None)
            ):
                return publication_from_rows(
                    ATTEMPT_LIFECYCLE_PRODUCER, {"run_attempt_events": [terminal]}
                )
            raise RegistryConflictError(f"attempt {attempt_id} already ended differently")

        if occurred < start["event_time_ns"]:
            raise ValueError("terminal event time cannot precede the start event")
        event = {
            **start,
            "phase": "terminal",
            "engineering_status": engineering_status,
            "event_time_ns": occurred,
            "failure_reason": failure_reason,
            "attempt_config_sha256": (
                existing_attempt["config_sha256"] if existing_attempt is not None else None
            ),
        }
        rows = {"run_attempt_events": [event]}
        try:
            return publish_rows(layout, ATTEMPT_LIFECYCLE_PRODUCER, rows)
        except Exception:
            _, published_events = _attempt_lifecycle_rows(layout)
            durable = next(
                (
                    row
                    for row in published_events
                    if row["attempt_id"] == attempt_id and row["phase"] == "terminal"
                ),
                None,
            )
            if durable is not None and (
                durable["engineering_status"] == engineering_status
                and durable["failure_reason"] == failure_reason
                and durable["attempt_config_sha256"] == event["attempt_config_sha256"]
            ):
                return publication_from_rows(ATTEMPT_LIFECYCLE_PRODUCER, rows)
            raise
    finally:
        _close_attempt_lifecycle_lock(descriptor)


def record_run_completion(
    root: Path,
    *,
    effective: EffectiveVariant,
    identity: RunIdentity,
    attempt_number: int,
    engineering_status: str,
    config_bytes: bytes,
    failure_reason: str | None = None,
) -> Publication:
    """Write the completion publication of one attempt into the registry at ``root``.

    Args:
        root: Registry root directory; created by the first publication.
        effective: Effective variant that produced the run.
        identity: Registry identity of the run, including its resume identity.
        attempt_number: One-based attempt number.
        engineering_status: Terminal engineering state of the attempt.
        config_bytes: Frozen configuration of the run, stored as a blob.
        failure_reason: Reason text, required unless the attempt succeeded.

    Returns:
        The publication that was stored.

    Raises:
        ValueError: If the engineering state is not terminal or a failure has no reason.
        RegistryIntegrityError: If the rows fail the registry's checks.
    """
    if engineering_status not in ENDED_STATES:
        raise ValueError(f"run completion needs a terminal state, got {engineering_status!r}")
    if engineering_status != SUCCEEDED and not failure_reason:
        raise ValueError(f"{engineering_status} attempts need a failure reason")
    layout = RegistryLayout(root)
    blobs = BlobStore(layout.blobs)
    attempt = attempt_rows(
        blobs,
        identity=identity,
        attempt_number=attempt_number,
        engineering_status=engineering_status,
        config_bytes=config_bytes,
        failure_reason=None if engineering_status == SUCCEEDED else failure_reason,
    )
    run_specs: Mapping[str, list[dict[str, object]]] = {
        "run_specs": [_run_row(identity, [effective.name], {effective.name: effective})]
    }
    return publish_rows(layout, RUN_COMPLETION_PRODUCER, merge_rows(attempt, run_specs))


__all__ = [
    "ATTEMPT_LIFECYCLE_PRODUCER",
    "RUN_COMPLETION_PRODUCER",
    "record_run_attempt_started",
    "record_run_attempt_terminal",
    "record_run_completion",
]
