"""Run-completion producer: publish one experiment-run attempt to the result registry.

The experiment-run executor calls :func:`record_run_completion` when an attempt ends. The
publication holds the run's ``run_specs`` row and the attempt row, with its frozen configuration as
a blob. The code identity is computed by the registry from the source tree on disk, so the caller
declares no code identity.

Only engineering state is recorded here. The scientific outcome stays ``not_evaluated``: an
evaluation is published separately from a committed episode ledger by
:func:`experiments.registry.publish.attempt_with_evaluation_rows`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from artifacts.blobs import BlobStore
from training.configuration.variant_registry import EffectiveVariant, RunIdentity

from .publish import _run_row, attempt_rows, merge_rows, publish_rows
from .records import Publication, RegistryLayout

RUN_COMPLETION_PRODUCER = "experiments.runs.execution"
SUCCEEDED = "succeeded"
ENDED_STATES = frozenset({"succeeded", "failed", "interrupted", "blocked"})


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


__all__ = ["RUN_COMPLETION_PRODUCER", "record_run_completion"]
