from __future__ import annotations

from enum import StrEnum


class RetentionClass(StrEnum):
    """Retention policies for generated artifacts."""

    DISPOSABLE = "disposable"
    RUN_RETAINED = "run-retained"
    EVIDENCE_RETAINED = "evidence-retained"
    BASELINE_PROMOTABLE = "baseline-promotable"


def removable(retention: RetentionClass, *, referenced: bool) -> bool:
    """Return whether a cleanup pass may delete an artifact of this class.

    Only disposable artifacts that nothing references may be removed. Every other class is kept,
    whether or not it is referenced, until its own policy decides otherwise.

    Args:
        retention: The artifact's retention class.
        referenced: Whether any registry, manifest or run still names the artifact.

    Returns:
        True only for an unreferenced disposable artifact.
    """
    return retention is RetentionClass.DISPOSABLE and not referenced
