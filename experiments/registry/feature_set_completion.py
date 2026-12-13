"""Feature-set producer: register one feature set with the pipeline identity hash.

The digest is :func:`features.pipeline.feature_registry.code_identity`, the pipeline identity the
feature build already reports. Configuration is not part of it, so a configuration change to the
same code keeps the digest and is recorded by the study that uses the feature set.
"""

from __future__ import annotations

from pathlib import Path

from features.pipeline.feature_registry import code_identity

from .publish import publish_rows
from .records import Publication, RegistryLayout

FEATURE_SET_PRODUCER = "features.pipeline.feature_registry"


def record_feature_set(root: Path, *, feature_set_id: str, description: str) -> Publication:
    """Publish one feature set, carrying the current pipeline identity hash, into ``root``.

    Args:
        root: Registry root directory.
        feature_set_id: Non-empty identifier the studies refer to.
        description: Non-empty human-readable description.

    Returns:
        The publication that was stored.

    Raises:
        ValueError: If the identifier or the description is empty.
    """
    if not feature_set_id.strip():
        raise ValueError("feature_set_id must be non-empty")
    if not description.strip():
        raise ValueError("feature set description must be non-empty")
    row = {
        "feature_set_id": feature_set_id,
        "digest": code_identity(),
        "description": description,
    }
    return publish_rows(RegistryLayout(root), FEATURE_SET_PRODUCER, {"feature_sets": [row]})


__all__ = ["FEATURE_SET_PRODUCER", "record_feature_set"]
