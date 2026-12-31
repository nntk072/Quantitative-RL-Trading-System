"""Sequence metadata must preserve declarations and reject unbound evidence."""

from __future__ import annotations

from typing import Any

import pytest

from market_data.sequence_continuity import (
    SequenceDomainDeclaration,
    SequenceObservation,
    reconcile_sequence_continuity,
    validate_sequence_continuity_metadata,
)


def _metadata() -> dict[str, Any]:
    declaration = SequenceDomainDeclaration(
        "feed", "domain", True, ("epoch",), event_epoch_by_index=((0, "epoch"),), scope="channel"
    )
    result = reconcile_sequence_continuity(
        [SequenceObservation("feed", "book", 1, 0, "epoch")], declaration
    )
    return result.to_metadata()


def test_declared_metadata_round_trips_without_claiming_verified_continuity() -> None:
    metadata = _metadata()
    result = validate_sequence_continuity_metadata(metadata)
    assert result.status == "unknown"
    assert result.declaration is not None
    assert result.declaration.content_sha256 == metadata["declaration_sha256"]
    assert result.to_metadata() == metadata


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", "other", "unsupported"),
        ("status", "invalid", "status"),
        ("reason", "", "reason"),
        ("observation_sha256", "bad", "observation hash"),
        ("declaration_sha256", "bad", "declaration hash"),
        ("declaration", [], "declaration"),
        ("gaps", "bad", "gaps must"),
        ("gaps", [[None, 4, 3]], "gap entry"),
        ("result_sha256", "0" * 64, "result hash mismatch"),
    ],
)
def test_sequence_metadata_rejects_malformed_or_modified_fields(
    field: str, value: Any, message: str
) -> None:
    metadata = _metadata()
    metadata[field] = value
    with pytest.raises(ValueError, match=message):
        validate_sequence_continuity_metadata(metadata)


def test_sequence_metadata_rejects_missing_or_changed_declaration() -> None:
    metadata = _metadata()
    metadata["declaration"]["domain_id"] = "other"
    with pytest.raises(ValueError, match="declaration hash mismatch"):
        validate_sequence_continuity_metadata(metadata)
    metadata["declaration"] = None
    with pytest.raises(ValueError, match="declaration evidence is missing"):
        validate_sequence_continuity_metadata(metadata)
