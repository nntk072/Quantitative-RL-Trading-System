"""Provider-declared sequence continuity for normalized market events.

This module verifies continuity only when the feed contract explicitly declares
the sequence domain and reset epochs. It deliberately does not infer a reset
from a sequence decrease or a timestamp discontinuity.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

ContinuityStatus = Literal["verified_contiguous", "gap", "unknown"]


@dataclass(frozen=True, slots=True)
class SequenceObservation:
    """One normalized event's provider sequence identity."""

    source_id: str
    channel_id: str | None
    source_sequence: int | None
    event_index: int
    reset_epoch: str | None = None

    def __post_init__(self) -> None:
        """Reject malformed provider event identity values."""
        if not self.source_id.strip():
            raise ValueError("source_id is required")
        if self.channel_id is not None and not self.channel_id.strip():
            raise ValueError("channel_id must be non-empty when supplied")
        if self.source_sequence is not None and (
            type(self.source_sequence) is not int or self.source_sequence < 0
        ):
            raise ValueError("source_sequence must be a nonnegative integer or None")
        if type(self.event_index) is not int or self.event_index < 0:
            raise ValueError("event_index must be a nonnegative integer")
        if self.reset_epoch is not None and not self.reset_epoch.strip():
            raise ValueError("reset_epoch must be non-empty when supplied")


@dataclass(frozen=True, slots=True)
class SequenceDomainDeclaration:
    """Explicit sequence semantics declared by the selected provider feed contract."""

    source_id: str
    domain_id: str
    contiguous: bool
    reset_epochs: tuple[str, ...]
    repeated_sequence_expansion: bool = False
    declaration_sha256: str = ""
    event_epoch_by_index: tuple[tuple[int, str], ...] = ()
    scope: Literal["source", "channel"] | None = None

    def __post_init__(self) -> None:
        """Freeze declared collections and reject unsupported sequence semantics."""
        object.__setattr__(self, "reset_epochs", tuple(self.reset_epochs))
        object.__setattr__(
            self,
            "event_epoch_by_index",
            tuple((item[0], item[1]) for item in self.event_epoch_by_index),
        )
        if not self.source_id.strip() or not self.domain_id.strip():
            raise ValueError("source_id and domain_id are required")
        if type(self.contiguous) is not bool or type(self.repeated_sequence_expansion) is not bool:
            raise ValueError("sequence declaration flags must be booleans")
        if self.scope not in {"source", "channel"} and self.scope is not None:
            raise ValueError("sequence scope must be source or channel")
        if any(not isinstance(epoch, str) or not epoch.strip() for epoch in self.reset_epochs):
            raise ValueError("reset epochs must be non-empty strings")
        if len(set(self.reset_epochs)) != len(self.reset_epochs):
            raise ValueError("reset epochs must be unique")
        if any(
            type(index) is not int or index < 0 or epoch not in self.reset_epochs
            for index, epoch in self.event_epoch_by_index
        ):
            raise ValueError("event epoch mapping must use declared epochs and nonnegative indexes")
        if len({index for index, _ in self.event_epoch_by_index}) != len(self.event_epoch_by_index):
            raise ValueError("event epoch mapping indexes must be unique")
        if self.declaration_sha256 and not _sha256(self.declaration_sha256):
            raise ValueError("declaration_sha256 must be a lowercase SHA-256 digest")

    @property
    def content_sha256(self) -> str:
        """Return the canonical identity of the complete sequence declaration.

        Returns:
            Lowercase SHA-256 digest of the declaration payload.
        """
        payload = {
            "source_id": self.source_id,
            "domain_id": self.domain_id,
            "contiguous": self.contiguous,
            "reset_epochs": list(self.reset_epochs),
            "repeated_sequence_expansion": self.repeated_sequence_expansion,
            "declaration_sha256": self.declaration_sha256,
            "event_epoch_by_index": list(self.event_epoch_by_index),
            "scope": self.scope,
        }
        return _digest(payload)


@dataclass(frozen=True, slots=True)
class SequenceContinuityResult:
    """Content-bound result; ``unknown`` never means complete."""

    status: ContinuityStatus
    reason: str
    observation_sha256: str
    declaration_sha256: str | None
    gaps: tuple[tuple[str | None, int, int], ...] = ()
    result_sha256: str = ""
    declaration: SequenceDomainDeclaration | None = None

    def to_metadata(self) -> dict[str, object]:
        """Return the versioned manifest representation of this result.

        Returns:
            JSON-compatible mapping containing the result, hashes, gaps, and
            optional provider declaration.
        """
        return {
            "schema_version": "sequence-continuity-v1",
            "status": self.status,
            "reason": self.reason,
            "observation_sha256": self.observation_sha256,
            "declaration_sha256": self.declaration_sha256,
            "gaps": [list(gap) for gap in self.gaps],
            "result_sha256": self.result_sha256,
            "declaration": (
                None
                if self.declaration is None
                else {
                    "source_id": self.declaration.source_id,
                    "domain_id": self.declaration.domain_id,
                    "contiguous": self.declaration.contiguous,
                    "reset_epochs": list(self.declaration.reset_epochs),
                    "repeated_sequence_expansion": self.declaration.repeated_sequence_expansion,
                    "declaration_sha256": self.declaration.declaration_sha256,
                    "event_epoch_by_index": [
                        list(item) for item in self.declaration.event_epoch_by_index
                    ],
                    "scope": self.declaration.scope,
                }
            ),
        }


def validate_sequence_continuity_metadata(value: object) -> SequenceContinuityResult:
    """Parse and verify the self-contained result hash stored in a dataset manifest.

    Args:
        value: Decoded metadata value expected to match the sequence-continuity-v1 schema.

    Returns:
        The validated continuity result, including its optional declaration.
    """
    if not isinstance(value, dict) or value.get("schema_version") != "sequence-continuity-v1":
        raise ValueError("unsupported sequence continuity metadata")
    status = value.get("status")
    reason = value.get("reason")
    observation_hash = value.get("observation_sha256")
    declaration_hash = value.get("declaration_sha256")
    raw_gaps = value.get("gaps")
    result_hash = value.get("result_sha256")
    raw_declaration = value.get("declaration")
    if status not in {"verified_contiguous", "gap", "unknown"}:
        raise ValueError("invalid sequence continuity status")
    if status == "verified_contiguous":
        raise ValueError("verified continuity requires an authenticated provider contract verifier")
    if not isinstance(reason, str) or not reason:
        raise ValueError("sequence continuity reason is required")
    if not isinstance(observation_hash, str) or not _sha256(observation_hash):
        raise ValueError("invalid sequence observation hash")
    if declaration_hash is not None and (
        not isinstance(declaration_hash, str) or not _sha256(declaration_hash)
    ):
        raise ValueError("invalid sequence declaration hash")
    declaration = None
    if raw_declaration is not None:
        if not isinstance(raw_declaration, dict):
            raise ValueError("invalid sequence declaration")
        try:
            declaration = SequenceDomainDeclaration(
                source_id=raw_declaration["source_id"],
                domain_id=raw_declaration["domain_id"],
                contiguous=raw_declaration["contiguous"],
                reset_epochs=tuple(raw_declaration["reset_epochs"]),
                repeated_sequence_expansion=raw_declaration["repeated_sequence_expansion"],
                declaration_sha256=raw_declaration["declaration_sha256"],
                event_epoch_by_index=tuple(
                    (item[0], item[1]) for item in raw_declaration["event_epoch_by_index"]
                ),
                scope=raw_declaration["scope"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid sequence declaration") from exc
        if declaration.content_sha256 != declaration_hash:
            raise ValueError("sequence declaration hash mismatch")
    elif declaration_hash is not None:
        raise ValueError("sequence declaration evidence is missing")
    if not isinstance(raw_gaps, list):
        raise ValueError("sequence gaps must be a list")
    gaps: list[tuple[str | None, int, int]] = []
    for gap in raw_gaps:
        if (
            not isinstance(gap, list)
            or len(gap) != 3
            or (gap[0] is not None and not isinstance(gap[0], str))
            or type(gap[1]) is not int
            or type(gap[2]) is not int
            or gap[1] < 0
            or gap[2] < gap[1]
        ):
            raise ValueError("invalid sequence gap entry")
        gaps.append((gap[0], gap[1], gap[2]))
    body = {
        "status": status,
        "reason": reason,
        "observation_sha256": observation_hash,
        "declaration_sha256": declaration_hash,
        "gaps": tuple(gaps),
    }
    if not isinstance(result_hash, str) or result_hash != _digest(body):
        raise ValueError("sequence continuity result hash mismatch")
    return SequenceContinuityResult(
        status, reason, observation_hash, declaration_hash, tuple(gaps), result_hash, declaration
    )


def reconcile_sequence_continuity(
    observations: tuple[SequenceObservation, ...] | list[SequenceObservation],
    declaration: SequenceDomainDeclaration | None,
) -> SequenceContinuityResult:
    """Reconcile event sequence numbers under explicit provider-declared semantics.

    Observations and caller-supplied declaration metadata are content-bound, but
    no provider contract authenticator is currently registered. Consequently
    declared semantics cannot establish verified continuity; the result remains
    ``unknown`` until authenticated contract bytes can be checked.

    Args:
        observations: Normalized events in their supplied order.
        declaration: Provider-declared sequence semantics, or ``None`` when unavailable.

    Returns:
        Content-bound continuity status, reason, hashes, and any detected gaps.
    """
    rows = tuple(observations)
    payload = [asdict(row) for row in rows]
    observation_hash = _digest(payload)

    def result(
        status: ContinuityStatus,
        reason: str,
        gaps: tuple[tuple[str | None, int, int], ...] = (),
    ) -> SequenceContinuityResult:
        """Bind one reconciliation outcome to its observed and declared inputs.

        Args:
            status: Continuity outcome derived from the observations and declaration.
            reason: Stable explanation for the selected status.
            gaps: Detected channel and inclusive sequence-gap bounds.

        Returns:
            Result with hashes binding the outcome to the observations and declaration.
        """
        declaration_hash = declaration.content_sha256 if declaration else None
        body = {
            "status": status,
            "reason": reason,
            "observation_sha256": observation_hash,
            "declaration_sha256": declaration_hash,
            "gaps": gaps,
        }
        return SequenceContinuityResult(
            status, reason, observation_hash, declaration_hash, gaps, _digest(body), declaration
        )

    if not rows or any(row.source_sequence is None for row in rows):
        return result("unknown", "sequence_unavailable")
    if declaration is None:
        return result("unknown", "provider_sequence_domain_undeclared")
    return result("unknown", "authenticated_provider_contract_unavailable")


def _digest(value: object) -> str:
    """Hash a JSON-compatible continuity payload.

    Args:
        value: Canonicalizable declaration, observations, or result body.

    Returns:
        Lowercase SHA-256 hex digest.
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _sha256(value: str) -> bool:
    """Return whether a value has lowercase SHA-256 text form.

    Args:
        value: Candidate digest string.

    Returns:
        ``True`` when value contains exactly 64 lowercase hexadecimal characters.
    """
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


__all__ = [
    "SequenceContinuityResult",
    "SequenceDomainDeclaration",
    "SequenceObservation",
    "reconcile_sequence_continuity",
    "validate_sequence_continuity_metadata",
]
