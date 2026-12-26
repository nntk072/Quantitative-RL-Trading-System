"""Synthetic contracts for provider-declared event sequence continuity."""

from __future__ import annotations

from typing import Literal

from market_data.sequence_continuity import (
    SequenceDomainDeclaration,
    SequenceObservation,
    reconcile_sequence_continuity,
    validate_sequence_continuity_metadata,
)


def _row(
    sequence: int | None,
    *,
    channel: str | None = "trades",
    epoch: str | None = "e1",
    index: int = 0,
) -> SequenceObservation:
    return SequenceObservation("synthetic", channel, sequence, index, epoch)


def _declaration(
    *,
    epochs: tuple[str, ...] = ("e1",),
    repeats: bool = False,
    indexes: tuple[int, ...] = (0,),
    scope: Literal["source", "channel"] | None = "channel",
) -> SequenceDomainDeclaration:
    mapping = tuple((index, epochs[0]) for index in indexes)
    return SequenceDomainDeclaration(
        "synthetic",
        "synthetic-contiguous-domain-v1",
        True,
        epochs,
        repeats,
        declaration_sha256="a" * 64,
        event_epoch_by_index=mapping,
        scope=scope,
    )


def test_declared_ordered_sequences_are_content_bound_and_idempotent() -> None:
    rows = (_row(10, index=1), _row(11, index=2), _row(12, index=3))
    declaration = _declaration(indexes=(1, 2, 3))

    first = reconcile_sequence_continuity(rows, declaration)
    replay = reconcile_sequence_continuity(rows, declaration)

    assert first.status == "unknown"
    assert first.reason == "authenticated_provider_contract_unavailable"
    assert first.result_sha256 == replay.result_sha256
    assert len(first.result_sha256) == 64


def test_declared_gap_is_not_complete() -> None:
    result = reconcile_sequence_continuity(
        (_row(10), _row(12, index=2)), _declaration(indexes=(0, 2))
    )

    assert result.status == "unknown"
    assert result.gaps == ()


def test_sequence_decrease_without_explicit_epoch_is_unknown() -> None:
    rows = (_row(10, epoch=None), _row(1, epoch=None, index=2))

    result = reconcile_sequence_continuity(rows, _declaration())

    assert result.status == "unknown"
    assert result.reason == "authenticated_provider_contract_unavailable"


def test_missing_scope_or_channel_scope_with_null_channel_is_unknown() -> None:
    rows = (_row(1, index=0), _row(2, index=1, channel=None))
    missing_scope = _declaration(indexes=(0, 1), scope=None)
    channel_scope = _declaration(indexes=(0, 1), scope="channel")

    assert reconcile_sequence_continuity(rows, missing_scope).status == "unknown"
    assert reconcile_sequence_continuity(rows, channel_scope).reason == (
        "authenticated_provider_contract_unavailable"
    )


def test_reset_epoch_mapping_must_bind_every_event() -> None:
    rows = (_row(1, index=0), _row(2, index=1))
    declaration = _declaration(indexes=(0,))

    assert reconcile_sequence_continuity(rows, declaration).reason == (
        "authenticated_provider_contract_unavailable"
    )


def test_arrival_order_decrease_is_not_hidden_by_sequence_sorting() -> None:
    rows = (_row(9, index=0), _row(2, index=1))
    declaration = _declaration(indexes=(0, 1))

    assert reconcile_sequence_continuity(rows, declaration).reason == (
        "authenticated_provider_contract_unavailable"
    )


def test_explicit_reset_epochs_are_separate_domains() -> None:
    rows = (_row(10, epoch="e1"), _row(1, epoch="e2", index=2))

    result = reconcile_sequence_continuity(
        rows,
        SequenceDomainDeclaration(
            "synthetic",
            "synthetic-contiguous-domain-v1",
            True,
            ("e1", "e2"),
            declaration_sha256="a" * 64,
            event_epoch_by_index=((0, "e1"), (2, "e2")),
            scope="channel",
        ),
    )

    assert result.status == "unknown"


def test_channels_are_reconciled_independently() -> None:
    rows = (_row(1, channel="trades"), _row(1, channel="depth", index=2))

    result = reconcile_sequence_continuity(rows, _declaration(indexes=(0, 2)))

    assert result.status == "unknown"


def test_missing_ohlcv_sequence_remains_unknown() -> None:
    result = reconcile_sequence_continuity((_row(None, channel=None),), _declaration())

    assert result.status == "unknown"
    assert result.reason == "sequence_unavailable"


def test_repeated_sequence_requires_declared_expansion_semantics() -> None:
    rows = (_row(7, index=1), _row(7, index=2))

    assert reconcile_sequence_continuity(rows, _declaration(indexes=(1, 2))).status == "unknown"
    assert (
        reconcile_sequence_continuity(rows, _declaration(repeats=True, indexes=(1, 2))).status
        == "unknown"
    )


def test_result_identity_changes_with_rows_or_declaration() -> None:
    rows = (_row(1), _row(2, index=2))
    result = reconcile_sequence_continuity(rows, _declaration(indexes=(0, 2)))
    changed_row = reconcile_sequence_continuity(
        (_row(1), _row(3, index=2)), _declaration(indexes=(0, 2))
    )
    changed_declaration = reconcile_sequence_continuity(
        rows, _declaration(epochs=("e2",), indexes=(0, 2))
    )

    assert result.observation_sha256 != changed_row.observation_sha256
    assert result.result_sha256 != changed_row.result_sha256
    assert result.observation_sha256 == changed_declaration.observation_sha256
    assert result.declaration_sha256 != changed_declaration.declaration_sha256
    assert result.result_sha256 != changed_declaration.result_sha256


def test_missing_provider_declaration_hash_cannot_verify_continuity() -> None:
    rows = (_row(1, index=0), _row(2, index=1))
    declaration = SequenceDomainDeclaration(
        "synthetic",
        "synthetic-contiguous-domain-v1",
        True,
        ("e1",),
        event_epoch_by_index=((0, "e1"), (1, "e1")),
        scope="channel",
    )

    result = reconcile_sequence_continuity(rows, declaration)

    assert result.status == "unknown"
    assert result.reason == "authenticated_provider_contract_unavailable"


def test_caller_supplied_declaration_self_hash_cannot_claim_verified_continuity() -> None:
    result = reconcile_sequence_continuity(
        (_row(1, index=0), _row(2, index=1)), _declaration(indexes=(0, 1))
    )
    assert result.status == "unknown"
    assert result.reason == "authenticated_provider_contract_unavailable"

    forged = result.to_metadata()
    forged["status"] = "verified_contiguous"
    import pytest

    with pytest.raises(ValueError, match="authenticated provider contract verifier"):
        validate_sequence_continuity_metadata(forged)
