"""Recompute an episode evaluation from an episode ledger retained as content-addressed blobs.

Reanalysis restores the committed ledger from its blob index. The restore verifies every
chunk, the manifest identity, and the logical fingerprint, and it removes the destination
when any check fails. The ledger engine then evaluates the restored directory. No model is
loaded and nothing is retrained, so the record depends only on the retained ledger bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from artifacts.blobs import BlobStore
from evaluation.ledger import (
    EvaluationRecord,
    evaluate_episode_ledger,
    read_ledger_blob_index,
    restore_ledger_from_blobs,
)


@dataclass(frozen=True)
class LedgerReanalysis:
    """Outcome of recomputing one episode from its retained ledger.

    Attributes:
        index_sha256: Blob name of the index that identifies the retained ledger.
        ledger_identity: SHA-256 of the restored ledger manifest.
        fingerprint: Logical fingerprint verified against the index during the restore.
        record: Evaluation record recomputed from the restored ledger.
    """

    index_sha256: str
    ledger_identity: str
    fingerprint: str
    record: EvaluationRecord


def reanalyze_retained_ledger(
    index_sha256: str, store: BlobStore, destination: str | Path
) -> LedgerReanalysis:
    """Restore a retained ledger into a new directory and evaluate it.

    Args:
        index_sha256: Digest of the ledger index blob.
        store: Blob store that holds the ledger objects.
        destination: New or empty directory to create for the restored ledger.

    Returns:
        The recomputed record together with the identities it was computed from.

    Raises:
        ArtifactChecksumError: A stored object does not match its digest.
        EpisodeLedgerError: The restored ledger fails validation.
    """
    restored = restore_ledger_from_blobs(index_sha256, store, destination)
    index = read_ledger_blob_index(index_sha256, store)
    record = evaluate_episode_ledger(restored.directory)
    return LedgerReanalysis(
        index_sha256=index_sha256,
        ledger_identity=restored.identity,
        fingerprint=index.fingerprint,
        record=record,
    )
