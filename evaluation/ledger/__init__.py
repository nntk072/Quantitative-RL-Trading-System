"""Chunked episode-ledger reader, writer, and the offline evaluation engine."""

from .batch import MAX_EVALUATION_WORKERS, evaluate_episode_ledgers
from .blobs import (
    BlobChunk,
    LedgerBlobIndex,
    read_ledger_blob_index,
    restore_ledger_from_blobs,
    store_ledger_blobs,
)
from .compaction import CompactionReport, compact_episode_ledger
from .engine import evaluate_episode_ledger
from .fingerprint import ledger_logical_fingerprint
from .legacy import convert_legacy_run_artifacts
from .reader import EpisodeLedger, LedgerChunk, open_episode_ledger
from .reconciliation import (
    LedgerReconciliation,
    ShadowExecutionComparison,
    ShadowExecutionEvent,
    ShadowExecutionProvenance,
    ShadowExecutionReconciliation,
    build_shadow_discrepancy_report,
    reconcile_ledger_with_account_trace,
    reconcile_shadow_executions,
)
from .record import (
    ENGINE_VERSION,
    RECORD_SCHEMA_VERSION,
    EpisodeMetrics,
    EvaluationRecord,
    OutcomeStatus,
)
from .schema import (
    LEDGER_SCHEMA_VERSION,
    TRADES_COMPLETION_MARKER_KEY,
    EpisodeLedgerError,
    EpisodeLedgerSpec,
)
from .writer import write_episode_ledger

__all__ = [
    "ENGINE_VERSION",
    "LEDGER_SCHEMA_VERSION",
    "MAX_EVALUATION_WORKERS",
    "RECORD_SCHEMA_VERSION",
    "TRADES_COMPLETION_MARKER_KEY",
    "BlobChunk",
    "CompactionReport",
    "EpisodeLedger",
    "EpisodeLedgerError",
    "EpisodeLedgerSpec",
    "EpisodeMetrics",
    "EvaluationRecord",
    "LedgerBlobIndex",
    "LedgerChunk",
    "LedgerReconciliation",
    "ShadowExecutionComparison",
    "ShadowExecutionEvent",
    "ShadowExecutionProvenance",
    "ShadowExecutionReconciliation",
    "build_shadow_discrepancy_report",
    "OutcomeStatus",
    "compact_episode_ledger",
    "convert_legacy_run_artifacts",
    "evaluate_episode_ledger",
    "evaluate_episode_ledgers",
    "ledger_logical_fingerprint",
    "open_episode_ledger",
    "read_ledger_blob_index",
    "reconcile_ledger_with_account_trace",
    "reconcile_shadow_executions",
    "restore_ledger_from_blobs",
    "store_ledger_blobs",
    "write_episode_ledger",
]
