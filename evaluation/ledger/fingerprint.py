"""Logical fingerprint of an episode ledger, independent of its chunk layout.

The fingerprint hashes the run-level fields and every logical row in table order.
It does not hash chunk files, chunk boundaries, or manifest formatting, so two
ledgers that hold the same rows in the same order have the same fingerprint even
when they were chunked differently. Compaction relies on this property. The
ledger identity, by contrast, pins the chunk bytes and changes with the layout.

This is a ledger-scoped fingerprint. It is not the repository-wide dataset
fingerprint of the ARTIFACT-STORE package, which depends on the DATA-SCHEMAS
contract and does not yet exist.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Final

from .reader import DEFAULT_BATCH_ROWS, EpisodeLedger
from .schema import LEDGER_SCHEMA_VERSION, LEDGER_TABLES, TABLE_SCHEMAS

FINGERPRINT_SCHEMA_VERSION: Final = "qrl.episode_ledger_fingerprint.v1"


def ledger_logical_fingerprint(
    ledger: EpisodeLedger, *, batch_rows: int = DEFAULT_BATCH_ROWS
) -> str:
    """Return the SHA-256 of the logical content of a verified ledger.

    Every table is streamed in full, so chunk checksums and index contiguity are
    verified as part of the fingerprint.

    Args:
        ledger: Opened ledger.
        batch_rows: Maximum rows decoded per batch.

    Returns:
        Lowercase hexadecimal SHA-256 digest.

    Raises:
        EpisodeLedgerError: If a chunk fails validation while being streamed.
    """
    digest = hashlib.sha256()
    spec = ledger.spec
    header: dict[str, Any] = {
        "fingerprint_schema": FINGERPRINT_SCHEMA_VERSION,
        "ledger_schema": LEDGER_SCHEMA_VERSION,
        "spec": {
            "initial_balance": spec.initial_balance,
            "periods_per_year": spec.periods_per_year,
            "n_sessions": spec.n_sessions,
            "n_breach_sessions": spec.n_breach_sessions,
            "breach_count": spec.breach_count,
            "completed_data_split": spec.completed_data_split,
            "account_state_trace_complete": spec.account_state_trace_complete,
        },
        "breach_events_recorded": ledger.breach_events_recorded,
        "trades_completion_marker_recorded": ledger.trades_completion_marker_recorded,
        "table_rows": dict(ledger.table_rows),
    }
    digest.update(_line(header))
    for name in LEDGER_TABLES:
        columns = TABLE_SCHEMAS[name].names
        digest.update(_line({"table": name}))
        for batch in ledger.iter_batches(name, batch_rows=batch_rows):
            for row in batch.to_pylist():
                digest.update(_line([row[column] for column in columns]))
    return digest.hexdigest()


def _line(payload: Any) -> bytes:
    """Serialize one logical record as a canonical JSON line.

    Args:
        payload: JSON-compatible value.

    Returns:
        UTF-8 bytes of the canonical line.
    """
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=True) + "\n"
    ).encode("utf-8")
