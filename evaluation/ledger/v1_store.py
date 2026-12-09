"""Verified sidecar store for the schema v1 tables of one committed episode ledger.

The committed ledger's manifest and table list are not changed by this module, so existing ledger
identities hold. The v1 tables sit beside the ledger as ``v1_tables.json``: one canonical JSON
document holding every row and the SHA-256 of each table's canonical bytes. Reading recomputes the
digests, refuses any mismatch, and runs :func:`reconcile` on the rows. Writing is refused when the
document already exists, so a sidecar is written once.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

from .v1_tables import (
    DecisionRow,
    EpisodeTables,
    ExitRow,
    FillRow,
    OrderRow,
    ReconciliationError,
    RiskRow,
    reconcile,
)

SIDECAR_NAME: Final[str] = "v1_tables.json"
SIDECAR_SCHEMA: Final[str] = "qrl.ledger_v1_tables.v1"
_ROW_TYPES: Final[dict[str, type]] = {
    "decisions": DecisionRow,
    "orders": OrderRow,
    "fills": FillRow,
    "risk": RiskRow,
    "exits": ExitRow,
}


def _canonical(rows: list[dict[str, Any]]) -> bytes:
    """Serialize rows canonically.

    Args:
        rows: JSON-compatible rows.

    Returns:
        UTF-8 JSON with sorted keys and no insignificant whitespace.
    """
    return json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_v1_tables(directory: str | Path, tables: EpisodeTables) -> Path:
    """Write the v1 tables of one episode beside its committed ledger.

    Args:
        directory: Existing committed ledger directory.
        tables: Rows to store. They are reconciled before anything is written.

    Returns:
        Path of the written sidecar document.

    Raises:
        FileExistsError: If the sidecar already exists.
        ReconciliationError: If the rows do not reconcile.
    """
    root = Path(directory)
    target = root / SIDECAR_NAME
    if target.exists():
        raise FileExistsError(f"v1 tables already written: {target}")
    counts = reconcile(tables)
    payload: dict[str, Any] = {"schema": SIDECAR_SCHEMA, "tables": {}}
    for name in _ROW_TYPES:
        rows = [asdict(row) for row in getattr(tables, name)]
        data = _canonical(rows)
        payload["tables"][name] = {
            "rows": counts[name],
            "sha256": hashlib.sha256(data).hexdigest(),
            "data": rows,
        }
    target.write_text(
        json.dumps(payload, sort_keys=True, indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )
    return target


def read_v1_tables(directory: str | Path) -> EpisodeTables:
    """Read and verify the v1 tables stored beside a committed ledger.

    Args:
        directory: Committed ledger directory.

    Returns:
        The verified, reconciled rows.

    Raises:
        ReconciliationError: If the document is missing, malformed, a digest differs, or the rows
            do not reconcile.
    """
    target = Path(directory) / SIDECAR_NAME
    if not target.is_file():
        raise ReconciliationError(f"no v1 tables beside the ledger: {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReconciliationError(f"v1 tables are not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != SIDECAR_SCHEMA:
        raise ReconciliationError("v1 tables document has the wrong schema")
    stored = payload.get("tables")
    if not isinstance(stored, dict) or set(stored) != set(_ROW_TYPES):
        raise ReconciliationError("v1 tables document must hold exactly the five tables")
    rebuilt: dict[str, tuple[Any, ...]] = {}
    for name, row_type in _ROW_TYPES.items():
        entry = stored[name]
        rows = entry.get("data")
        if not isinstance(rows, list):
            raise ReconciliationError(f"v1 table {name} has no data")
        digest = hashlib.sha256(_canonical(rows)).hexdigest()
        if digest != entry.get("sha256"):
            raise ReconciliationError(f"v1 table {name} digest does not match its rows")
        if len(rows) != entry.get("rows"):
            raise ReconciliationError(f"v1 table {name} row count does not match")
        try:
            rebuilt[name] = tuple(row_type(**row) for row in rows)
        except TypeError as exc:
            raise ReconciliationError(f"v1 table {name} has a malformed row: {exc}") from exc
    tables = EpisodeTables(
        decisions=rebuilt["decisions"],
        orders=rebuilt["orders"],
        fills=rebuilt["fills"],
        risk=rebuilt["risk"],
        exits=rebuilt["exits"],
    )
    reconcile(tables)
    return tables


__all__ = ["SIDECAR_NAME", "SIDECAR_SCHEMA", "read_v1_tables", "write_v1_tables"]
