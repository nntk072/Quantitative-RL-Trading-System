"""Reusable validation for evidence-gated experiment-run admission records."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def validate_admission_receipt(
    receipt_path: Path,
    *,
    expected_identity: Mapping[str, Any],
    required_gates: Mapping[str, str | Sequence[str]],
    evidence_root: Path | None = None,
) -> dict[str, Any]:
    """Return the receipt's validated metadata only when its identity, gate statuses, and evidence all match.

    Args:
        receipt_path: Path to the admission receipt JSON file.
        expected_identity: Registered checkpoint identity expected by the caller.
        required_gates: Mapping from gate name to the status or statuses it must have.
        evidence_root: Directory against which relative evidence paths are resolved, or ``None``.

    Returns:
        The receipt's validated metadata required by the caller.

    Raises:
        ValueError: When the receipt is not admitted, its schema or identity does not match, a required gate is not admitted,
            or its evidence is missing, unavailable, or has a different SHA-256.
    """
    try:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"admission receipt is unavailable: {receipt_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"admission receipt is invalid: {receipt_path}") from exc

    if not isinstance(receipt, dict):
        raise ValueError("admission receipt must contain a JSON object")
    if receipt.get("schema_version") != "run-admission-v1":
        raise ValueError("unsupported admission receipt schema")
    if receipt.get("status") != "ADMITTED":
        raise ValueError("admission receipt is not admitted")

    identity = receipt.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("admission receipt lacks an identity object")
    if not expected_identity or any(value is None for value in expected_identity.values()):
        raise ValueError("expected run identity is incomplete")
    for key, expected in expected_identity.items():
        if identity.get(key) != expected:
            raise ValueError(f"admission receipt identity mismatch: {key}")

    gates = receipt.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("admission receipt lacks a gate status object")
    if not required_gates:
        raise ValueError("admission requires at least one registered gate")
    for gate, expected_status in required_gates.items():
        allowed_statuses = (
            (expected_status,) if isinstance(expected_status, str) else tuple(expected_status)
        )
        if not allowed_statuses or gates.get(gate) not in allowed_statuses:
            raise ValueError(f"admission gate not admitted: {gate}")

    evidence = receipt.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("admission receipt lacks gate evidence")
    root = Path(evidence_root) if evidence_root is not None else Path(receipt_path).parent
    for gate in required_gates:
        item = evidence.get(gate)
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            raise ValueError(f"admission evidence is missing: {gate}")
        evidence_path = Path(str(item["path"]))
        if not evidence_path.is_absolute():
            evidence_path = root / evidence_path
        try:
            digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"admission evidence is unavailable: {gate}") from exc
        if digest != item["sha256"]:
            raise ValueError(f"admission evidence hash mismatch: {gate}")
    return receipt
