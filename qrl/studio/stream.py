"""Server-Sent Events (SSE) formatting and side-by-side run comparison helpers."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .telemetry import load_training_run_telemetry


def format_sse_event(event_name: str, data: Mapping[str, Any]) -> bytes:
    """Encode a JSON payload as a standard Server-Sent Events (SSE) UTF-8 frame.

    Args:
        event_name: Logical event name emitted in the ``event:`` field.
        data: JSON-serializable mapping emitted in the ``data:`` field.

    Returns:
        UTF-8 encoded SSE frame terminated by a blank line.
    """
    encoded = json.dumps(dict(data), sort_keys=True, separators=(",", ":"))
    return f"event: {event_name}\ndata: {encoded}\n\n".encode()


def compare_training_runs(
    repo_root: Path,
    run_rel_paths: Sequence[str],
) -> dict[str, Any]:
    """Build a side-by-side comparison table across multiple runs under ``outputs/``.

    Preserves incomplete, failed, or no-reward runs honestly without filtering or
    coercing missing metrics to zero.

    Args:
        repo_root: Resolved repository root path.
        run_rel_paths: Relative run directory paths under ``outputs/``.

    Returns:
        Dictionary with ``runs``, structured ``rows``, ``curves``, and protocol warnings.
    """
    from .governance import compare_studio_runs, inspect_run_governance

    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    protocols: set[str] = set()
    for rel in run_rel_paths:
        cleaned = rel.strip()
        if not cleaned:
            continue
        governance = inspect_run_governance(repo_root, cleaned)
        try:
            detail = load_training_run_telemetry(repo_root, cleaned)
        except (OSError, UnicodeError, ValueError):
            detail = {
                "path": governance["rel_path"],
                "series": {"rewards": [], "steps": []},
                "manifest": {},
                "metrics": {},
            }
        rewards = detail["series"]["rewards"]
        steps = detail["series"]["steps"]
        manifest = detail["manifest"] if isinstance(detail["manifest"], dict) else {}
        protocol = str(manifest.get("protocol_id") or manifest.get("variant") or "unknown")
        if governance["validity"] == "valid":
            try:
                document = json.loads(
                    (repo_root / governance["rel_path"] / "run_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                parts = [
                    document.get(key)
                    for key in ("training_protocol", "execution_protocol", "metrics_protocol")
                ]
                if all(isinstance(part, dict) and part for part in parts):
                    protocol = hashlib.sha256(
                        json.dumps(
                            parts, sort_keys=True, separators=(",", ":"), allow_nan=False
                        ).encode()
                    ).hexdigest()
            except (OSError, UnicodeError, ValueError):
                protocol = "unknown"
        protocols.add(protocol)
        rows.append(
            {
                "path": detail["path"],
                "points": len(rewards),
                "last_step": steps[-1] if steps else None,
                "last_reward": rewards[-1] if rewards else None,
                "best_reward": max(rewards) if rewards else None,
                "metrics": detail["metrics"],
                "has_manifest": bool(manifest),
                "protocol": protocol,
                "evidence_role": governance["evidence_role"],
                "validity": governance["validity"],
                "selection_blocked": governance["selection_blocked"],
            }
        )
        if rewards:
            step_stride = max(1, len(rewards) // 80)
            curves.append(
                {
                    "path": detail["path"],
                    "steps": steps[::step_stride],
                    "rewards": rewards[::step_stride],
                }
            )

    paths = [row["path"] for row in rows]
    comparison = compare_studio_runs(repo_root, paths) if len(paths) >= 2 else None
    compatible = bool(
        comparison
        and comparison["selection_allowed"]
        and len(protocols) == 1
        and "unknown" not in protocols
        and not any(row["selection_blocked"] for row in rows)
    )

    metric_names = [
        "last_reward",
        "best_reward",
        "sharpe_ratio",
        "total_return_pct",
        "max_drawdown_pct",
        "win_rate",
    ]
    table_rows: list[dict[str, Any]] = []
    for name in metric_names:
        values: dict[str, Any] = {}
        numeric_candidates: list[tuple[str, float]] = []
        for row in rows:
            raw_val: Any
            if name in ("last_reward", "best_reward"):
                raw_val = row.get(name)
            else:
                metrics_map = row.get("metrics")
                raw_val = metrics_map.get(name) if isinstance(metrics_map, dict) else None
            if type(raw_val) in (int, float) and math.isfinite(raw_val):
                values[row["path"]] = float(raw_val)
                numeric_candidates.append((row["path"], float(raw_val)))
            else:
                values[row["path"]] = None
        best_path: str | None = None
        if numeric_candidates and compatible:
            if name == "max_drawdown_pct":
                best_path = min(numeric_candidates, key=lambda x: abs(x[1]))[0]
            else:
                best_path = max(numeric_candidates, key=lambda x: x[1])[0]
        table_rows.append({"metric": name, "values": values, "best_run_path": best_path})

    protocol_warnings: list[str] = []
    if len(protocols) > 1:
        protocol_warnings.append(
            f"Mixed protocols/variants detected ({', '.join(sorted(protocols))}); compare with caution."
        )
    if not compatible:
        protocol_warnings.append("Selection blocked by missing, locked or incompatible provenance.")
    return {
        "runs": rows,
        "table_rows": table_rows,
        "curves": curves,
        "protocol_compatible": compatible,
        "protocol_warnings": protocol_warnings,
    }
