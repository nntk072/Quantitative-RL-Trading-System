"""Unified local market data catalog for CSV and Parquet datasets with manifest verification."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from artifacts.invariants import require

_BAR_NAME_RE = re.compile(
    r"^(?P<symbol>[A-Za-z0-9._-]+)_(?P<tf>M1|M3|M5|M10|M15|M30|H1|H4|D1)(?:_|$)"
)
_SUPPORTED_SUFFIXES = frozenset({".csv", ".parquet"})


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """Metadata record for one discovered market-data file in the local catalog."""

    path: str
    symbol: str
    timeframe: str | None
    kind: str
    file_format: str
    size_bytes: int
    has_manifest: bool
    manifest_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the catalog entry to a JSON-compatible dictionary.

        Returns:
            Dictionary containing every catalog metadata field.
        """
        return asdict(self)


def _read_manifest_sha256(data_path: Path) -> tuple[bool, str | None]:
    """Read the SHA-256 digest from an adjacent ``.manifest.json`` file if present.

    Args:
        data_path: Path to the dataset file.

    Returns:
        Tuple of ``(has_manifest, sha256_or_none)``.
    """
    manifest_path = data_path.with_name(f"{data_path.name}.manifest.json")
    if not manifest_path.is_file():
        return False, None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        sha = payload.get("sha256") if isinstance(payload, dict) else None
        return True, str(sha) if isinstance(sha, str) and sha else None
    except Exception:
        return True, None


def _infer_entry_identity(file_name: str) -> tuple[str, str | None, str]:
    """Infer ``(symbol, timeframe, kind)`` from a canonical market-data filename.

    Args:
        file_name: Basename of the dataset file.

    Returns:
        Tuple of ``(symbol, timeframe_or_none, kind)``.
    """
    stem = Path(file_name).stem
    match = _BAR_NAME_RE.match(stem)
    if match is not None:
        return match.group("symbol"), match.group("tf"), "bars"
    if "tick" in stem.lower():
        symbol = stem.split("_", 1)[0]
        return symbol, None, "ticks"
    symbol = stem.split("_", 1)[0]
    return symbol, None, "unknown"


def scan_data_catalog(
    repo_root: Path,
    *,
    data_dir: str = "data",
    max_entries: int = 500,
) -> list[CatalogEntry]:
    """Scan a repository-confined directory for market-data CSV and Parquet files.

    Args:
        repo_root: Resolved repository root path.
        data_dir: Relative directory inside ``repo_root`` to scan.
        max_entries: Positive cap on returned entries.

    Returns:
        Deterministically sorted list of :class:`CatalogEntry` objects.

    Raises:
        InvariantViolationError: If ``data_dir`` escapes ``repo_root`` or ``max_entries <= 0``.
    """
    require(max_entries > 0, "max_entries must be positive", context={"max_entries": max_entries})
    root = repo_root.resolve()
    target = (root / data_dir).resolve()
    require(
        target.is_relative_to(root),
        "data_dir escapes repository root",
        context={"data_dir": data_dir},
    )
    if not target.exists():
        return []

    entries: list[CatalogEntry] = []
    for path in sorted(target.rglob("*")):
        if len(entries) >= max_entries:
            break
        if not path.is_file() or path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            continue
        symbol, timeframe, kind = _infer_entry_identity(resolved.name)
        has_manifest, sha256 = _read_manifest_sha256(resolved)
        entries.append(
            CatalogEntry(
                path=resolved.relative_to(root).as_posix(),
                symbol=symbol,
                timeframe=timeframe,
                kind=kind,
                file_format=resolved.suffix.lstrip(".").lower(),
                size_bytes=resolved.stat().st_size,
                has_manifest=has_manifest,
                manifest_sha256=sha256,
            )
        )
    return entries
