"""Verification of the locally installed Studio frontend bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

BUNDLE_VERSION = "5.0.0"


def verify_bundle(directory: Path) -> dict[str, Any]:
    """Verify every declared asset before serving the installed application.

    Args:
        directory: Directory containing the local input artifacts.

    Returns:
        Verified bundle manifest and asset identities.
    """
    root = directory.resolve()
    try:
        manifest = json.loads((root / "bundle-manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != 1 or manifest.get("version") != BUNDLE_VERSION:
            raise ValueError("unsupported Studio bundle version")
        files = manifest.get("files")
        if not isinstance(files, dict) or "index.html" not in files:
            raise ValueError("Studio bundle manifest has no index")
        for name, digest in files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"missing or invalid Studio asset: {name}")
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"Studio asset hash mismatch: {name}")
        return cast(dict[str, Any], manifest)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError(
            f"Studio bundle verification failed ({exc}). Build with npm run build in qrl/studio/frontend."
        ) from exc
