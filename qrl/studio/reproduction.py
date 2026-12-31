"""Portable, bounded reproduction reports with independently verifiable contents."""

from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import zipfile
from pathlib import Path
from typing import Any

from artifacts.invariants import require

from .ledger_results import ledger_results, output_directory

_ALLOWED = ("run_manifest.json", "config.yaml", "evaluation_manifest.json", "report.json")
_SECRET = re.compile(
    r"token|password|secret|credential|api.?key|private.?key|account.?number|"
    r"hostname|username|user.?id|path|location|url",
    re.I,
)


def _redact(value: Any) -> Any:
    """Remove secret fields and private paths from exported metadata.

    Args:
        value: Input value to parse, hash, or redact.

    Returns:
        Metadata with private values replaced.
    """
    if isinstance(value, dict):
        return {
            k: ("[redacted]" if _SECRET.search(str(k)) else _redact(v)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact(v) for v in value]
    if isinstance(value, str) and (value.startswith(("/", "C:\\", "Bearer ")) or "@" in value):
        return "[redacted]"
    return value


def build_reproduction(root: Path, relative: str) -> bytes:
    """Package verified summaries and redacted metadata, excluding raw data and models.

    Args:
        root: Repository root containing the registered artifacts.
        relative: Registered run path relative to the repository.

    Returns:
        Archive bytes containing verified summaries and redacted metadata.
    """
    run = output_directory(root, relative)
    result = ledger_results(root, relative)
    result.pop("run", None)
    result["trades"] = [
        {k: v for k, v in row.items() if k != "position_id"} for row in result["trades"]
    ]
    files = {"results.json": json.dumps(result, sort_keys=True, allow_nan=False).encode()}
    files["export-environment.json"] = json.dumps(
        {
            "context": "export host runtime",
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        sort_keys=True,
    ).encode()
    import yaml

    for name in _ALLOWED:
        path = (run / name).resolve()
        require(path.is_relative_to(run), "artifact escapes run directory")
        if not path.is_file():
            continue
        require(path.stat().st_size <= 2 * 1024 * 1024, "metadata exceeds export size limit")
        raw = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw) if name.endswith(".yaml") else json.loads(raw)
        files[name + ".redacted.json"] = json.dumps(
            _redact(parsed), sort_keys=True, default=str
        ).encode()
        files[name + ".sha256"] = hashlib.sha256(path.read_bytes()).hexdigest().encode()
        if name == "config.yaml":
            default_path = root / "config/base/default.yaml"
            if default_path.is_file():
                default = yaml.safe_load(default_path.read_text(encoding="utf-8"))
                diff = {
                    k: {"default": _redact(default.get(k)), "run": _redact(v)}
                    for k, v in (parsed or {}).items()
                    if (default or {}).get(k) != v and not _SECRET.search(k)
                }
                files["config-diff.json"] = json.dumps(diff, sort_keys=True, default=str).encode()
    files["README.txt"] = (
        b"Open results.json for the verified ledger summary. Metadata is redacted. "
        b"Raw data, checkpoints and secrets are excluded. Verify with "
        b"python -m qrl.studio.reproduction bundle.zip before use. "
        b"export-environment.json describes the export runtime. "
        b"Recorded run metadata is in the redacted run manifest when available.\n"
    )
    manifest = {
        "schema": "studio-reproduction-v1",
        "ledger_sha256": result["ledger_sha256"],
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    files["manifest.json"] = json.dumps(manifest, sort_keys=True).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return output.getvalue()


def verify_reproduction(payload: bytes) -> dict[str, Any]:
    """Verify all archive members without extracting files.

    Args:
        payload: Archive bytes to verify without extraction.

    Returns:
        Verified archive manifest and member identities.
    """
    require(len(payload) <= 16 * 1024 * 1024, "archive exceeds verification limit")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        require(
            len(names) == len(set(names))
            and all("/" not in n and "\\" not in n and n not in {".", ".."} for n in names),
            "invalid archive members",
        )
        require(
            sum(i.file_size for i in archive.infolist()) <= 32 * 1024 * 1024,
            "archive expands beyond limit",
        )
        manifest = json.loads(archive.read("manifest.json"))
        require(manifest.get("schema") == "studio-reproduction-v1", "unsupported archive")
        require(
            set(names) == set(manifest["files"]) | {"manifest.json"}, "archive member list differs"
        )
        for name, digest in manifest["files"].items():
            require(
                hashlib.sha256(archive.read(name)).hexdigest() == digest,
                f"archive hash differs: {name}",
            )
        result = json.loads(archive.read("results.json"))
        require(result["ledger_sha256"] == manifest["ledger_sha256"], "ledger identity differs")
        return {
            "status": "verified",
            "ledger_sha256": manifest["ledger_sha256"],
            "files": len(names),
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify a Studio reproduction archive")
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    require(args.archive.stat().st_size <= 16 * 1024 * 1024, "archive exceeds verification limit")
    print(json.dumps(verify_reproduction(args.archive.read_bytes()), indent=2))
