"""Identity of the code a training process actually executes.

Git revisions and launch-time snapshots describe what was intended to run. This module
records what did run: the source of every project module loaded into the process when it
starts. A worker started after a code change therefore records different hashes, and the
record does not depend on git.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from artifacts.identity import file_sha256

EXECUTED_CODE_ENV = "QUANT_RL_EXECUTED_CODE_OUT"
"""Environment variable naming the JSON file a training process writes its executed-code record to."""


def loaded_source_hashes(root: Path) -> dict[str, str]:
    """Hash the project ``.py`` files of every module loaded in this process.

    Args:
        root: Repository root. Only modules whose file sits under it count as project code;
            hidden top-level folders (virtual environments, worktrees) and ``site-packages`` are skipped.

    Returns:
        Mapping from repository-relative POSIX path to SHA-256 hex digest, sorted by path.
    """
    resolved_root = root.resolve()
    paths: set[Path] = set()
    for module in tuple(sys.modules.values()):
        module_file = getattr(module, "__file__", None)
        if not module_file:
            continue
        path = Path(module_file).resolve()
        if path.suffix != ".py" or not path.is_file():
            continue
        try:
            relative = path.relative_to(resolved_root)
        except ValueError:
            continue
        if (
            not relative.parts
            or relative.parts[0].startswith(".")
            or "site-packages" in relative.parts
        ):
            continue
        paths.add(path)
    return {path.relative_to(resolved_root).as_posix(): file_sha256(path) for path in sorted(paths)}


def write_executed_code_record(path: Path, root: Path) -> dict[str, object]:
    """Write the executed-code record for this process to ``path``.

    The record holds the loaded-module hashes, a digest over them, and the interpreter and
    process identity. It is written atomically so a reader never sees a partial file.

    Args:
        path: JSON file to create. Its parent directory must exist.
        root: Repository root passed to :func:`loaded_source_hashes`.

    Returns:
        The record that was written.
    """
    source_hashes = loaded_source_hashes(root)
    digest = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    record: dict[str, object] = {
        "source_hashes": source_hashes,
        "source_digest": digest,
        "python": sys.version.split()[0],
        "pid": os.getpid(),
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    return record


def write_executed_code_record_from_environment(root: Path) -> None:
    """Write the executed-code record when the launcher names a destination.

    Args:
        root: Repository root passed to :func:`write_executed_code_record`.
    """
    target = os.getenv(EXECUTED_CODE_ENV)
    if target:
        write_executed_code_record(Path(target), root)
