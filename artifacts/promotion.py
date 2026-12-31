from __future__ import annotations

import errno
import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from artifacts.atomic import fsync_directory, fsync_tree, write_json_atomic

from .manifest import ArtifactManifest
from .retention import RetentionClass


@dataclass(frozen=True, slots=True)
class StatisticalGate:
    """Multiple-testing and multi-seed promotion thresholds (DSR, PBO, seed count)."""

    deflated_sharpe_prob: float
    pbo: float | None = None
    min_dsr: float = 0.95
    max_pbo: float = 0.50
    seed_count: int = 1
    min_seeds: int = 1

    def validate(self) -> None:
        """Raise ValueError if any statistical promotion threshold fails."""
        if not 0.0 <= self.deflated_sharpe_prob <= 1.0:
            raise ValueError("deflated_sharpe_prob must be within [0, 1]")
        if self.deflated_sharpe_prob < self.min_dsr:
            raise ValueError(
                f"promotion blocked: DSR {self.deflated_sharpe_prob:.4f} < min_dsr {self.min_dsr:.4f}"
            )
        if self.pbo is not None:
            if not 0.0 <= self.pbo <= 1.0:
                raise ValueError("pbo must be within [0, 1]")
            if self.pbo > self.max_pbo:
                raise ValueError(
                    f"promotion blocked: PBO {self.pbo:.4f} > max_pbo {self.max_pbo:.4f}"
                )
        if self.seed_count < self.min_seeds:
            raise ValueError(
                f"promotion blocked: seed_count {self.seed_count} < min_seeds {self.min_seeds}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize the statistical gate evidence.

        Returns:
            JSON-serializable dictionary of statistical gate values and thresholds.
        """
        return {
            "deflated_sharpe_prob": self.deflated_sharpe_prob,
            "pbo": self.pbo,
            "min_dsr": self.min_dsr,
            "max_pbo": self.max_pbo,
            "seed_count": self.seed_count,
            "min_seeds": self.min_seeds,
        }


@dataclass(frozen=True, slots=True)
class BaselineValidation:
    """Validation evidence returned only after every promotion check passes."""

    command: str
    checks: tuple[str, ...]
    statistical_gate: StatisticalGate | None = None

    def __post_init__(self) -> None:
        """Require a non-empty command, non-blank checks, and passing statistical gate if set.

        Raises:
            ValueError: If the command is blank, checks are empty/blank, or statistical gate fails.
        """
        if not self.command.strip():
            raise ValueError("baseline validation evidence must record its command")
        if not self.checks or any(not check.strip() for check in self.checks):
            raise ValueError("baseline validation evidence must list the checks that passed")
        if self.statistical_gate is not None:
            self.statistical_gate.validate()

    def to_dict(self) -> dict[str, object]:
        """Return validation results as a JSON-compatible mapping.

        Returns:
            Mapping with ``accepted`` set to ``True``, the command, and the checks list.
        """
        payload: dict[str, object] = {
            "accepted": True,
            "command": self.command,
            "checks": list(self.checks),
        }
        if self.statistical_gate is not None:
            payload["statistical_gate"] = self.statistical_gate.to_dict()
        return payload


Validator = Callable[[Path], BaselineValidation]


def payload_sha256(path: Path) -> str:
    """Hash a staged file or directory tree, including names and symlink targets.

    Args:
        path: Regular file or directory tree to hash; symlinks are not followed.

    Returns:
        Lowercase SHA-256 hex digest over entry names, kinds, sizes, symlink targets, and file bytes.

    Raises:
        ValueError: If ``path`` or a tree entry is not a regular file, directory, or symlink.
    """
    digest = hashlib.sha256()

    def add_field(value: bytes) -> None:
        """Hash a length-prefixed field to avoid ambiguous concatenations.

        Args:
            value: Field bytes to add to the staged-payload digest.
        """
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)

    if path.is_file():
        add_field(b"file")
        add_field(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as payload:
            for chunk in iter(lambda: payload.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    if not path.is_dir():
        raise ValueError(f"baseline payload must be a regular file or directory: {path}")

    add_field(b"directory")
    entries: list[Path] = []
    for current, directories, files in os.walk(path, followlinks=False):
        current_path = Path(current)
        entries.extend(current_path / name for name in directories)
        entries.extend(current_path / name for name in files)

    for entry in sorted(entries, key=lambda item: item.relative_to(path).as_posix()):
        add_field(entry.relative_to(path).as_posix().encode("utf-8"))
        if entry.is_symlink():
            add_field(b"symlink")
            add_field(os.readlink(entry).encode("utf-8"))
        elif entry.is_dir():
            add_field(b"directory")
        elif entry.is_file():
            add_field(b"file")
            add_field(entry.stat().st_size.to_bytes(8, "big"))
            with entry.open("rb") as payload:
                for chunk in iter(lambda: payload.read(1024 * 1024), b""):
                    digest.update(chunk)
        else:
            raise ValueError(f"unsupported baseline payload entry: {entry}")
    return digest.hexdigest()


def _source_sha256(path: Path) -> str:
    """Hash a regular file or directory using the source identity scheme.

    Args:
        path: Source file or directory to hash.

    Returns:
        Lowercase SHA-256 digest of file bytes or the directory payload identity.
    """
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as payload:
            for chunk in iter(lambda: payload.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    return payload_sha256(path)


def promote_to_baseline(
    source: str | Path,
    destination: str | Path,
    manifest: ArtifactManifest,
    *,
    validate: Validator,
    require_statistical_gate: bool = False,
    expected_source_sha256: str | None = None,
) -> Path:
    """Validate and atomically publish an artifact as a baseline directory.

    ``destination`` contains the copied source under ``payload`` and a
    completion/provenance record under ``manifest.json``. The validator checks
    the staged payload, and publication happens only after validation succeeds.

    Args:
        source: File or directory to promote.
        destination: New baseline directory; it must not exist yet.
        manifest: Provenance record; must be baseline-promotable, list a parent,
            and carry ``provenance["source_revision"]``.
        validate: Callback run on the staged payload copy that returns ``BaselineValidation``
            only when every check passed.
        require_statistical_gate: When true, require ``validation.statistical_gate`` to
            be populated and validated before publishing.
        expected_source_sha256: Optional digest bound to the registered source. Files use
            SHA-256 of their bytes; directory sources use the payload tree digest.

    Returns:
        The resolved ``destination`` directory.

    Raises:
        ValueError: If the manifest is not baseline-promotable, lacks a parent or
            source revision, the source is not a regular file or directory,
            ``require_statistical_gate`` is set without gate evidence, or
            the validator modifies the staged payload, or the staged source digest
            differs from ``expected_source_sha256``.
        FileNotFoundError: If ``source`` does not exist.
        FileExistsError: If ``destination`` already exists.
        TypeError: If the validator does not return ``BaselineValidation``.
    """
    if manifest.retention is not RetentionClass.BASELINE_PROMOTABLE:
        raise ValueError("artifact is not baseline-promotable")
    if not manifest.parents:
        raise ValueError("baseline promotion requires a parent artifact identity")
    source_revision = manifest.provenance.get("source_revision")
    if not isinstance(source_revision, str) or not source_revision.strip():
        raise ValueError("baseline promotion requires provenance.source_revision")
    src, dst = Path(source).resolve(), Path(destination).resolve()
    if expected_source_sha256 is not None and (
        len(expected_source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_source_sha256)
    ):
        raise ValueError("expected_source_sha256 must be a lowercase SHA-256 digest")
    if not src.exists():
        raise FileNotFoundError(src)
    if not src.is_file() and not src.is_dir():
        raise ValueError(f"baseline source must be a regular file or directory: {src}")
    if dst.exists():
        if expected_source_sha256 is not None:
            existing_payload = dst / "payload"
            if (
                not existing_payload.exists()
                or _source_sha256(existing_payload) != expected_source_sha256
            ):
                raise ValueError("existing baseline payload does not match expected source SHA-256")
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dst.name}.", dir=dst.parent) as temp_dir:
        staging = Path(temp_dir) / "promotion"
        staging.mkdir()
        payload = staging / "payload"
        if src.is_dir():
            shutil.copytree(src, payload, symlinks=True)
        else:
            shutil.copy2(src, payload)

        staged_source_sha256 = _source_sha256(payload)
        if expected_source_sha256 is not None and staged_source_sha256 != expected_source_sha256:
            raise ValueError("staged payload does not match expected source SHA-256")

        # Validate the staged copy, not the source, so a concurrent source update cannot change the baseline after approval.
        payload_digest = payload_sha256(payload)
        validation = validate(payload)
        if not isinstance(validation, BaselineValidation):
            raise TypeError("baseline validator must return BaselineValidation")
        if require_statistical_gate and validation.statistical_gate is None:
            raise ValueError("baseline promotion requires validated statistical_gate evidence")
        if payload_sha256(payload) != payload_digest:
            raise ValueError("baseline validator modified the staged payload")
        promotion = {
            "source": str(src),
            "payload_sha256": payload_digest,
            "validator": f"{validate.__module__}.{validate.__qualname__}",
            "validation": validation.to_dict(),
        }
        if expected_source_sha256 is not None:
            promotion["source_sha256"] = staged_source_sha256
        promoted_manifest = replace(
            manifest,
            provenance={**manifest.provenance, "promotion": promotion},
        )
        write_json_atomic(staging / "manifest.json", promoted_manifest.to_dict())
        # Flush payload and manifest entries before the rename makes them visible as the baseline.
        fsync_tree(staging)
        try:
            staging.rename(dst)
        except OSError as exc:
            # A concurrent attempt published this identity path first; the directory
            # rename then fails instead of replacing the already-published copy.
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                message = "baseline destination already published"
                raise FileExistsError(errno.EEXIST, message, str(dst)) from exc
            raise
        fsync_directory(dst.parent)
    return dst
