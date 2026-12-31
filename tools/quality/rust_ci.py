"""Required Rust CI contract for repositories that contain a Rust workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_PINNED_CHANNEL = re.compile(
    r"^(?:\d+\.\d+\.\d+|nightly-\d{4}-\d{2}-\d{2}|beta-\d{4}-\d{2}-\d{2})$"
)


class RustContractError(RuntimeError):
    """The repository contains Rust but does not satisfy its CI contract."""


def git_paths(root: Path) -> list[str]:
    """List tracked and non-ignored paths for Rust detection.

    Args:
        root: Git checkout to list.

    Returns:
        Repository-relative paths from ``git ls-files`` for tracked files and for
        untracked files that are not ignored, in Git's order.
    """
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return [path.decode("utf-8") for path in result.stdout.split(b"\0") if path]


def inspect_workspace(root: Path = ROOT, paths: Sequence[str] | None = None) -> dict[str, object]:
    """Return not-applicable for a Python-only checkout; enforce Rust prerequisites otherwise.

    Args:
        root: Checkout root where ``Cargo.toml``, ``Cargo.lock``, the toolchain
            pin, and the ``deny.toml`` policy are read.
        paths: Repository-relative paths to inspect. Defaults to ``git_paths(root)``.

    Returns:
        A dict. With no ``Cargo.toml`` and no ``.rs`` source, it has ``status``
        ``"not_applicable"``, ``has_rust`` ``False``, and a ``reason``. Otherwise
        it has ``status`` ``"applicable"``, ``has_rust`` ``True``, ``workspace``,
        ``manifest_count``, ``source_count``, and ``toolchain`` (the pinned channel
        string).

    Raises:
        RustContractError: If Rust sources exist without a ``Cargo.toml``, the root
            ``Cargo.toml`` or a tracked ``Cargo.lock`` is missing, no root
            ``rust-toolchain.toml`` or ``rust-toolchain`` exists, the toolchain pin
            cannot be read, the pin is not an exact version or a dated nightly or
            beta channel, or no ``deny.toml`` or ``.cargo/deny.toml`` exists.
    """
    listed = list(paths if paths is not None else git_paths(root))
    rust_sources = sorted(path for path in listed if Path(path).suffix == ".rs")
    manifests = sorted(path for path in listed if Path(path).name == "Cargo.toml")
    if not manifests:
        if rust_sources:
            raise RustContractError("Rust source exists without a Cargo.toml workspace manifest")
        return {
            "status": "not_applicable",
            "has_rust": False,
            "reason": "No Rust sources or Cargo manifests",
        }

    root_manifest = root / "Cargo.toml"
    if not root_manifest.is_file() or "Cargo.toml" not in manifests:
        raise RustContractError("Rust CI requires a root Cargo.toml workspace manifest")
    if not (root / "Cargo.lock").is_file() or "Cargo.lock" not in listed:
        raise RustContractError("Rust CI requires a tracked root Cargo.lock")
    toolchain_path = next(
        (
            root / name
            for name in ("rust-toolchain.toml", "rust-toolchain")
            if (root / name).is_file()
        ),
        None,
    )
    if toolchain_path is None:
        raise RustContractError(
            "Rust CI requires a pinned root rust-toolchain.toml or rust-toolchain"
        )
    if toolchain_path.name.endswith(".toml"):
        try:
            import tomllib

            channel = (
                tomllib.loads(toolchain_path.read_text(encoding="utf-8"))
                .get("toolchain", {})
                .get("channel")
            )
        except (OSError, ValueError) as exc:
            raise RustContractError(f"Cannot read Rust toolchain pin: {exc}") from exc
    else:
        channel = toolchain_path.read_text(encoding="utf-8").strip()
    if not isinstance(channel, str) or not _PINNED_CHANNEL.fullmatch(channel):
        raise RustContractError(
            "Rust toolchain must pin an exact version or dated nightly/beta channel"
        )
    deny_configs = (root / "deny.toml", root / ".cargo" / "deny.toml")
    if not any(path.is_file() for path in deny_configs):
        raise RustContractError(
            "Rust CI requires deny.toml or .cargo/deny.toml for dependency policy"
        )
    return {
        "status": "applicable",
        "has_rust": True,
        "workspace": str(root_manifest),
        "manifest_count": len(manifests),
        "source_count": len(rust_sources),
        "toolchain": channel,
    }


def quality_commands() -> list[list[str]]:
    """Commands required for every Rust workspace on push and pull request.

    Returns:
        The ordered argv lists for formatting, linting, builds, tests,
        documentation, feature combinations and dependency checks.
    """
    return [
        ["cargo", "fmt", "--all", "--", "--check"],
        [
            "cargo",
            "clippy",
            "--locked",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ],
        ["cargo", "build", "--locked", "--workspace", "--all-targets", "--all-features"],
        ["cargo", "test", "--locked", "--workspace", "--all-targets", "--all-features"],
        ["cargo", "test", "--locked", "--workspace", "--doc", "--all-features"],
        [
            "cargo",
            "hack",
            "check",
            "--locked",
            "--workspace",
            "--each-feature",
        ],
        ["cargo", "doc", "--locked", "--workspace", "--all-features", "--no-deps"],
        ["cargo", "audit"],
        ["cargo", "deny", "check"],
    ]


def run_checks(root: Path = ROOT) -> list[dict[str, object]]:
    """Run every check and preserve each result, even after another check fails.

    Args:
        root: Rust workspace root that each command runs in.

    Returns:
        One dict per command from ``quality_commands()``, in order. Each dict has
        ``command``, ``status`` (``"success"`` or ``"failed"``), ``returncode``
        (``127`` when the executable cannot start), ``duration_seconds`` (rounded to
        milliseconds), and ``error`` (the OS error text, or ``None``). The ``doc``
        command runs with ``RUSTDOCFLAGS`` set to ``-D warnings``.
    """
    checks: list[dict[str, object]] = []
    for command in quality_commands():
        env = os.environ.copy()
        if command[1] == "doc" or "--doc" in command:
            env["RUSTDOCFLAGS"] = "-D warnings"
        started = time.monotonic()
        print(f"[rust-quality] {' '.join(command)}", flush=True)
        try:
            result = subprocess.run(
                command, cwd=root, env=env, capture_output=True, text=True, check=False
            )
            if result.stdout:
                print(result.stdout, end="", flush=True)
            if result.stderr:
                print(result.stderr, end="", file=sys.stderr, flush=True)
            returncode = result.returncode
            error = None
        except OSError as exc:
            returncode = 127
            error = str(exc)
            print(f"[rust-quality] {error}", file=sys.stderr, flush=True)
        checks.append(
            {
                "command": command,
                "status": "success" if returncode == 0 else "failed",
                "returncode": returncode,
                "duration_seconds": round(time.monotonic() - started, 3),
                "error": error,
            }
        )
    return checks


def report_metadata(root: Path) -> dict[str, object]:
    """Identify the checkout and lockfile represented by the receipt.

    Args:
        root: Checkout whose ``HEAD`` and ``Cargo.lock`` are identified.

    Returns:
        A dict with ``source_commit``, the ``HEAD`` SHA, or ``None`` if
        ``git rev-parse`` fails, and ``cargo_lock_sha256``, the SHA-256 hex digest of
        ``Cargo.lock``, or ``None`` when that file is absent.
    """
    source = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    lock = root / "Cargo.lock"
    return {
        "source_commit": source.stdout.strip() if source.returncode == 0 else None,
        "cargo_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest()
        if lock.is_file()
        else None,
    }


def write_report(path: Path, payload: dict[str, object]) -> None:
    """Write the machine-readable Rust CI receipt to disk.

    Args:
        path: JSON file to write. Missing parent directories are created and an
            existing file is overwritten.
        payload: Receipt mapping, serialized as indented JSON with sorted keys and
            a trailing newline.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Inspect the Rust workspace or run its required CI checks.

    Args:
        argv: Command-line arguments without the program name. ``None`` reads
            ``sys.argv``. The positional ``command`` is ``inspect`` or ``check``.

    Returns:
        ``0`` when the receipt status is ``"success"`` or ``"not_applicable"``.
        ``1`` otherwise, including an ``inspect`` run on a checkout with Rust
        sources (status ``"applicable"``), a failed check, or an invalid contract.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "check"))
    parser.add_argument("--github-output", help="Append the has_rust output for GitHub Actions")
    parser.add_argument("--report-path", help="Write a machine-readable run receipt")
    args = parser.parse_args(argv)
    payload: dict[str, object] = {"schema_version": 1}
    report_path = (
        Path(args.report_path)
        if args.report_path
        else (
            Path(os.environ["RUST_QUALITY_REPORT_PATH"])
            if os.environ.get("RUST_QUALITY_REPORT_PATH")
            else None
        )
    )
    try:
        inventory = inspect_workspace()
        payload.update(inventory)
        payload.update(report_metadata(ROOT))
        print(json.dumps(inventory, sort_keys=True))
        if args.github_output:
            with Path(args.github_output).open("a", encoding="utf-8") as stream:
                stream.write(f"has_rust={'true' if inventory['has_rust'] else 'false'}\n")
        if args.command == "check" and inventory["has_rust"]:
            checks = run_checks()
            payload["checks"] = checks
            payload["status"] = (
                "success" if all(c["status"] == "success" for c in checks) else "failed"
            )
        else:
            payload["checks"] = []
            payload["status"] = inventory["status"]
    except (RustContractError, subprocess.CalledProcessError, OSError) as exc:
        payload.update(status="invalid", error=str(exc), checks=[])
        print(f"rust-quality: {exc}", file=sys.stderr)
    finally:
        if report_path:
            write_report(report_path, payload)
    passing_statuses = {"success", "not_applicable"}
    if args.command == "inspect":
        passing_statuses.add("applicable")
    return 0 if payload.get("status") in passing_statuses else 1


if __name__ == "__main__":
    raise SystemExit(main())
