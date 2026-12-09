"""Command line for the offline evidence index.

``build`` writes the bundle to ``--out``. ``check`` regenerates the bundle in
memory from the same manifest and compares every file byte for byte with ``--out``.
Exit status: 0 for success or a current bundle, 1 when ``check`` finds a difference,
2 when the manifest or a source fails a check. Failures print to standard error,
and no partial bundle is written.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from .build import build_bundle, compare_bundle, write_bundle

MODULE: Final = "tools.documentation.evidence_index.cli"


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}")
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "build": "write the evidence bundle",
        "check": "regenerate the bundle in memory and compare its bytes with --out",
    }
    for name, help_text in descriptions.items():
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--manifest", required=True, type=Path, help="evidence manifest JSON")
        sub.add_argument("--root", required=True, type=Path, help="repository root")
        sub.add_argument("--out", required=True, type=Path, help="bundle directory")
    return parser


def regeneration_command(manifest: Path, root: Path, out: Path) -> str:
    """Return the exact command that regenerates a bundle from its manifest.

    Args:
        manifest: Manifest path as given.
        root: Repository root as given.
        out: Output directory as given.

    Returns:
        Shell-quoted command line.
    """
    return shlex.join(
        [
            "python",
            "-m",
            MODULE,
            "build",
            "--manifest",
            str(manifest),
            "--root",
            str(root),
            "--out",
            str(out),
        ]
    )


def run(argv: Sequence[str] | None = None) -> tuple[int, str]:
    """Execute one command and return its exit status and standard output text.

    Args:
        argv: Command line arguments without the program name.

    Returns:
        Exit status and text for standard output.

    Raises:
        EvidenceIndexError: If the manifest or a source fails a check.
        OSError: If a file cannot be read or written.
    """
    args = _parser().parse_args(argv)
    command = regeneration_command(args.manifest, args.root, args.out)
    files = build_bundle(args.manifest, root=args.root, command=command)
    if args.command == "build":
        write_bundle(files, args.out)
        return 0, f"wrote {len(files)} files to {args.out}\n"
    differences = compare_bundle(files, args.out)
    if differences:
        return 1, "\n".join(differences) + "\n"
    return 0, f"current ({len(files)} files)\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and map failures to exit status 2.

    Args:
        argv: Command line arguments without the program name.

    Returns:
        Process exit status.
    """
    from .model import EvidenceIndexError

    try:
        status, text = run(argv)
    except (EvidenceIndexError, OSError, ValueError) as exc:
        print(f"evidence index error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
