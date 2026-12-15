"""Regenerate BLOCKER_INVENTORY.md and FINAL_REPORT.md from work_package_ledger.json.

The ledger is the only input for status counts and blocked needs. The head citation is read from
git at run time, so a report always names the commit it was generated on. VERIFICATION_REPORT.md
and BENCHMARK_COMPARISON.md are not generated here: they cite gate runs on earlier heads and are
maintained by hand with their evidence paths.

Run from the repository root with the project interpreter:
    .venv-x86/bin/python planning/native_modernization/generate_reports.py
"""

from __future__ import annotations

import collections
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLANNING = Path(__file__).resolve().parent
LEDGER = PLANNING / "work_package_ledger.json"
REPORTS = PLANNING / "reports"
STATUS_ORDER = (
    "accepted",
    "partial",
    "active",
    "blocked",
    "rejected_with_evidence",
    "not_applicable_with_evidence",
)


def _git(*args: str) -> str:
    """Return the stripped stdout of one git command run in the repository root.

    Args:
        *args: Arguments passed to git.

    Returns:
        The command output without surrounding whitespace.
    """
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _rows() -> list[dict[str, object]]:
    """Load the package rows from the ledger.

    Returns:
        The work package rows in ledger order.
    """
    data = json.loads(LEDGER.read_text(encoding="utf-8"))
    return list(data["work_packages"])


def _head_line() -> str:
    """Describe the commit the reports were generated on.

    Returns:
        A sentence naming the short head and the commits ahead of origin/main.
    """
    head = _git("rev-parse", "--short", "HEAD")
    ahead = _git("rev-list", "--count", "origin/main..HEAD")
    return f"Generated from work_package_ledger.json on head {head} ({ahead} commits ahead of origin/main)."


def _counts(rows: list[dict[str, object]]) -> dict[str, int]:
    """Count packages by ledger status, keeping the canonical order.

    Args:
        rows: Package rows.

    Returns:
        Counts for each status in ``STATUS_ORDER``, plus any unexpected status.
    """
    seen = collections.Counter(str(row["status"]) for row in rows)
    return {status: seen.get(status, 0) for status in STATUS_ORDER} | {
        status: count for status, count in seen.items() if status not in STATUS_ORDER
    }


def blocker_inventory(rows: list[dict[str, object]]) -> str:
    """Render the blocker inventory table.

    Args:
        rows: Package rows.

    Returns:
        Markdown text for BLOCKER_INVENTORY.md.
    """
    counts = _counts(rows)
    summary = ", ".join(f"{status} {count}" for status, count in counts.items())
    lines = [
        "# Blocker inventory (main-native)",
        "",
        _head_line(),
        "Do not edit by hand; regenerate with generate_reports.py.",
        "",
        f"Packages: {len(rows)}. {summary}.",
        "",
        "Every package that is not accepted, with its exact remaining need from the ledger.",
        "",
    ]
    for status in ("blocked", "partial", "active"):
        selected = [row for row in rows if row["status"] == status]
        if not selected:
            continue
        lines += [
            f"## {status}",
            "",
            "| Package | Gate | Remaining need (authorization_or_resource) |",
            "|---|---|---|",
        ]
        for row in selected:
            need = (
                str(row.get("authorization_or_resource") or "").replace("\n", " ").replace("|", "/")
            )
            lines.append(f"| {row['id']} | {row.get('gate', '')} | {need} |")
        lines.append("")
    return "\n".join(lines)


def final_report(rows: list[dict[str, object]]) -> str:
    """Render the final report's ledger-derived sections.

    Args:
        rows: Package rows.

    Returns:
        Markdown text for FINAL_REPORT.md.
    """
    counts = _counts(rows)
    accepted = [str(row["id"]) for row in rows if row["status"] == "accepted"]
    lines = [
        "# Final report: native modernization (main-native)",
        "",
        _head_line(),
        "Do not edit by hand; regenerate with generate_reports.py.",
        "",
        "## Ledger status (condition a)",
        f"Packages: {len(rows)}. " + ", ".join(f"{s} {n}" for s, n in counts.items()) + ".",
        "- Accepted: " + (", ".join(accepted) if accepted else "none") + ".",
        f"- Not accepted: {len(rows) - len(accepted)} packages. Exact needs are in BLOCKER_INVENTORY.md.",
        "",
        "## Reconciliation (condition b)",
        "- Counts come from work_package_ledger.json and BLOCKER_INVENTORY.md is generated from the same file.",
        "- VERIFICATION_REPORT.md and BENCHMARK_COMPARISON.md are maintained by hand. They cite gate runs on earlier heads; see their headers.",
        "- Entry-file statuses are not read here; the ledger row is the status of record.",
        "",
        "## Publication (condition c)",
        "- Remote main was not changed by this generator. Commits ahead of origin/main are local until the owner names a commit set.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Write BLOCKER_INVENTORY.md and FINAL_REPORT.md from the ledger."""
    rows = _rows()
    (REPORTS / "BLOCKER_INVENTORY.md").write_text(blocker_inventory(rows), encoding="utf-8")
    (REPORTS / "FINAL_REPORT.md").write_text(final_report(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
