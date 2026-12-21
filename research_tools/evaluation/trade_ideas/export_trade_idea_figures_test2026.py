#!/usr/bin/env python3
"""Joint-equity figures of the trade-idea study on the exposed 2026 report period.

Reads the joint portfolio trades and the taken trades written by the test-period producer, and
writes vector PDFs of the all-ideas portfolio and of each idea across its timeframes, the equity
summary table, and a manifest of input and output hashes. Every figure carries a note that the
period is descriptive: the configuration marks it as already seen, and nothing is selected on it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evaluation.trade_ideas.figures import plot_idea_panels  # noqa: E402
from evaluation.trade_ideas.statistics import equity_summary  # noqa: E402

OUT = ROOT / "evidence" / "research" / "trade_ideas_test2026"
FIG = OUT / "figures"
JOINT = OUT / "joint_portfolio_trades_test2026.parquet"
TAKEN = OUT / "taken_trades_test2026.parquet"
EQUITY_TABLE = OUT / "tables" / "equity_summary_test2026.csv"
PERIOD_LABEL = "exposed 2026 report period"
NOTE = "Exposed 2026 report period, descriptive only: rules fixed from the training year; nothing selected on it."
SUFFIX = "_test2026"


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        The digest as a lowercase hex string.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """Write the test-period equity figures, the equity table and the manifest.

    Returns:
        Process exit status ``0``.
    """
    FIG.mkdir(parents=True, exist_ok=True)
    joint = pd.read_parquet(JOINT)
    taken = pd.read_parquet(TAKEN)
    outputs: dict[str, Path] = {}
    name = f"trade_ideas_equity_by_idea{SUFFIX}.pdf"
    outputs[name] = plot_idea_panels(joint, FIG / name, period_label=PERIOD_LABEL, note=NOTE)
    summary = pd.concat(
        [
            equity_summary(joint),
            equity_summary(taken.assign(scope="stacked, each idea and timeframe alone")),
        ],
        ignore_index=True,
    )
    EQUITY_TABLE.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EQUITY_TABLE, index=False)
    outputs["tables/equity_summary_test2026.csv"] = EQUITY_TABLE
    manifest = {
        "schema": "trade-idea figures, exposed 2026 report period, descriptive v1",
        "role": "exposed report period; descriptive only; no selection, gating or tuning on this period",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/trade_ideas/export_trade_idea_figures_test2026.py",
        "producer_sha256": sha256(Path(__file__)),
        "figure_module": "evaluation/trade_ideas/figures.py",
        "figure_module_sha256": sha256(ROOT / "evaluation" / "trade_ideas" / "figures.py"),
        "inputs": {
            "joint_trades": {"path": str(JOINT.relative_to(ROOT)), "sha256": sha256(JOINT)},
            "taken_trades": {"path": str(TAKEN.relative_to(ROOT)), "sha256": sha256(TAKEN)},
        },
        "outputs": {
            (name if name.startswith("tables/") else f"figures/{name}"): sha256(path)
            for name, path in outputs.items()
        },
    }
    (FIG / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in outputs.values():
        print("written", path.relative_to(ROOT), path.stat().st_size, "bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
