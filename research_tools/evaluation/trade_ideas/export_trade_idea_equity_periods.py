#!/usr/bin/env python3
"""Joint multi-timeframe equity of the training year and of the exposed 2026 interval, in one figure.

Reads the joint portfolio trades written by the training-year and exposed-2026 producers, and writes one
vector PDF with one column per period: each idea's running total across its timeframes, the whole
portfolio, and its drawdown. The 2026 column is descriptive: the rules are those of the training year,
and nothing is selected on that interval. The figure reads both periods, so it has its own evidence folder
and a manifest of input and output hashes; the training-year producer itself reads no 2026 row.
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

from evaluation.trade_ideas.figures import plot_mtf_equity_periods  # noqa: E402

TRAIN_JOINT = (
    ROOT
    / "evidence"
    / "research"
    / "trade_ideas_train2025"
    / "joint_portfolio_trades_train2025.parquet"
)
TEST_JOINT = (
    ROOT
    / "evidence"
    / "research"
    / "trade_ideas_test2026"
    / "joint_portfolio_trades_test2026.parquet"
)
OUT = ROOT / "evidence" / "research" / "trade_ideas_equity_periods"
FIG = OUT / "figures"
NAME = "trade_ideas_equity_mtf_by_period.pdf"
NOTE = "Right: exposed 2026 report period, descriptive only; rules fixed from the training year, nothing selected on it."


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
    """Write the two-period joint equity figure and its manifest.

    Returns:
        Process exit status ``0``.
    """
    FIG.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(TRAIN_JOINT)
    test = pd.read_parquet(TEST_JOINT)
    path = plot_mtf_equity_periods(
        [(train, "Training year 2025"), (test, "Exposed 2026 interval (descriptive)")],
        FIG / NAME,
        note=NOTE,
    )
    manifest = {
        "schema": "trade-idea joint equity, training year and exposed 2026 interval v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/trade_ideas/export_trade_idea_equity_periods.py",
        "producer_sha256": sha256(Path(__file__)),
        "figure_module": "evaluation/trade_ideas/figures.py",
        "figure_module_sha256": sha256(ROOT / "evaluation" / "trade_ideas" / "figures.py"),
        "inputs": {
            "joint_trades_training": {
                "path": str(TRAIN_JOINT.relative_to(ROOT)),
                "sha256": sha256(TRAIN_JOINT),
            },
            "joint_trades_exposed_2026": {
                "path": str(TEST_JOINT.relative_to(ROOT)),
                "sha256": sha256(TEST_JOINT),
            },
        },
        "outputs": {f"figures/{NAME}": sha256(path)},
    }
    (FIG / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("written", path.relative_to(ROOT), path.stat().st_size, "bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
