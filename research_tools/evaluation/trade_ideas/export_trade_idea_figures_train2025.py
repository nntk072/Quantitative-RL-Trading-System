#!/usr/bin/env python3
"""Figures of the training-year trade-idea study, drawn from the report stage's own tables.

Reads the statistics table (portfolio simulation), the taken trades of the portfolio simulation and
the gate cell table (candidate trades) of the training year, and writes vector PDFs with a manifest of
input and output hashes. The
eligibility threshold and stress multiplier come from the base configuration, so the figures use
the same gate as the report. Nothing from the exposed 2026 interval is read.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evaluation.trade_ideas.figures import (  # noqa: E402
    IDEA_ORDER,
    plot_exit_mix,
    plot_gate_heatmap,
    plot_idea_panels,
    plot_idea_rr_by_timeframe,
    plot_timeframe_outcomes,
)
from evaluation.trade_ideas.statistics import equity_summary  # noqa: E402

OUT = ROOT / "evidence" / "research" / "trade_ideas_train2025"
FIG = OUT / "figures"
BASE_CONFIG = ROOT / "config" / "base" / "default.yaml"
STATS = OUT / "trade_idea_statistics_train2025.csv"
GATE = OUT / "trade_idea_gate_cells_train2025.csv"
TAKEN = OUT / "taken_trades_train2025.parquet"
JOINT = OUT / "joint_portfolio_trades_train2025.parquet"
JOINT_SUMMARY = OUT / "joint_portfolio_summary_train2025.csv"
EQUITY_TABLE = OUT / "tables" / "equity_summary_train2025.csv"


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
    """Write the trade-idea figures and their manifest.

    Returns:
        Process exit status ``0``.
    """
    gate_cfg = OmegaConf.load(BASE_CONFIG).evaluation.trade_idea_report.gate
    min_cell_n = int(gate_cfg.min_cell_n)
    stress = float(gate_cfg.stress_multiplier)
    FIG.mkdir(parents=True, exist_ok=True)
    stats = pd.read_csv(STATS)
    gate = pd.read_csv(GATE)
    taken = pd.read_parquet(TAKEN)
    outputs = {
        "trade_ideas_by_timeframe.pdf": plot_timeframe_outcomes(
            stats, FIG / "trade_ideas_by_timeframe.pdf"
        ),
        "trade_ideas_exit_mix.pdf": plot_exit_mix(stats, FIG / "trade_ideas_exit_mix.pdf"),
        "trade_ideas_expectancy_screen.pdf": plot_gate_heatmap(
            gate,
            FIG / "trade_ideas_expectancy_screen.pdf",
            min_cell_n=min_cell_n,
            stress_multiplier=stress,
        ),
    }
    for idea in IDEA_ORDER:
        name = f"trade_ideas_rr_{idea}.pdf"
        outputs[name] = plot_idea_rr_by_timeframe(taken, idea, FIG / name)
    joint = pd.read_parquet(JOINT)
    name = "trade_ideas_equity_by_idea.pdf"
    outputs[name] = plot_idea_panels(joint, FIG / name, period_label="training year")
    summary = equity_summary(joint)
    stacked = taken.assign(scope="stacked, each idea and timeframe alone")
    stacked_row = equity_summary(stacked)
    summary = pd.concat([summary, stacked_row], ignore_index=True)
    EQUITY_TABLE.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EQUITY_TABLE, index=False)
    outputs["tables/equity_summary_train2025.csv"] = EQUITY_TABLE
    manifest = {
        "schema": "trade-idea figures, training year v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/trade_ideas/export_trade_idea_figures_train2025.py",
        "producer_sha256": sha256(Path(__file__)),
        "figure_module": "evaluation/trade_ideas/figures.py",
        "figure_module_sha256": sha256(ROOT / "evaluation" / "trade_ideas" / "figures.py"),
        "inputs": {
            "statistics": {"path": str(STATS.relative_to(ROOT)), "sha256": sha256(STATS)},
            "gate_cells": {"path": str(GATE.relative_to(ROOT)), "sha256": sha256(GATE)},
            "taken_trades": {"path": str(TAKEN.relative_to(ROOT)), "sha256": sha256(TAKEN)},
            "joint_trades": {"path": str(JOINT.relative_to(ROOT)), "sha256": sha256(JOINT)},
            "joint_summary": {
                "path": str(JOINT_SUMMARY.relative_to(ROOT)),
                "sha256": sha256(JOINT_SUMMARY),
            },
            "base_config": {
                "path": str(BASE_CONFIG.relative_to(ROOT)),
                "sha256": sha256(BASE_CONFIG),
            },
        },
        "gate": {"min_cell_n": min_cell_n, "stress_multiplier": stress},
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
