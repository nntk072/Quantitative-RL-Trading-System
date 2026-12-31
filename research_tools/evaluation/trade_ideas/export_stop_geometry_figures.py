#!/usr/bin/env python3
"""Figures of the pre-stop geometry study, from the summary tables of each period.

Reads the tables written by ``export_stop_geometry.py`` and draws two figures per period: the session range
against the 1 to 3 ATR stop band, and the gross and net R of each fixed stop by setup timeframe, against random
entries. The exposed 2026 period is drawn with a note that it is descriptive only.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from evaluation.trade_ideas.figures import (
    plot_fixed_stop_by_timeframe,
    plot_stop_range_by_timeframe,
)

ROOT = Path(__file__).resolve().parents[3]
PERIOD_NOTES = {
    "train2025": {
        "label": "training year",
        "note": "Training year. Every candidate of the period; breakeven is off in the fixed-stop rows.",
    },
    "test2026": {
        "label": "exposed 2026 report period",
        "note": "Exposed 2026 report period, descriptive only: the stop rules were fixed from the training year and nothing was selected on this period.",
    },
}


def main() -> int:
    """Write the two figures and a manifest for each period."""
    for period, info in PERIOD_NOTES.items():
        base = ROOT / "evidence" / "research" / f"stop_geometry_{period}"
        tables = base / "tables"
        figures = base / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        ranges = pd.read_csv(tables / f"stop_geometry_ranges_by_timeframe_{period}.csv")
        by_tf = pd.read_csv(tables / f"stop_geometry_by_timeframe_{period}.csv")
        range_pdf = plot_stop_range_by_timeframe(
            ranges,
            figures / f"stop_range_by_timeframe_{period}.pdf",
            period_label=info["label"],
            note=info["note"],
        )
        outcome_pdf = plot_fixed_stop_by_timeframe(
            by_tf,
            figures / f"fixed_stop_by_timeframe_{period}.pdf",
            period_label=info["label"],
            reward_risk=2.0,
            note=info["note"],
        )
        manifest = {
            "schema": "stop geometry figures v1",
            "period": period,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "producer": "scripts/research/analysis/trade_ideas/export_stop_geometry_figures.py",
            "figures": [range_pdf.name, outcome_pdf.name],
            "tables": [
                f"stop_geometry_ranges_by_timeframe_{period}.csv",
                f"stop_geometry_by_timeframe_{period}.csv",
            ],
            "note": info["note"],
        }
        (figures / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("wrote", range_pdf, outcome_pdf, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
