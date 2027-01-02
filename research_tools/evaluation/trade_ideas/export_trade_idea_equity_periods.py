#!/usr/bin/env python3
"""Joint multi-timeframe equity of every configured period, in one figure.

Reads each period's joint portfolio trades from its folder under ``--evidence`` (written by
``export_trade_idea_figures``) and writes one vector PDF with one column per period: each idea's running
total across its timeframes, the whole portfolio, and its drawdown. The exposed period's column is labelled
as such and the configured evidence note is printed. A manifest of input and output hashes is written beside it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pandas as pd
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research_tools.evaluation.trade_ideas.export_trade_idea_figures import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_EVIDENCE,
    DEFAULT_STUDY,
    period_folder,
    relative,
    sha256,
)

from evaluation.trade_ideas.figures import plot_mtf_equity_periods  # noqa: E402
from evaluation.trade_ideas.settings import TradeIdeaSettings, TradeIdeaStudy  # noqa: E402


def write_equity_periods(
    settings: TradeIdeaSettings,
    folders: dict[str, Path],
    out_dir: Path,
    name: str = "trade_ideas_equity_mtf_by_period.pdf",
) -> Path:
    """Write the multi-period equity figure and its manifest.

    Args:
        settings: Trade-idea settings with the periods, labels and evidence note.
        folders: Folder of each period, keyed by period name, in the order to draw.
        out_dir: Folder for the figure and manifest; created when missing.
        name: File name of the figure.

    Returns:
        Path of the manifest.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    panels: list[tuple[pd.DataFrame, str]] = []
    inputs: dict[str, Path] = {}
    for period, folder in folders.items():
        path = folder / f"joint_portfolio_trades_{settings.period_slug(period)}.parquet"
        inputs[period] = path
        title = settings.period_label(period)
        if period == settings.exposed_period:
            title = f"{title} (exposed, descriptive)"
        panels.append((pd.read_parquet(path), title))
    figure = plot_mtf_equity_periods(panels, out_dir / name, note=settings.evidence_note)
    manifest_path = out_dir / "manifest.json"
    manifest = {
        "schema": "trade-idea joint equity, all configured periods v2",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "evidence_note": settings.evidence_note,
        "producer": relative(Path(__file__)),
        "producer_sha256": sha256(Path(__file__)),
        "inputs": {
            period: {"path": relative(path), "sha256": sha256(path)}
            for period, path in inputs.items()
        },
        "outputs": {f"figures/{name}": sha256(figure)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("written", relative(figure), figure.stat().st_size, "bytes", flush=True)
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    """Write the equity figure for every configured period.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Process exit status ``0``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="resolved configuration YAML"
    )
    parser.add_argument(
        "--study", type=Path, default=DEFAULT_STUDY, help="registered study periods YAML"
    )
    parser.add_argument(
        "--evidence", type=Path, default=DEFAULT_EVIDENCE, help="evidence root folder"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output folder; default evidence/trade_ideas_equity_periods",
    )
    args = parser.parse_args(argv)
    settings = TradeIdeaSettings.from_config(
        cast(DictConfig, OmegaConf.load(args.config)), TradeIdeaStudy.from_yaml(args.study)
    )
    folders = {name: period_folder(args.evidence, settings, name) for name in settings.periods}
    out_dir = args.out or args.evidence / "trade_ideas_equity_periods"
    write_equity_periods(settings, folders, out_dir / "figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
