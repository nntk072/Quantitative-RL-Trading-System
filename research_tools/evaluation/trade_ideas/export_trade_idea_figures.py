#!/usr/bin/env python3
"""Figures and equity table of the trade-idea study, one configured period at a time.

Periods, dates and the evidence note come from ``evaluation.trade_idea_report`` in the configuration.
Each period's tables are read from its folder under ``--evidence``; the folder name comes from
``TradeIdeaSettings.period_slug``. Figures, the equity table and a manifest of input and output hashes are
written into that folder. Without ``--period`` every configured period is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd
from omegaconf import DictConfig, OmegaConf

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
from evaluation.trade_ideas.settings import TradeIdeaSettings, TradeIdeaStudy  # noqa: E402
from evaluation.trade_ideas.statistics import equity_summary  # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "base" / "default.yaml"
DEFAULT_STUDY = ROOT / "config" / "research" / "trade_idea_periods.yaml"
DEFAULT_EVIDENCE = ROOT / "evidence" / "research"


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


def relative(path: Path) -> str:
    """Path relative to the repository root when it lies inside it, else as given.

    Args:
        path: File path.

    Returns:
        The path as a string.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def period_folder(evidence: Path, settings: TradeIdeaSettings, name: str) -> Path:
    """Folder that holds one period's tables and figures.

    Args:
        evidence: Root folder of the research evidence.
        settings: Trade-idea settings with the configured periods.
        name: Period name.

    Returns:
        ``evidence / trade_ideas_<period slug>``.
    """
    return evidence / f"trade_ideas_{settings.period_slug(name)}"


def write_period_figures(
    settings: TradeIdeaSettings,
    name: str,
    folder: Path,
    *,
    min_cell_n: int,
    stress_multiplier: float,
) -> Path:
    """Write the figures, equity table and manifest of one period.

    Statistics and gate tables are drawn when the report stage wrote them; the joint portfolio and taken
    trades are required. Every figure carries the period's evidence note, if it has one.

    Args:
        settings: Trade-idea settings with the periods and evidence note.
        name: Period name.
        folder: Folder that holds the period's tables; figures are written beneath it.
        min_cell_n: Eligibility threshold for the gate heatmap.
        stress_multiplier: Stressed cost multiple for the gate heatmap.

    Returns:
        Path of the manifest written for the period.
    """
    slug = settings.period_slug(name)
    label = settings.period_label(name)
    note = settings.period_note(name)
    fig_dir = folder / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, Path] = {
        "joint_trades": folder / f"joint_portfolio_trades_{slug}.parquet",
        "taken_trades": folder / f"taken_trades_{slug}.parquet",
    }
    stats_path = folder / f"trade_idea_statistics_{slug}.csv"
    gate_path = folder / f"trade_idea_gate_cells_{slug}.csv"
    outputs: dict[str, Path] = {}
    if stats_path.exists():
        inputs["statistics"] = stats_path
        stats = pd.read_csv(stats_path)
        outputs["trade_ideas_by_timeframe.pdf"] = plot_timeframe_outcomes(
            stats, fig_dir / "trade_ideas_by_timeframe.pdf", note=note
        )
        outputs["trade_ideas_exit_mix.pdf"] = plot_exit_mix(
            stats, fig_dir / "trade_ideas_exit_mix.pdf", note=note
        )
    if gate_path.exists():
        inputs["gate_cells"] = gate_path
        outputs["trade_ideas_expectancy_screen.pdf"] = plot_gate_heatmap(
            pd.read_csv(gate_path),
            fig_dir / "trade_ideas_expectancy_screen.pdf",
            min_cell_n=min_cell_n,
            stress_multiplier=stress_multiplier,
            note=note,
        )
    taken = pd.read_parquet(inputs["taken_trades"])
    for idea in IDEA_ORDER:
        figure = f"trade_ideas_rr_{idea}.pdf"
        outputs[figure] = plot_idea_rr_by_timeframe(taken, idea, fig_dir / figure, note=note)
    joint = pd.read_parquet(inputs["joint_trades"])
    outputs["trade_ideas_equity_by_idea.pdf"] = plot_idea_panels(
        joint, fig_dir / "trade_ideas_equity_by_idea.pdf", period_label=label, note=note
    )
    summary = pd.concat(
        [
            equity_summary(joint),
            equity_summary(taken.assign(scope="stacked, each idea and timeframe alone")),
        ],
        ignore_index=True,
    )
    table = folder / "tables" / f"equity_summary_{slug}.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(table, index=False)
    outputs[f"tables/equity_summary_{slug}.csv"] = table
    manifest_path = folder / "manifest.json"
    manifest: dict[str, Any] = {
        "schema": "trade-idea figures, one configured period v2",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "period": {
            "name": name,
            "slug": slug,
            "label": label,
            "exposed": name == settings.exposed_period,
        },
        "evidence_note": note,
        "producer": relative(Path(__file__)),
        "producer_sha256": sha256(Path(__file__)),
        "figure_module": relative(ROOT / "evaluation" / "trade_ideas" / "figures.py"),
        "figure_module_sha256": sha256(ROOT / "evaluation" / "trade_ideas" / "figures.py"),
        "inputs": {key: {"path": relative(p), "sha256": sha256(p)} for key, p in inputs.items()},
        "gate": {"min_cell_n": min_cell_n, "stress_multiplier": stress_multiplier},
        "outputs": {
            (key if key.startswith("tables/") else f"figures/{key}"): sha256(path)
            for key, path in outputs.items()
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in outputs.values():
        print("written", relative(path), path.stat().st_size, "bytes", flush=True)
    return manifest_path


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line options; the defaults point at the base configuration and the evidence root.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Parsed options.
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
    parser.add_argument("--period", default=None, help="one configured period name; default all")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write the figures of the requested periods.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Process exit status ``0``.

    Raises:
        ValueError: If ``--period`` names a period the configuration does not define.
    """
    args = parse_args(argv)
    cfg: DictConfig = cast(DictConfig, OmegaConf.load(args.config))
    settings = TradeIdeaSettings.from_config(cfg, TradeIdeaStudy.from_yaml(args.study))
    gate = cfg.evaluation.trade_idea_report.gate
    names = list(settings.periods) if args.period is None else [args.period]
    unknown = [name for name in names if name not in settings.periods]
    if unknown:
        raise ValueError(
            f"period {unknown[0]!r} is not configured; choose from {list(settings.periods)}"
        )
    for name in names:
        write_period_figures(
            settings,
            name,
            period_folder(args.evidence, settings, name),
            min_cell_n=int(gate.min_cell_n),
            stress_multiplier=float(gate.stress_multiplier),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
