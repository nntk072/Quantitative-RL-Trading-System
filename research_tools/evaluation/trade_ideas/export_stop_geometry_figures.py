#!/usr/bin/env python3
"""Figures of the pre-stop geometry study, from the summary tables of each study period.

Reads the tables written by ``export_stop_geometry.py`` and draws two figures per period: the session range
against the 1 to 3 ATR stop band, and the gross and net R of each fixed stop by setup timeframe, against random
entries. The exposed period is drawn with its evidence note, which says it is descriptive only.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pandas as pd
from omegaconf import DictConfig, OmegaConf
from research_tools.evaluation.trade_ideas.export_trade_idea_figures import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_EVIDENCE,
    DEFAULT_STUDY,
)

from evaluation.trade_ideas.figures import (  # noqa: E402
    plot_fixed_stop_by_timeframe,
    plot_stop_range_by_timeframe,
)
from evaluation.trade_ideas.settings import TradeIdeaSettings, TradeIdeaStudy  # noqa: E402

SELECTION_NOTE = "Every candidate of the period; breakeven is off in the fixed-stop rows."
PLOT_REWARD_RISK = 2.0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--period", default=None, help="one study period; default all")
    parser.add_argument(
        "--evidence", type=Path, default=DEFAULT_EVIDENCE, help="evidence root folder"
    )
    parser.add_argument(
        "--study", type=Path, default=DEFAULT_STUDY, help="registered study periods YAML"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Write the two figures and a manifest for each requested period.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Process exit status ``0``.

    Raises:
        ValueError: If ``--period`` names a period the study does not define.
    """
    args = parse_args(argv)
    settings = TradeIdeaSettings.from_config(
        cast(DictConfig, OmegaConf.load(DEFAULT_CONFIG)), TradeIdeaStudy.from_yaml(args.study)
    )
    names = list(settings.periods) if args.period is None else [args.period]
    unknown = [name for name in names if name not in settings.periods]
    if unknown:
        raise ValueError(
            f"period {unknown[0]!r} is not in the study; it defines {sorted(settings.periods)}"
        )
    for name in names:
        slug = settings.period_slug(name)
        label = settings.period_label(name)
        note = settings.period_note(name) or SELECTION_NOTE
        base = args.evidence / f"stop_geometry_{slug}"
        tables = base / "tables"
        figures = base / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        ranges = pd.read_csv(tables / f"stop_geometry_ranges_by_timeframe_{slug}.csv")
        by_tf = pd.read_csv(tables / f"stop_geometry_by_timeframe_{slug}.csv")
        range_pdf = plot_stop_range_by_timeframe(
            ranges,
            figures / f"stop_range_by_timeframe_{slug}.pdf",
            period_label=label,
            note=note,
        )
        outcome_pdf = plot_fixed_stop_by_timeframe(
            by_tf,
            figures / f"fixed_stop_by_timeframe_{slug}.pdf",
            period_label=label,
            reward_risk=PLOT_REWARD_RISK,
            note=note,
        )
        manifest = {
            "schema": "stop geometry figures v1",
            "period": {
                "name": name,
                "slug": slug,
                "label": label,
                "exposed": name == settings.exposed_period,
            },
            "created_at_utc": datetime.now(UTC).isoformat(),
            "producer": "scripts/research/analysis/trade_ideas/export_stop_geometry_figures.py",
            "figures": [range_pdf.name, outcome_pdf.name],
            "tables": [
                f"stop_geometry_ranges_by_timeframe_{slug}.csv",
                f"stop_geometry_by_timeframe_{slug}.csv",
            ],
            "note": note,
        }
        (figures / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("wrote", range_pdf, outcome_pdf, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
