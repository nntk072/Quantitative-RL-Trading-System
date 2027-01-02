#!/usr/bin/env python3
"""Trade-idea report for one registered study period, through the repository's report runner.

The rule outcomes and the feature cache were built over the full data range. This producer keeps
only the rule and feature rows whose decision falls in the named period (wall clock, end exclusive)
and runs the runner's costs and report stages on them. The gate stage runs on every period except
the exposed one: the gate is a selection rule, and nothing is gated on the period the study has
already seen. Datasets named with ``--empty-dataset`` are emptied in the variant configuration, so
their bars are never loaded.

Usage:
  export_trade_idea_period.py --period <NAME> --source-run <folder> --tick-cache <parquet> --work-root <folder>
                              [--empty-dataset <dataset> ...]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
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

from evaluation.trade_ideas.settings import (  # noqa: E402
    TradeIdeaSettings,
    TradeIdeaStudy,
    wall_clock,
)

RUNNER = ROOT / "research_tools" / "evaluation" / "evaluation" / "run_trade_idea_report.py"
# Bars of an emptied dataset are read from a window that holds no data, so the loader loads none.
EMPTY_WINDOW = {"start_date": "2030-01-01", "end_date": "2030-01-02"}


def empty_dataset_overrides(names: list[str]) -> dict[str, dict[str, str]]:
    """Dataset overrides that empty each named dataset, so that its bars are not loaded.

    Args:
        names: Configured dataset names to empty.

    Returns:
        The ``datasets`` mapping of a configuration override.

    Raises:
        SystemExit: If a name is not a configured dataset.
    """
    known = OmegaConf.load(DEFAULT_CONFIG).data.datasets
    unknown = [name for name in names if name not in known]
    if unknown:
        raise SystemExit(f"empty-dataset names no configured dataset: {unknown}")
    return {name: dict(EMPTY_WINDOW) for name in names}


def load_variant_config(config_path: Path, variant: str) -> DictConfig:
    """Merge one variant's overrides over the base config, as the runner does.

    Args:
        config_path: Resolved-variants JSON file.
        variant: Variant name to load.

    Returns:
        The merged configuration.

    Raises:
        TypeError: If the merged configuration is not a mapping.
    """
    variants = json.loads(config_path.read_text())["variants"]
    merged = OmegaConf.merge(
        OmegaConf.load(DEFAULT_CONFIG), OmegaConf.create(variants[variant]["cfg"])
    )
    if not isinstance(merged, DictConfig):
        raise TypeError(f"variant {variant!r} in {config_path} is not a mapping")
    return merged


def run_stage(argv: list[str]) -> None:
    """Run one stage of the repository's trade-idea runner, failing on a nonzero exit.

    Args:
        argv: Arguments after the runner's script path.
    """
    subprocess.run([sys.executable, str(RUNNER), *argv], check=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the producer's command line.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--period", required=True, help="period name in the study file")
    parser.add_argument(
        "--source-run",
        type=Path,
        required=True,
        help="folder holding rule.parquet and features.parquet",
    )
    parser.add_argument("--tick-cache", type=Path, required=True, help="tick cache parquet")
    parser.add_argument(
        "--work-root", type=Path, required=True, help="scratch folder for intermediate files"
    )
    parser.add_argument(
        "--evidence", type=Path, default=DEFAULT_EVIDENCE, help="evidence root folder"
    )
    parser.add_argument(
        "--study", type=Path, default=DEFAULT_STUDY, help="registered study periods YAML"
    )
    parser.add_argument(
        "--empty-dataset",
        action="append",
        default=[],
        help="configured dataset whose bars are not loaded; repeat for each",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Filter the inputs to one period, then run the costs and report stages (and the gate when not exposed).

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Process exit status ``0``.

    Raises:
        SystemExit: If an unknown dataset is named, or a row of the period falls outside it.
    """
    args = parse_args(argv)
    name = args.period
    variant = name.lower()
    args.work_root.mkdir(parents=True, exist_ok=True)
    config_path = args.work_root / f"resolved_configs_{variant}.json"
    overrides = {"data": {"datasets": empty_dataset_overrides(args.empty_dataset)}}
    config_path.write_text(
        json.dumps({"variants": {variant: {"cfg": overrides}}}, indent=2), encoding="utf-8"
    )

    study = TradeIdeaStudy.from_yaml(args.study, name)
    cfg = load_variant_config(config_path, variant)
    settings = TradeIdeaSettings.from_config(cfg, study)
    tz = settings.wall_clock_tz
    lo, hi = settings.periods[name]
    exposed = settings.exposed_period == name
    slug = settings.period_slug(name)
    work = args.work_root / f"trade_ideas_{slug}"
    out = period_folder(args.evidence, settings, name)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    rule = pd.read_parquet(args.source_run / "rule.parquet")
    rule_wall = wall_clock(pd.DatetimeIndex(rule["dec"]), tz)
    rule_keep = settings.in_period(rule_wall, name)
    rule_period = rule.loc[rule_keep].reset_index(drop=True)
    if rule_wall[rule_keep].max() >= hi:
        raise SystemExit(f"a {name} rule row reaches past the end of the period")
    rule_path = work / f"rule_{slug}.parquet"
    rule_period.to_parquet(rule_path, index=False)
    rule_period.to_parquet(out / f"rule_{slug}.parquet", index=False)

    # The feature file stores its time column in the Helsinki zone. The read starts a day early and
    # stops at the period end, so it holds every row of the period; the exact wall-clock mask follows.
    feat_source = args.source_run / "features.parquet"
    table = pq.read_table(
        feat_source,
        filters=[
            ("datetime", ">=", pd.Timestamp(lo, tz=tz) - pd.Timedelta(days=1)),
            ("datetime", "<", pd.Timestamp(hi, tz=tz)),
        ],
    )
    feat_wall = wall_clock(pd.DatetimeIndex(table["datetime"].to_pandas()), tz)
    feat_keep = settings.in_period(feat_wall, name)
    if feat_wall[feat_keep].max() >= hi:
        raise SystemExit(f"a {name} feature row reaches past the end of the period")
    feat_path = work / f"features_{slug}.parquet"
    pq.write_table(table.filter(pa.array(feat_keep)), feat_path)
    feature_rows = int(feat_keep.sum())

    costs_path = work / f"tick_costs_{slug}.parquet"
    base = ["--resolved-configs", str(config_path), "--variant", variant, "--period", name]
    run_stage(
        [
            "costs",
            *base,
            "--rule",
            str(rule_path),
            "--tick-file",
            str(args.tick_cache),
            "--out",
            str(costs_path),
        ]
    )
    run_stage(
        [
            "report",
            *base,
            "--rule",
            str(rule_path),
            "--tick-costs",
            str(costs_path),
            "--features",
            str(feat_path),
            "--out",
            str(out / f"trade_idea_report_{slug}.pdf"),
            "--statistics",
            str(out / f"trade_idea_statistics_{slug}.csv"),
            "--work-dir",
            str(work / "report_work"),
            "--taken-trades",
            str(out / f"taken_trades_{slug}.parquet"),
            "--joint-trades",
            str(out / f"joint_portfolio_trades_{slug}.parquet"),
            "--joint-summary",
            str(out / f"joint_portfolio_summary_{slug}.csv"),
        ]
    )
    if not exposed:
        years = set(range(lo.year, (hi - pd.Timedelta(days=1)).year + 1))
        if len(years) != 1:
            raise SystemExit(
                f"the gate needs a period inside one calendar year; {name} spans {sorted(years)}"
            )
        run_stage(
            [
                "gate",
                *base,
                "--tick-costs",
                f"{settings.stop_rule}={costs_path}",
                "--year",
                str(lo.year),
                "--out",
                str(out / f"trade_idea_gate_cells_{slug}.csv"),
            ]
        )

    costs = pd.read_parquet(costs_path)
    (out / "tables").mkdir(exist_ok=True)
    costs.to_csv(out / "tables" / f"tick_costs_{slug}.csv", index=False)
    manifest = {
        "schema": "trade-idea period report v1",
        "period": {
            "name": name,
            "slug": slug,
            "label": settings.period_label(name),
            "exposed": exposed,
        },
        "role": (
            "exposed report period; descriptive only; no selection, gating or tuning on this period"
            if exposed
            else "selection period; the gate stage runs on it"
        ),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": relative(Path(__file__)),
        "producer_sha256": sha256(Path(__file__)),
        "inputs": {
            "rule": {
                "path": relative(args.source_run / "rule.parquet"),
                "sha256": sha256(args.source_run / "rule.parquet"),
            },
            "features": {"path": relative(feat_source), "sha256": sha256(feat_source)},
            "tick_cache": {"path": relative(args.tick_cache), "sha256": sha256(args.tick_cache)},
        },
        "empty_datasets": list(args.empty_dataset),
        "period_rule_rows": int(len(rule_period)),
        "period_feature_rows": feature_rows,
        "tick_cost_rows": int(len(costs)),
        "period_wall_clock_end_exclusive": [str(lo.date()), str(hi.date())],
        "resolved_config": relative(config_path),
        "outputs": {
            str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: manifest[k] for k in ("period_rule_rows", "period_feature_rows", "tick_cost_rows")}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
