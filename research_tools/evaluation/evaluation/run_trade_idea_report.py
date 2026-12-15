"""Trade-idea report: rule outcomes, tick costs and the PDF, from a replay, its features and a resolved config.

Stages (run in this order; each writes the file the next one reads):

  outcomes  replay orders + features + resolved config -> outcome table (one row per signal)
  costs     outcome table + tick quotes                -> tick-cost table (net R from the quotes)
  report    outcome table + tick-cost table + features -> statistics CSV and PDF
  gate      tick-cost tables of one year -> cell table and expectancy gate verdict

Every setting comes from ``evaluation.trade_idea_report`` in the resolved config, merged over
``config/base/default.yaml`` so the new keys apply to older resolved snapshots.

usage:
  run_trade_idea_report.py outcomes --resolved-configs <json> [--variant <name>] --orders <orders.parquet> --features <features.parquet> --out <rule.parquet>
  run_trade_idea_report.py costs --resolved-configs <json> [--variant <name>] --rule <rule.parquet> --tick-file <parquet> [--tick-file <parquet> ...] --out <tick_costs.parquet>
  run_trade_idea_report.py report --resolved-configs <json> [--variant <name>] --rule <rule.parquet> --tick-costs <tick_costs.parquet> --features <features.parquet> --out <report.pdf> --statistics <csv> --work-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from evaluation.trade_ideas.costs import load_tick_quotes, tick_costs
from evaluation.trade_ideas.gate import cell_gate
from evaluation.trade_ideas.outcomes import trade_rule_outcomes
from evaluation.trade_ideas.report import ReportInputs, write_report
from evaluation.trade_ideas.settings import TradeIdeaSettings, load_m1_bars
from evaluation.trade_ideas.statistics import (
    PauseRule,
    overlap,
    prepare_signals,
    results_by_idea_timeframe,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = REPO_ROOT / "config" / "base" / "default.yaml"


def load_config(resolved: Path, variant: str | None) -> DictConfig:
    """Return one variant's resolved config merged over the base config.

    Keys added to the base config after the snapshot was written are therefore
    present in the result. A ``None`` variant selects the only variant in the file.

    Args:
        resolved: Path to a resolved-variants JSON file with a ``variants`` mapping
            of variant name to ``{"cfg": ...}``.
        variant: Variant name to load, or ``None`` when the file holds exactly one.

    Returns:
        The merged configuration as a ``DictConfig``.

    Raises:
        SystemExit: If ``variant`` is ``None`` and the file holds zero or several variants.
        TypeError: If the selected variant's merged configuration is not a mapping.
    """
    data = json.loads(resolved.read_text())
    variants = data["variants"]
    if variant is None:
        if len(variants) != 1:
            raise SystemExit(f"--variant is required: {resolved} holds {sorted(variants)}")
        variant = next(iter(variants))
    merged = OmegaConf.merge(
        OmegaConf.load(BASE_CONFIG), OmegaConf.create(variants[variant]["cfg"])
    )
    if not isinstance(merged, DictConfig):
        raise TypeError(f"variant {variant!r} in {resolved} is not a mapping")
    return merged


def _outcomes(args: argparse.Namespace) -> int:
    cfg = load_config(args.resolved_configs, args.variant)
    settings = TradeIdeaSettings.from_config(cfg)
    bars = load_m1_bars(cfg, settings)
    rule = trade_rule_outcomes(pd.read_parquet(args.orders), args.features, bars, cfg, settings)
    rule.to_parquet(args.out, index=False)
    print(
        "stop rule:",
        settings.stop_rule,
        "| signals",
        len(rule),
        "| with a stop",
        int(rule.stop_points.notna().sum()),
        "| with a target",
        int(rule.any_level.sum()),
        flush=True,
    )
    print(
        "with a zone",
        int(rule.zoned.sum()),
        "| median stop points by timeframe",
        rule.groupby("source_timeframe").stop_points.median().round(1).to_dict(),
        flush=True,
    )
    return 0


def _costs(args: argparse.Namespace) -> int:
    cfg = load_config(args.resolved_configs, args.variant)
    settings = TradeIdeaSettings.from_config(cfg)
    bars = load_m1_bars(cfg, settings)
    quotes = load_tick_quotes([Path(p) for p in args.tick_file])
    print("ticks", len(quotes.ts), flush=True)
    res = tick_costs(
        pd.read_parquet(args.rule),
        bars,
        quotes,
        max_slip=float(cfg.costs.slippage_points),
        breakeven_buffer=float(cfg.env.eod_risk.breakeven_buffer_pts),
    )
    res.to_parquet(args.out, index=False)
    ok = res[res.missing.isna() & res.cost.notna()]
    print(
        "trades with tick costs",
        len(ok),
        "| missing quotes",
        int(res.missing.fillna(0).sum()),
        "| entries refused above the cap",
        int(res.refused.fillna(0).sum()),
        flush=True,
    )
    print(
        f"cost points (tick): mean {ok.cost.mean():.2f} median {ok.cost.median():.2f}",
        flush=True,
    )
    print(f"net R (tick cost) mean {ok.net_tick.mean():.3f}", flush=True)
    print(
        ok.groupby("kind")
        .agg(n=("cost", "size"), cost=("cost", "mean"), net=("net_tick", "mean"))
        .round(3)
        .to_string(),
        flush=True,
    )
    return 0


def _report(args: argparse.Namespace) -> int:
    cfg = load_config(args.resolved_configs, args.variant)
    settings = TradeIdeaSettings.from_config(cfg)
    bars = load_m1_bars(cfg, settings)
    rule = pd.read_parquet(args.rule)
    costs_table = pd.read_parquet(args.tick_costs)
    live = prepare_signals(rule, costs_table, bars, settings)
    results, taken_by = results_by_idea_timeframe(live, settings)
    results.to_csv(args.statistics, index=False)
    inputs = ReportInputs(
        settings=settings,
        live=live,
        results=results,
        taken_by=taken_by,
        overlap=overlap(live, settings),
        pause_rules=[
            PauseRule(label, after_any, after_loss)
            for label, after_any, after_loss in settings.pause_rules
        ],
        bars=bars,
        features_path=args.features,
        max_slip=float(cfg.costs.slippage_points),
        breakeven_buffer=float(cfg.env.eod_risk.breakeven_buffer_pts),
    )
    write_report(args.out, inputs, args.work_dir)
    return 0


def _gate(args: argparse.Namespace) -> int:
    """Run the cell expectancy gate over tick-cost tables and write the cell table CSV.

    Each ``--tick-costs`` item is ``RULE=PATH``; later items with the same rule
    name overwrite earlier ones.

    Args:
        args: Parsed ``gate`` arguments with ``resolved_configs``, ``variant``,
            ``tick_costs``, ``year``, and ``out``.

    Returns:
        Process exit status ``0``.

    Raises:
        SystemExit: If an ``--tick-costs`` item is not of the form ``RULE=PATH``
            with both parts non-empty.
        SystemExit: If the variant selection in ``load_config`` is ambiguous.
    """
    cfg = load_config(args.resolved_configs, args.variant)
    gate_cfg = cfg.evaluation.trade_idea_report.gate
    tables: dict[str, pd.DataFrame] = {}
    for item in args.tick_costs:
        rule, sep, path = item.partition("=")
        if not sep or not rule or not path:
            raise SystemExit(f"--tick-costs expects RULE=PATH, got {item!r}")
        tables[rule] = pd.read_parquet(path)
    cells, verdict = cell_gate(
        tables,
        year=args.year,
        max_entry_points=float(cfg.costs.slippage_points),
        min_cell_n=int(gate_cfg.min_cell_n),
        stress_multiplier=float(gate_cfg.stress_multiplier),
    )
    cells.to_csv(args.out, index=False)
    print(
        f"cells {verdict['n_cells']} | eligible {verdict['n_eligible_cells']} "
        f"(n >= {verdict['min_cell_n']} at both costs) | passing {len(verdict['passing_cells'])} "
        f"| verdict {verdict['verdict']}",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one subcommand per report stage.

    Every subcommand takes ``--resolved-configs`` and an optional ``--variant``;
    the module docstring is the parser description.

    Returns:
        The configured ``ArgumentParser``. Each subcommand stores its handler in
        the ``run`` default.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        """Add the arguments shared by every stage to subparser ``p``.

        Args:
            p: Subparser to which the options shared by every stage are added.
        """
        p.add_argument(
            "--resolved-configs",
            type=Path,
            required=True,
            help="resolved variants JSON (variants -> cfg)",
        )
        p.add_argument("--variant", default=None, help="variant name in the resolved configs file")

    outcomes = sub.add_parser("outcomes", help="rule outcome of every replayed signal")
    common(outcomes)
    outcomes.add_argument("--orders", type=Path, required=True, help="replay orders.parquet")
    outcomes.add_argument("--features", type=Path, required=True, help="feature cache parquet")
    outcomes.add_argument("--out", type=Path, required=True)
    outcomes.set_defaults(run=_outcomes)

    costs = sub.add_parser("costs", help="tick-quote cost of every outcome row")
    common(costs)
    costs.add_argument("--rule", type=Path, required=True)
    costs.add_argument(
        "--tick-file",
        action="append",
        required=True,
        help="tick quote parquet (repeat for each file)",
    )
    costs.add_argument("--out", type=Path, required=True)
    costs.set_defaults(run=_costs)

    report = sub.add_parser("report", help="statistics CSV and trade-idea PDF")
    common(report)
    report.add_argument("--rule", type=Path, required=True)
    report.add_argument("--tick-costs", type=Path, required=True)
    report.add_argument("--features", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True, help="output PDF")
    report.add_argument(
        "--statistics", type=Path, required=True, help="output CSV of idea by timeframe by year"
    )
    report.add_argument(
        "--work-dir", type=Path, required=True, help="folder for the sample-order chart images"
    )
    report.set_defaults(run=_report)

    gate = sub.add_parser("gate", help="cell expectancy gate on the tick-costed trades of one year")
    common(gate)
    gate.add_argument(
        "--tick-costs",
        action="append",
        required=True,
        help="RULE=PATH tick-cost table (repeat for each stop rule)",
    )
    gate.add_argument("--year", type=int, required=True, help="calendar year of the trades (train)")
    gate.add_argument("--out", type=Path, required=True, help="output cell table CSV")
    gate.set_defaults(run=_gate)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, run the selected stage, and return its exit status.

    Args:
        argv: Argument list without the program name, or ``None`` to read ``sys.argv``.

    Returns:
        The selected stage's return value, currently always ``0``.

    Raises:
        SystemExit: If argument parsing fails, or a stage raises ``SystemExit``
            (for example an ambiguous ``--variant``).
    """
    args = build_parser().parse_args(argv)
    return int(args.run(args))


if __name__ == "__main__":
    sys.exit(main())
