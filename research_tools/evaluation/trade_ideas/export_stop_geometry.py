#!/usr/bin/env python3
"""Pre-stop geometry of the trade-idea candidates for one period: fixed 1 to 3 ATR stops, session range, R exits.

For each candidate of the period, every fixed stop k times the ATR14 of its setup timeframe is priced with fixed
exits at 1R, 2R and 3R, before and after tick costs, and against random entries with the same geometry. The
session range so far and over the full cash session are reported in the same ATR units. The product's own
swing-stop trades (with breakeven on) are listed as the reference. Breakeven is off in the fixed-stop rows,
so the stop distance is the only geometry being compared.

Run it on a compute allocation: it loads the M1 bars and the tick quotes. Usage:
    export_stop_geometry.py --period <NAME> --work-root <folder> --tick-cache <parquet>
                            [--empty-dataset <dataset> ...]
The producer ``export_trade_idea_period.py`` must have written the period's rule, features and tick costs
to the same ``--work-root`` and ``--evidence`` folders first.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from omegaconf import DictConfig, OmegaConf
from research_tools.evaluation.trade_ideas.export_trade_idea_figures import (
    DEFAULT_CONFIG,
    DEFAULT_EVIDENCE,
    DEFAULT_STUDY,
    period_folder,
    sha256,
)
from research_tools.evaluation.trade_ideas.export_trade_idea_period import empty_dataset_overrides

from evaluation.trade_ideas.costs import load_tick_quotes
from evaluation.trade_ideas.settings import (
    TradeIdeaSettings,
    TradeIdeaStudy,
    hhmm,
    load_m1_bars,
    wall_clock,
)
from evaluation.trade_ideas.stop_geometry import (
    ATR_STOP_MULTIPLES,
    EXIT_DAY_END,
    EXIT_STOP,
    REWARD_RISK_EXITS,
    atr15_by_bar,
    fixed_stop_paths,
    own_atr_points,
    priced_fixed_stop,
    random_entry_paths,
    session_ranges,
    wall_to_utc_ns,
)

ROOT = Path(__file__).resolve().parents[3]
ATR_FEATURE_COLUMNS = [
    "datetime",
    "atr_points",
    *(f"{tf}_atr_points" for tf in ("M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")),
]


def load_config(empty_datasets: list[str]) -> DictConfig:
    """Base configuration, with the named datasets emptied so that their bars are not loaded.

    Args:
        empty_datasets: Configured dataset names whose bars are not loaded.

    Returns:
        The merged configuration.

    Raises:
        TypeError: If the merged configuration is not a mapping.
    """
    overrides = {"data": {"datasets": empty_dataset_overrides(empty_datasets)}}
    merged = OmegaConf.merge(OmegaConf.load(DEFAULT_CONFIG), OmegaConf.create(overrides))
    if not isinstance(merged, DictConfig):
        raise TypeError("the merged configuration is not a mapping")
    return merged


def candidate_frames(
    spec: dict[str, Any], cfg: DictConfig, settings: TradeIdeaSettings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Priced fixed-stop trades of every candidate, and the per-candidate ATR, session and product table.

    Args:
        spec: Period inputs.
        cfg: Resolved configuration.
        settings: Trade-idea settings.

    Returns:
        The long trade table (one row per candidate, fixed stop and reward:risk exit) and the candidate table
        (one row per candidate).

    Raises:
        ValueError: If a candidate lies outside the report periods.
    """
    rule = pd.read_parquet(spec["rule"])
    dec = pd.DatetimeIndex(rule["dec"])
    wall = wall_clock(dec, settings.wall_clock_tz)
    if not settings.in_any_period(wall).all():
        raise ValueError("a candidate lies outside the report periods")
    bars = load_m1_bars(cfg, settings)
    bar_ns = (
        pd.DatetimeIndex(bars.index).tz_convert("UTC").to_numpy(dtype="datetime64[ns]").view("i8")
    )
    bars_arrays = tuple(bars[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    dec_ns = dec.tz_convert("UTC").to_numpy(dtype="datetime64[ns]").view("i8")
    bar_at = np.searchsorted(bar_ns, dec_ns, side="right") - 1
    entry_at = bar_at + 1
    side = np.sign(rule["direction"].to_numpy(float)).astype(int)
    idea = rule["setup_family"].to_numpy(object)
    timeframe = rule["source_timeframe"].to_numpy(object)

    day = wall.normalize()
    minutes = (wall.hour * 60 + wall.minute).to_numpy()
    years = wall.year.to_numpy()
    close_minutes = hhmm(settings.day_close)
    end_at = np.searchsorted(
        bar_ns,
        wall_to_utc_ns(day + pd.Timedelta(minutes=close_minutes), settings.wall_clock_tz),
        side="right",
    )

    features = pq.read_table(spec["features"], columns=ATR_FEATURE_COLUMNS).to_pandas()
    if "datetime" in features.columns:
        features = features.set_index("datetime")
    own = own_atr_points(features, timeframe, dec_ns)
    atr15 = atr15_by_bar(bars)
    at_bar = np.clip(bar_at, 0, len(atr15) - 1)
    atr15_signal = atr15[at_bar]
    so_far_bar, full_bar = session_ranges(bars, cfg.session.tz, cfg.session.start, cfg.session.end)
    candidates = pd.DataFrame(
        {
            "idea": idea,
            "timeframe": timeframe,
            "own_atr_points": own,
            "session_so_far_points": so_far_bar[at_bar],
            "session_full_points": full_bar[at_bar],
            "product_stop_points": rule["stop_points"].to_numpy(float),
        }
    )

    max_slip = float(cfg.costs.slippage_points)
    breakeven_buffer = float(cfg.env.eod_risk.breakeven_buffer_pts)
    quotes = load_tick_quotes([spec["ticks"]])
    print("ticks", len(quotes.ts), flush=True)

    blocks = []
    for k in ATR_STOP_MULTIPLES:
        stop = k * own
        paths = fixed_stop_paths(entry_at, end_at, side, stop, bars_arrays, REWARD_RISK_EXITS)
        random = random_entry_paths(
            day,
            years,
            minutes,
            side,
            stop,
            atr15_signal,
            bars_arrays,
            bar_ns,
            atr15,
            wall_clock_tz=settings.wall_clock_tz,
            close_minutes=close_minutes,
            draws=settings.random_entry_draws,
            seed=settings.random_seed,
            reward_risk=REWARD_RISK_EXITS,
        )
        for rr in REWARD_RISK_EXITS:
            prefix = f"rr{rr:g}_"
            priced = priced_fixed_stop(
                dec,
                idea,
                timeframe,
                side,
                stop,
                paths[prefix + "gross"],
                paths[prefix + "won"],
                paths[prefix + "exit"],
                bars,
                quotes,
                max_slip=max_slip,
                breakeven_buffer=breakeven_buffer,
            )
            print(f"k={k:g} rr={rr:g} priced", flush=True)
            blocks.append(
                pd.DataFrame(
                    {
                        "idea": idea,
                        "timeframe": timeframe,
                        "k_atr": k,
                        "rr": rr,
                        "own_atr_points": own,
                        "stop_points": stop,
                        "gross": paths[prefix + "gross"],
                        "won": paths[prefix + "won"],
                        "how": paths[prefix + "how"],
                        "cost_points": priced["cost"],
                        "net": priced["net"],
                        "refused": priced["refused"],
                        "missing": priced["missing"],
                        "exit_name": priced["exit_name"],
                        "rnd_gross": random[f"rnd_rr{rr:g}_gross"],
                        "rnd_won": random[f"rnd_rr{rr:g}_won"],
                    }
                )
            )
    return pd.concat(blocks, ignore_index=True), candidates


def summarise(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Counts, exit shares and before- and after-cost means of the priced fixed-stop trades, by group.

    Only trades that are priced and not refused enter the means, so before and after costs compare the same
    trades. Random-entry means use the same candidates and are gross only.

    Args:
        frame: Long trade table from ``candidate_frames``.
        keys: Grouping columns.

    Returns:
        One row per group.
    """
    priced = frame[(frame.refused != 1) & (frame.missing != 1) & frame.net.notna()].copy()
    priced["is_stop"] = (priced.how == EXIT_STOP).astype(float)
    priced["is_target"] = (priced.won == 1).astype(float)
    priced["is_day_end"] = (priced.how == EXIT_DAY_END).astype(float)
    priced["cost_r"] = priced.cost_points / priced.stop_points
    return (
        priced.groupby(keys, observed=True)
        .agg(
            trades=("net", "size"),
            stop_share=("is_stop", "mean"),
            target_share=("is_target", "mean"),
            day_end_share=("is_day_end", "mean"),
            gross_mean_r=("gross", "mean"),
            net_mean_r=("net", "mean"),
            cost_points_mean=("cost_points", "mean"),
            cost_r_mean=("cost_r", "mean"),
            stop_points_median=("stop_points", "median"),
            random_gross_mean_r=("rnd_gross", "mean"),
            random_target_share=("rnd_won", "mean"),
        )
        .reset_index()
    )


def range_summary(candidates: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Session ranges and the product's swing stop, in own-timeframe ATR units, by group.

    Args:
        candidates: Per-candidate table from ``candidate_frames``.
        keys: Grouping columns.

    Returns:
        One row per group: quartiles of the range so far and the full session, the share of candidates whose
        full session range is under 1, 2 and 3 ATR, and the product's swing stop in ATR units.
    """
    c = candidates[candidates.own_atr_points.notna()].copy()
    c["session_so_far_atr"] = c.session_so_far_points / c.own_atr_points
    c["session_full_atr"] = c.session_full_points / c.own_atr_points
    c["product_stop_atr"] = c.product_stop_points / c.own_atr_points
    grouped = c.groupby(keys, observed=True)
    out = grouped.agg(
        candidates=("idea", "size"),
        own_atr_points_median=("own_atr_points", "median"),
        session_so_far_atr_p25=("session_so_far_atr", lambda s: s.quantile(0.25)),
        session_so_far_atr_median=("session_so_far_atr", "median"),
        session_so_far_atr_p75=("session_so_far_atr", lambda s: s.quantile(0.75)),
        session_full_atr_p25=("session_full_atr", lambda s: s.quantile(0.25)),
        session_full_atr_median=("session_full_atr", "median"),
        session_full_atr_p75=("session_full_atr", lambda s: s.quantile(0.75)),
        share_full_under_1atr=("session_full_atr", lambda s: float((s < 1.0).mean())),
        share_full_under_2atr=("session_full_atr", lambda s: float((s < 2.0).mean())),
        share_full_under_3atr=("session_full_atr", lambda s: float((s < 3.0).mean())),
        product_stop_candidates=("product_stop_atr", "count"),
        product_stop_atr_median=("product_stop_atr", "median"),
    )
    return out.reset_index()


def product_reference(spec: dict[str, Any], keys: list[str]) -> pd.DataFrame:
    """The product's own priced trades (swing stop, real target, breakeven on), by group, after tick costs.

    Args:
        spec: Period inputs; ``product_costs`` names the product's tick-cost table.
        keys: Grouping columns of the cost table; ``setup_family`` is renamed to ``idea``.

    Returns:
        One row per group with the trade count and the mean net R.
    """
    costs = pd.read_parquet(spec["product_costs"])
    priced = costs[costs.missing.fillna(0) != 1].dropna(subset=["net_tick"]).copy()
    priced = priced.rename(columns={"setup_family": "idea"})
    grouped = priced.groupby(keys, observed=True).agg(
        trades=("net_tick", "size"),
        net_mean_r=("net_tick", "mean"),
        gross_mean_r=("near_gross", "mean"),
        stop_points_median=("stop_points", "median"),
    )
    return grouped.reset_index()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--period", required=True, help="period name in the study file")
    parser.add_argument(
        "--work-root", type=Path, required=True, help="the producer's scratch folder"
    )
    parser.add_argument("--tick-cache", type=Path, required=True, help="tick cache parquet")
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
    """Price the fixed stops for one period and write the summaries and a manifest.

    Args:
        argv: Arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = parse_args(argv)
    cfg = load_config(args.empty_dataset)
    settings = TradeIdeaSettings.from_config(cfg, TradeIdeaStudy.from_yaml(args.study, args.period))
    slug = settings.period_slug(args.period)
    spec: dict[str, Any] = {
        "rule": period_folder(args.evidence, settings, args.period) / f"rule_{slug}.parquet",
        "features": args.work_root / f"trade_ideas_{slug}" / f"features_{slug}.parquet",
        "product_costs": args.work_root / f"trade_ideas_{slug}" / f"tick_costs_{slug}.parquet",
        "ticks": args.tick_cache,
        "label": settings.period_label(args.period),
    }
    out: Path = args.evidence / f"stop_geometry_{slug}"
    work = args.work_root / "stop_geometry" / slug
    work.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    trades, candidates = candidate_frames(spec, cfg, settings)
    trades.to_parquet(work / f"stop_geometry_trades_{slug}.parquet", index=False)
    candidates.to_parquet(work / f"stop_geometry_candidates_{slug}.parquet", index=False)

    everything = trades.assign(idea_all="all", timeframe_all="all")
    tables = {
        "stop_geometry_overall": summarise(everything, ["idea_all", "k_atr", "rr"]),
        "stop_geometry_by_idea": summarise(trades, ["idea", "k_atr", "rr"]),
        "stop_geometry_by_timeframe": summarise(everything, ["timeframe", "k_atr", "rr"]),
        "stop_geometry_by_idea_timeframe": summarise(trades, ["idea", "timeframe", "k_atr", "rr"]),
    }
    for name, table in tables.items():
        table.to_csv(out / "tables" / f"{name}_{slug}.csv", index=False)

    candidates_all = candidates.assign(idea_all="all", timeframe_all="all")
    ranges = {
        "stop_geometry_ranges_by_idea": range_summary(candidates, ["idea"]),
        "stop_geometry_ranges_by_timeframe": range_summary(candidates, ["timeframe"]),
        "stop_geometry_ranges_overall": range_summary(candidates_all, ["idea_all"]),
    }
    for name, table in ranges.items():
        table.to_csv(out / "tables" / f"{name}_{slug}.csv", index=False)

    reference = product_reference(spec, ["idea"])
    reference.to_csv(out / "tables" / f"product_reference_by_idea_{slug}.csv", index=False)

    manifest = {
        "schema": "stop geometry v1",
        "period": {"name": args.period, "slug": slug, "label": spec["label"]},
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/trade_ideas/export_stop_geometry.py",
        "candidates": int(len(candidates)),
        "trade_rows": int(len(trades)),
        "atr_stop_multiples": list(ATR_STOP_MULTIPLES),
        "reward_risk_exits": list(REWARD_RISK_EXITS),
        "breakeven": "off in the fixed-stop rows; on in the product reference",
        "entry": "next M1 open after the candidate's decision bar",
        "stop": "k times ATR14 of the setup timeframe at decision time, on the stop side",
        "exits": "fixed R targets, stop first on a shared bar, day close otherwise",
        "costs": "tick model of evaluation.trade_ideas.costs.tick_costs applied to each fixed exit",
        "random_entries": "gross only; product draws, stop scaled by M15 ATR",
        "inputs": {
            "rule_sha256": sha256(spec["rule"]),
            "features_sha256": sha256(spec["features"]),
            "ticks_sha256": sha256(spec["ticks"]),
        },
        "config_periods": {name: [str(lo), str(hi)] for name, (lo, hi) in settings.periods.items()},
        "evidence_note": settings.evidence_note,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
