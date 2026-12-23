#!/usr/bin/env python3
"""Trade-idea joint portfolio on the exposed 2026 report period, through the repository's runner.

The period is the configured TEST period. The configuration describes it as already seen ("it
describes, it proves nothing"), so every output here is descriptive. Nothing is tuned, gated or
selected on it: the ideas, timeframes, stop rule, tick costs, daily cap and pause are the values
the training-year run used, and the gate stage is not run on this period.

The producer keeps only rule and feature rows whose decision falls in the test period, in the
configured wall clock, and costs them from the tick cache of the testing window. The report stage
then writes the per-idea statistics, the taken trades, and the joint portfolio of every idea and
timeframe run as one system (scope ``all``) and of each idea across its timeframes.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from omegaconf import DictConfig, OmegaConf

from evaluation.trade_ideas.settings import TradeIdeaSettings, wall_clock

ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "config" / "base" / "default.yaml"
RUNNER = ROOT / "research_tools" / "evaluation" / "evaluation" / "run_trade_idea_report.py"
RUN_ROOT = ROOT / "logs" / "agents" / "quantitative_trading_engineer" / "20261211_trade_idea_zones"
SOURCE_RULE = RUN_ROOT / "rule.parquet"
SOURCE_FEATURES = RUN_ROOT / "features.parquet"
TICK_CACHE = (
    ROOT
    / "cache"
    / "train_test_2025_2026"
    / "testing"
    / "US100.cash_ticks_v8-source-clock-quotes.parquet"
)
WORK = Path("/scratch/work/nguyenl37/qrl_runs/trade_ideas_test2026")
OUT = ROOT / "evidence" / "research" / "trade_ideas_test2026"
VARIANT = "test2026"
# Only the report years change: the trades are those of the test period, and the periods, ideas,
# timeframes, costs and rules come unchanged from the base configuration.
TEST_CONFIG = {
    "variants": {VARIANT: {"cfg": {"evaluation": {"trade_idea_report": {"report_years": [2026]}}}}}
}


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
        OmegaConf.load(BASE_CONFIG), OmegaConf.create(variants[variant]["cfg"])
    )
    if not isinstance(merged, DictConfig):
        raise TypeError(f"variant {variant!r} is not a mapping")
    return merged


def run_stage(argv: list[str]) -> None:
    """Run one stage of the repository's trade-idea runner, failing on a nonzero exit.

    Args:
        argv: Arguments after the runner's script path.
    """
    subprocess.run([sys.executable, str(RUNNER), *argv], check=True)


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``, read in blocks.

    Args:
        path: File to hash.

    Returns:
        The digest as a lowercase hex string.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    """Filter the rule and feature inputs to the test period, then run the costs and report stages.

    Returns:
        Process exit status ``0``.

    Raises:
        SystemExit: If a row of the test period falls outside it on the wall clock.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    config_path = OUT / "resolved_configs_test2026.json"
    config_path.write_text(json.dumps(TEST_CONFIG, indent=2), encoding="utf-8")

    cfg = load_variant_config(config_path, VARIANT)
    settings = TradeIdeaSettings.from_config(cfg)
    tz = settings.wall_clock_tz
    test_lo, test_hi = settings.periods["TEST"]

    rule = pd.read_parquet(SOURCE_RULE)
    rule_wall = wall_clock(pd.DatetimeIndex(rule["dec"]), tz)
    rule_keep = settings.in_period(rule_wall, "TEST")
    rule_test = rule.loc[rule_keep].reset_index(drop=True)
    if rule_wall[rule_keep].max() >= test_hi:
        raise SystemExit("a test-period rule row reaches past the end of the test period")
    rule_path = WORK / "rule_test2026.parquet"
    rule_test.to_parquet(rule_path, index=False)
    rule_test.to_parquet(OUT / "rule_test2026.parquet", index=False)

    feat_path = WORK / "features_test2026.parquet"
    table = pq.read_table(
        SOURCE_FEATURES,
        filters=[
            ("datetime", ">=", pd.Timestamp(test_lo, tz=tz)),
            ("datetime", "<", pd.Timestamp(test_hi, tz=tz)),
        ],
    )
    feat_wall = wall_clock(pd.DatetimeIndex(table["datetime"].to_pandas()), tz)
    feat_keep = settings.in_period(feat_wall, "TEST")
    if feat_wall[feat_keep].max() >= test_hi:
        raise SystemExit("a test-period feature row reaches past the end of the test period")
    pq.write_table(table.filter(pa.array(feat_keep)), feat_path)
    feature_rows = int(feat_keep.sum())

    costs_path = WORK / "tick_costs_test2026.parquet"
    base = ["--resolved-configs", str(config_path), "--variant", VARIANT]
    run_stage(
        [
            "costs",
            *base,
            "--rule",
            str(rule_path),
            "--tick-file",
            str(TICK_CACHE),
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
            str(WORK / "trade_idea_report_test2026.pdf"),
            "--statistics",
            str(OUT / "trade_idea_statistics_test2026.csv"),
            "--work-dir",
            str(WORK / "report_work"),
            "--taken-trades",
            str(OUT / "taken_trades_test2026.parquet"),
            "--joint-trades",
            str(OUT / "joint_portfolio_trades_test2026.parquet"),
            "--joint-summary",
            str(OUT / "joint_portfolio_summary_test2026.csv"),
        ]
    )

    costs = pd.read_parquet(costs_path)
    (OUT / "tables").mkdir(exist_ok=True)
    costs.to_csv(OUT / "tables" / "tick_costs_test2026.csv", index=False)
    manifest = {
        "schema": "trade-idea report, exposed 2026 report period, descriptive v1",
        "role": "exposed report period; descriptive only; no selection, gating or tuning on this period",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/trade_ideas/export_trade_idea_test2026.py",
        "producer_sha256": sha256(Path(__file__)),
        "inputs": {
            "rule": {"path": str(SOURCE_RULE), "sha256": sha256(SOURCE_RULE)},
            "features": {"path": str(SOURCE_FEATURES), "sha256": sha256(SOURCE_FEATURES)},
            "tick_cache": {"path": str(TICK_CACHE.relative_to(ROOT)), "sha256": sha256(TICK_CACHE)},
        },
        "test_period_wall_clock": [str(test_lo.date()), str(test_hi.date())],
        "test_rule_rows": int(len(rule_test)),
        "test_feature_rows": feature_rows,
        "tick_cost_rows": int(len(costs)),
        "resolved_config": str(config_path.relative_to(ROOT)),
        "outputs": {
            str(p.relative_to(OUT)): sha256(p) for p in sorted(OUT.rglob("*")) if p.is_file()
        },
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: manifest[k] for k in ("test_rule_rows", "test_feature_rows", "tick_cost_rows")}
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
