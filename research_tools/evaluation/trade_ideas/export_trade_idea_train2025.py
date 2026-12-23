#!/usr/bin/env python3
"""Trade-idea report on the training year only, through the repository's report runner.

The replayed rule outcomes and the feature cache were built over the full data range. This
producer keeps only the rows whose decision falls in the training period, in the configured wall
clock, and drops every 2026 row before any stage reads it. The stored period list is reduced to
the training period, so the market-data loader cuts bars at the end of 2025. The costs, report
and gate stages are the runner's own functions, called in turn.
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
    / "training"
    / "US100.cash_ticks_v8-source-clock-quotes_train2025.parquet"
)
WORK = Path("/scratch/work/nguyenl37/qrl_runs/trade_ideas_train2025")
OUT = ROOT / "evidence" / "research" / "trade_ideas_train2025"
VARIANT = "train2025"
# The configured TEST period is emptied here (start equals end), so no 2026 bars are loaded.
TRAIN_ONLY_CONFIG = {
    "variants": {
        VARIANT: {
            "cfg": {
                "data": {
                    "datasets": {"testing": {"start_date": "2030-01-01", "end_date": "2030-01-02"}}
                },
                "evaluation": {
                    "trade_idea_report": {
                        "report_years": [2025],
                        "sample_orders": {
                            "order_by_year": {"2025": ["M1", "M5", "M15", "M30", "H1"], "2026": []}
                        },
                        "periods": {
                            "TRAIN": ["2025-01-02", "2026-01-01"],
                            "TEST": ["2026-01-01", "2026-01-01"],
                        },
                    }
                },
            }
        }
    }
}


def load_variant_config(config_path: Path, variant: str) -> DictConfig:
    """Merge one variant's overrides over the base config, as the runner does."""
    variants = json.loads(config_path.read_text())["variants"]
    merged = OmegaConf.merge(
        OmegaConf.load(BASE_CONFIG), OmegaConf.create(variants[variant]["cfg"])
    )
    if not isinstance(merged, DictConfig):
        raise TypeError(f"variant {variant!r} is not a mapping")
    return merged


def run_stage(argv: list[str]) -> None:
    """Run one stage of the repository's trade-idea runner, failing on a nonzero exit."""
    subprocess.run([sys.executable, str(RUNNER), *argv], check=True)


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    """Filter the inputs to the training period, then run the costs, report and gate stages."""
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    config_path = OUT / "resolved_configs_train2025.json"
    config_path.write_text(json.dumps(TRAIN_ONLY_CONFIG, indent=2), encoding="utf-8")

    cfg = load_variant_config(config_path, VARIANT)
    settings = TradeIdeaSettings.from_config(cfg)
    tz = settings.wall_clock_tz
    _, train_end = settings.periods["TRAIN"]

    rule = pd.read_parquet(SOURCE_RULE)
    rule_wall = wall_clock(pd.DatetimeIndex(rule["dec"]), tz)
    rule_keep = settings.in_period(rule_wall, "TRAIN")
    rule_train = rule.loc[rule_keep].reset_index(drop=True)
    if rule_wall[rule_keep].max() >= train_end:
        raise SystemExit("a training-period rule row reaches the 2026 wall clock")
    rule_path = WORK / "rule_train2025.parquet"
    rule_train.to_parquet(rule_path, index=False)
    rule_train.to_parquet(OUT / "rule_train2025.parquet", index=False)

    # The feature file stores its time column in the Helsinki zone. The read stops at the end of
    # the training period, so no 2026 row is loaded; the exact wall-clock mask follows.
    feat_path = WORK / "features_train2025.parquet"
    table = pq.read_table(
        SOURCE_FEATURES,
        filters=[
            ("datetime", ">=", pd.Timestamp("2025-01-01", tz=tz)),
            ("datetime", "<", pd.Timestamp(train_end, tz=tz)),
        ],
    )
    feat_wall = wall_clock(pd.DatetimeIndex(table["datetime"].to_pandas()), tz)
    feat_keep = settings.in_period(feat_wall, "TRAIN")
    if feat_wall[feat_keep].max() >= train_end:
        raise SystemExit("a training-period feature row reaches the 2026 wall clock")
    pq.write_table(table.filter(pa.array(feat_keep)), feat_path)
    feature_rows = int(feat_keep.sum())

    costs_path = WORK / "tick_costs_train2025.parquet"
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
            str(OUT / "trade_idea_report_train2025.pdf"),
            "--statistics",
            str(OUT / "trade_idea_statistics_train2025.csv"),
            "--work-dir",
            str(WORK / "report_work"),
        ]
    )
    run_stage(
        [
            "gate",
            *base,
            "--tick-costs",
            f"{settings.stop_rule}={costs_path}",
            "--year",
            "2025",
            "--out",
            str(OUT / "trade_idea_gate_cells_train2025.csv"),
        ]
    )

    costs = pd.read_parquet(costs_path)
    (OUT / "tables").mkdir(exist_ok=True)
    costs.to_csv(OUT / "tables" / "tick_costs_train2025.csv", index=False)
    manifest = {
        "schema": "trade-idea report, training year v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/trade_ideas/export_trade_idea_train2025.py",
        "producer_sha256": sha256(Path(__file__)),
        "inputs": {
            "rule": {"path": str(SOURCE_RULE), "sha256": sha256(SOURCE_RULE)},
            "features": {"path": str(SOURCE_FEATURES), "sha256": sha256(SOURCE_FEATURES)},
            "tick_cache": {"path": str(TICK_CACHE.relative_to(ROOT)), "sha256": sha256(TICK_CACHE)},
        },
        "training_rule_rows": int(len(rule_train)),
        "training_feature_rows": feature_rows,
        "tick_cost_rows": int(len(costs)),
        "train_period_wall_clock": ["2025-01-02", str(train_end)],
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
            {
                k: manifest[k]
                for k in ("training_rule_rows", "training_feature_rows", "tick_cost_rows")
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
