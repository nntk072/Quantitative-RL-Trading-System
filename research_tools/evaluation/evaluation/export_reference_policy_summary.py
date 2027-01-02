#!/usr/bin/env python3
"""Summary of the non-learned reference policies on one development fold.

Reads the metrics of every reference policy bundle produced by the matched-setup baseline
runner: the deterministic policies (always no trade, structure priority, technical rule) and the
random eligible-setup policy, one bundle per policy seed. The evaluation period is checked
against the development role before any figure or table is written. Learned policies are not
read.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from artifacts.identity import file_sha256
from configuration import load_config
from market_data.splits.definitions import get_split_config

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "evidence" / "research" / "reference_policies_fold1"
DETERMINISTIC = ("always_no_trade", "structure_priority", "technical_rule")
METRIC_KEYS = (
    "n_trades",
    "total_pnl",
    "total_return_pct",
    "max_drawdown",
    "profit_factor",
    "expectancy",
    "win_rate",
    "breach_count",
    "ruin_event_observed",
    "time_to_ruin_sessions",
)


def read_bundle(bundle: Path, development_end: pd.Timestamp) -> list[dict[str, object]]:
    """Return one row per policy in a bundle, with its metrics and evaluation period.

    Args:
        bundle: Matched-baseline bundle directory, one subdirectory per policy.
        development_end: First timestamp outside the development period; an evaluation that
            reaches it is refused.

    Returns:
        One row per deterministic or random eligible-setup policy.
    """
    rows: list[dict[str, object]] = []
    for policy_dir in sorted(p for p in bundle.iterdir() if p.is_dir()):
        policy = policy_dir.name
        if policy not in DETERMINISTIC and policy != "random_eligible_setup":
            continue
        metadata = json.loads((policy_dir / "policy_metadata.json").read_text(encoding="utf-8"))
        start = pd.Timestamp(metadata["evaluation_start"]).tz_localize(None)
        end = pd.Timestamp(metadata["evaluation_end"]).tz_localize(None)
        if end >= development_end:
            raise SystemExit(f"{bundle.name}/{policy} ends {end}: outside the development period")
        metrics = json.loads((policy_dir / "metrics.json").read_text(encoding="utf-8"))
        row: dict[str, object] = {
            "policy": policy,
            "policy_seed": metadata.get("seed") if policy == "random_eligible_setup" else None,
            "evaluation_start": str(start.date()),
            "evaluation_end": str(end.date()),
            "period_role": metadata.get("period_role"),
            "bundle": bundle.name,
            "metrics_sha256": file_sha256(policy_dir / "metrics.json"),
        }
        for key in METRIC_KEYS:
            row[key] = metrics.get(key)
        rows.append(row)
    return rows


def main() -> int:
    """Collect the reference-policy metrics and write the table and manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True, help="Matched-baseline bundle root.")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out = args.out
    (out / "tables").mkdir(parents=True, exist_ok=True)

    _, test_start = get_split_config(load_config())
    development_end = pd.Timestamp(test_start)
    rows: list[dict[str, object]] = []
    for bundle in sorted(p for p in args.bundles.iterdir() if p.is_dir()):
        rows.extend(read_bundle(bundle, development_end))
    if not rows:
        raise SystemExit(f"no reference-policy bundles under {args.bundles}")
    frame = pd.DataFrame(rows)
    frame["policy_order"] = frame["policy"].map(
        {p: i for i, p in enumerate(DETERMINISTIC + ("random_eligible_setup",))}
    )
    frame = frame.sort_values(["policy_order", "policy_seed"], na_position="first").drop(
        columns="policy_order"
    )
    frame.to_csv(out / "tables" / "reference_policy_metrics_by_seed.csv", index=False)

    random_rows = frame[frame["policy"] == "random_eligible_setup"]
    summary = []
    for policy in DETERMINISTIC:
        row = frame[frame["policy"] == policy]
        summary.append({"policy": policy, "seeds": 1, **row.iloc[0][list(METRIC_KEYS)].to_dict()})
    if len(random_rows):
        numeric = random_rows[
            [
                "n_trades",
                "total_pnl",
                "total_return_pct",
                "max_drawdown",
                "profit_factor",
                "expectancy",
                "win_rate",
                "breach_count",
            ]
        ].astype(float)
        summary.append(
            {
                "policy": "random_eligible_setup (median of seeds)",
                "seeds": int(len(random_rows)),
                **numeric.median().to_dict(),
                "ruin_event_observed": int(random_rows["ruin_event_observed"].astype(bool).sum()),
                "time_to_ruin_sessions": None,
            }
        )
    pd.DataFrame(summary).to_csv(out / "tables" / "reference_policy_summary_fold1.csv", index=False)

    manifest = {
        "schema": "reference policies, fold 1 v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/evaluation/export_reference_policy_summary.py",
        "producer_sha256": file_sha256(Path(__file__)),
        "bundles_root": str(args.bundles),
        "bundles": sorted({str(r["bundle"]) for r in rows}),
        "period_role": sorted({str(r["period_role"]) for r in rows}),
        "evaluation_window": [
            str(frame["evaluation_start"].min()),
            str(frame["evaluation_end"].max()),
        ],
        "outputs": {
            str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file()
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(pd.DataFrame(summary).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
