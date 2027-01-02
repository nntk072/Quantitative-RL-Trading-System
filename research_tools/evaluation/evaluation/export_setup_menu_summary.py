#!/usr/bin/env python3
"""How many setups a policy can choose between at each one-minute decision.

Reads the decision records of always-no-trade replays. That policy never holds a position, so
every record shows the menu a flat account is offered after the opening and news blocks. The
replayed period is checked against the training year before anything is written.

Usage: export_setup_menu_summary.py --out DIR NAME=BUNDLE_ROOT [NAME=BUNDLE_ROOT ...]
"""

from __future__ import annotations

import argparse
import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from artifacts.identity import file_sha256
from configuration import load_config
from decisioning.trade_setup import NO_TRADE_ID, trade_setup_candidate
from market_data.splits.definitions import get_split_config

# The last cash session of the year can close on the midnight bar of 1 January (local time).
MAX_BOUNDARY_STEPS = 1


def read_menu(decisions: Path, period_end: pd.Timestamp) -> pd.DataFrame:
    """Return one row per decision step with the size and make-up of the offered menu.

    Args:
        decisions: Decision log of the always-no-trade replay.
        period_end: First timestamp outside the development period.

    Returns:
        One row per decision step inside the period, with a ``month`` column.

    Raises:
        SystemExit: If more steps than the session-boundary allowance fall outside the period.
    """
    frame = pd.read_csv(decisions, usecols=["decision_bar_time", "eligible_trade_setup_ids"])
    bar_time = pd.to_datetime(frame["decision_bar_time"].str[:19])
    inside = bar_time < period_end
    dropped = int((~inside).sum())
    if dropped > MAX_BOUNDARY_STEPS:
        raise SystemExit(f"{decisions}: {dropped} steps lie after the development period")
    frame, bar_time = frame[inside], bar_time[inside]
    rows = []
    for text in frame["eligible_trade_setup_ids"]:
        setups = [trade_setup_candidate(i) for i in ast.literal_eval(text) if i != NO_TRADE_ID]
        rows.append(
            {
                "setups": len(setups),
                "both_directions": len({s.direction for s in setups}) > 1,
                "timeframes": len({s.setup_timeframe for s in setups}),
            }
        )
    menu = pd.DataFrame(rows)
    menu["month"] = bar_time.dt.strftime("%Y-%m").to_numpy()
    return menu


def summarize(menu: pd.DataFrame) -> dict[str, float]:
    """Return the choice measures of one menu table."""
    offered = menu[menu["setups"] > 0]
    return {
        "decision_steps": len(menu),
        "steps_with_setup": len(offered),
        "share_of_steps_with_setup": len(offered) / len(menu),
        "share_with_two_or_more": float((offered["setups"] >= 2).mean()),
        "share_with_both_directions": float(offered["both_directions"].mean()),
        "share_with_two_or_more_timeframes": float((offered["timeframes"] >= 2).mean()),
        "median_setups_when_offered": float(offered["setups"].median()),
        "max_setups": int(offered["setups"].max()),
    }


def main() -> int:
    """Write the menu summary, the monthly shares and the manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("replays", nargs="+", help="NAME=BUNDLE_ROOT of an always-no-trade replay")
    args = parser.parse_args()
    (args.out / "tables").mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, Any]] = []
    monthly: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}
    _, test_start = get_split_config(load_config())
    period_end = pd.Timestamp(test_start)
    for spec in args.replays:
        name, root = spec.split("=", 1)
        (decisions,) = Path(root).glob("*/always_no_trade/decisions.csv")
        menu = read_menu(decisions, period_end)
        summary.append({"menu": name, **summarize(menu)})
        monthly.extend(
            {"menu": name, "month": month, **summarize(group)}
            for month, group in menu.groupby("month")
        )
        inputs[name] = {"path": str(decisions), "sha256": file_sha256(decisions)}

    pd.DataFrame(summary).to_csv(args.out / "tables" / "menu_summary.csv", index=False)
    pd.DataFrame(monthly).to_csv(args.out / "tables" / "menu_by_month.csv", index=False)
    manifest = {
        "schema": "eligible setup menu v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "producer": "scripts/research/analysis/evaluation/export_setup_menu_summary.py",
        "producer_sha256": file_sha256(Path(__file__)),
        "inputs": inputs,
        "outputs": {
            str(p.relative_to(args.out)): file_sha256(p) for p in sorted(args.out.rglob("*.csv"))
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
