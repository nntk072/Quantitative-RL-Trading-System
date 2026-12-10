#!/usr/bin/env python3
"""Synthesize E08 RQ1 common-replay selection, RQ2/RQ3 paired inference, and completion inventory.

Reads canonical E00-E06/E08 campaign CSV/JSON files, joins common-replay candidate
selections for A/B/C/baselines (keeping P explicitly non-applicable for RQ1),
computes two-sided exact sign-flip tests and 10,000-draw seed-42 paired bootstrap
intervals across all designated seeds (preserving breached paths), and emits E08
synthesis artifacts.
"""

from __future__ import annotations

import argparse
import csv
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from research_tools.evaluation.evidence.analyze_paired_seed_results import (
    BOOTSTRAP_DRAWS,
    _sign_flip_p_value,
    _student_t_critical_value,
)

from artifacts.atomic import write_json_atomic
from evaluation.candidate_outcomes import (
    CandidateEpisodeSelectionRecord,
    summarize_common_replay_by_stratum,
    summarize_common_replay_selection,
)


def _paired_contrast(
    *,
    comparison_id: str,
    control_label: str,
    treatment_label: str,
    seeds: list[int],
    control_vals: list[float],
    treatment_vals: list[float],
    metric: str,
    role: str,
    rng_seed: int = 42,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    if len(seeds) != len(control_vals) or len(seeds) != len(treatment_vals) or not seeds:
        return {
            "comparison_id": comparison_id,
            "control": control_label,
            "treatment": treatment_label,
            "metric": metric,
            "role": role,
            "status": "INCOMPLETE_COHORT",
            "n_pairs": min(len(control_vals), len(treatment_vals)),
        }
    c_arr = np.asarray(control_vals, dtype=np.float64)
    t_arr = np.asarray(treatment_vals, dtype=np.float64)
    diff = t_arr - c_arr
    n = len(diff)
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_diff = sd_diff / math.sqrt(n) if n > 1 else 0.0
    t_crit = _student_t_critical_value(0.975, n - 1) if n > 1 else float("nan")
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(bootstrap_draws, n))
    boot_means = diff[idx].mean(axis=1)
    p_val, p_method = _sign_flip_p_value(diff, rng_seed=rng_seed, alternative="two-sided")
    return {
        "comparison_id": comparison_id,
        "control": control_label,
        "treatment": treatment_label,
        "metric": metric,
        "role": role,
        "status": "COMPLETED",
        "n_pairs": n,
        "seeds": seeds,
        "mean_control": float(np.mean(c_arr)),
        "mean_treatment": float(np.mean(t_arr)),
        "mean_treatment_minus_control": mean_diff,
        "median_treatment_minus_control": float(np.median(diff)),
        "sd_of_paired_differences": sd_diff,
        "paired_student_t_ci_95pct": (
            [mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff]
            if n > 1 and math.isfinite(t_crit)
            else None
        ),
        "paired_seed_bootstrap_ci_95pct": [
            float(x) for x in np.quantile(boot_means, [0.025, 0.975])
        ],
        "sign_flip_p_value_two_sided": float(p_val),
        "sign_flip_method": p_method,
        "seed_level_differences": [
            {"seed": s, "control": float(cv), "treatment": float(tv), "difference": float(d)}
            for s, cv, tv, d in zip(seeds, c_arr, t_arr, diff, strict=True)
        ],
    }


def _records_from_trades_csv(
    trades_path: Path,
    *,
    symbol: str,
    outcome_lookup: dict[tuple[str, int, str, str], tuple[str, float | None, str | None]],
) -> list[CandidateEpisodeSelectionRecord]:
    """Build RQ1 selection records from an account-path trades CSV + outcome lookup."""
    if not trades_path.is_file():
        return []
    df = pd.read_csv(trades_path)
    if df.empty:
        return []
    records: list[CandidateEpisodeSelectionRecord] = []
    # Map opened/rejected/skipped decision rows where setup metadata exists
    for idx, row in df.iterrows():
        ev_type = str(row.get("type", ""))
        if ev_type not in {"open", "reject", "decision", "skip"}:
            continue
        family = str(row.get("trade_setup_idea") or row.get("setup_family") or "").strip()
        tf = str(row.get("trade_setup_timeframe") or row.get("source_timeframe") or "").strip()
        if not family or not tf or family.lower() == "nan" or tf.lower() == "nan":
            continue
        direction_raw = row.get("direction", 0)
        try:
            direction = int(direction_raw)
        except (TypeError, ValueError):
            continue
        if direction not in (-1, 1):
            continue
        decision_ts = str(row.get("decision_time") or row.get("time") or "")
        if not decision_ts or decision_ts == "nan":
            continue
        ts_parsed = pd.Timestamp(decision_ts)
        ts_iso = (
            ts_parsed.tz_localize("UTC") if ts_parsed.tz is None else ts_parsed.tz_convert("UTC")
        ).isoformat()
        ev_id = str(row.get("trade_setup_event_id") or f"{family}:{tf}:{ts_iso}:{idx}")
        disposition: Any = (
            "selected"
            if ev_type == "open"
            else "rejected"
            if ev_type == "reject"
            else "skipped_voluntary"
        )
        key = (family, direction, tf.upper(), ts_iso[:16])
        if key in outcome_lookup:
            status, net_r, end_at = outcome_lookup[key]
        else:
            pnl = row.get("net_r", row.get("pnl"))
            if ev_type == "open" and pnl is not None and pd.notna(pnl):
                status, net_r, end_at = "filled_resolved", float(pnl), None
            else:
                status, net_r, end_at = "unresolved_data", None, None
        records.append(
            CandidateEpisodeSelectionRecord(
                symbol=symbol,
                setup_family=family,
                direction=direction,
                source_timeframe=tf.upper(),
                source_event_id=ev_id,
                decision_timestamp=ts_iso,
                disposition=disposition,
                outcome_status=status,  # type: ignore[arg-type]
                net_r=net_r,
                outcome_end_at=end_at,
            )
        )
    return records


def _breach_inventory(stage_dir: Path) -> pd.DataFrame:
    """List breached exposed paths with their recorded breach reason.

    The reason comes from ``primary_metrics.csv``, else from the account path's
    breach liquidation. A breach while flat leaves no trade row, so it is
    reported as ``unrecorded`` rather than inferred from equity.
    """
    columns = [
        "variant",
        "seed",
        "fail_time",
        "fail_reason",
        "exposed_max_drawdown_pct",
        "exposed_n_trades",
    ]
    with (stage_dir / "primary_metrics.csv").open(newline="", encoding="utf-8") as stream:
        breached = [r for r in csv.DictReader(stream) if r["exposed_survived"] == "False"]
    for row in breached:
        trades_path = (
            stage_dir
            / "account_paths"
            / f"{row['variant']}__seed{row['seed']}"
            / "exposed_trades.csv"
        )
        if not row.get("fail_reason") and trades_path.is_file():
            with trades_path.open(newline="", encoding="utf-8") as stream:
                row["fail_reason"] = next(
                    (t["reason"] for t in csv.DictReader(stream) if t["type"] == "forced_close"),
                    "",
                )
        row["fail_reason"] = row.get("fail_reason") or "unrecorded"
    return pd.DataFrame(breached, columns=columns)


def main(argv: list[str] | None = None) -> int:
    """Assemble E08 RQ1/RQ2/RQ3 synthesis and completion inventory."""
    parser = argparse.ArgumentParser(description="Synthesize E08 campaign results.")
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--symbol", default="US100.cash")
    args = parser.parse_args(argv)

    root = args.campaign_dir.resolve()
    s3_dir = root / "stage3_primary"
    s5_dir = root / "stage5_synthesis"
    s5_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load primary seed outcomes
    seed_csv = s3_dir / "primary_seed_outcomes.csv"
    seed_df = pd.read_csv(seed_csv) if seed_csv.is_file() else pd.DataFrame()
    if (s3_dir / "primary_metrics.csv").is_file():
        _breach_inventory(s3_dir).to_csv(s5_dir / "breach_inventory.csv", index=False)

    # 2. RQ1 common-replay selection (from stage3 account_paths trades & stage1 baselines)
    rq1_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []

    # Price-only P is explicitly non-selector
    rq1_rows.append(
        {
            "arm": "P",
            "variant": "price_only_m1",
            "rq1_applicable": False,
            "status": "NOT_APPLICABLE_NON_SELECTOR",
            "n_eligible": 0,
            "n_selected_resolved": 0,
            "n_skipped_resolved": 0,
            "selection_rate": None,
            "mean_net_r_selected": None,
            "mean_net_r_skipped": None,
            "d_sel": None,
            "d_sel_worst_case": None,
            "d_sel_best_case": None,
        }
    )

    acct_root = s3_dir / "account_paths"
    for arm_label, variant in (
        ("A", "setup_m1"),
        ("B", "setup_mtf_masked_history"),
        ("C", "setup_mtf_completed_history"),
    ):
        arm_records: list[CandidateEpisodeSelectionRecord] = []
        if acct_root.is_dir():
            for trade_file in sorted(acct_root.glob(f"{variant}__seed*/exposed_trades.csv")):
                arm_records.extend(
                    _records_from_trades_csv(trade_file, symbol=args.symbol, outcome_lookup={})
                )
        if arm_records:
            summary = summarize_common_replay_selection(arm_records, deduplicate=True)
            bounds = summary["d_sel_sensitivity_bounds"]
            rq1_rows.append(
                {
                    "arm": arm_label,
                    "variant": variant,
                    "rq1_applicable": True,
                    "status": "AVAILABLE",
                    "n_eligible": summary["n_eligible"],
                    "n_selected_resolved": summary["selected"]["n_resolved"],
                    "n_skipped_resolved": summary["skipped_voluntary"]["n_resolved"],
                    "selection_rate": summary["selection_rate"],
                    "mean_net_r_selected": summary["selected"]["mean_net_r"],
                    "mean_net_r_skipped": summary["skipped_voluntary"]["mean_net_r"],
                    "d_sel": summary["d_sel"],
                    "d_sel_worst_case": bounds["worst_case"],
                    "d_sel_best_case": bounds["best_case"],
                }
            )
            for s_row in summarize_common_replay_by_stratum(arm_records, deduplicate=True):
                stratum_rows.append({"arm": arm_label, "variant": variant, **s_row})
        else:
            rq1_rows.append(
                {
                    "arm": arm_label,
                    "variant": variant,
                    "rq1_applicable": True,
                    "status": "NO_COMMON_REPLAY_RECORDS",
                    "n_eligible": 0,
                    "n_selected_resolved": 0,
                    "n_skipped_resolved": 0,
                    "selection_rate": None,
                    "mean_net_r_selected": None,
                    "mean_net_r_skipped": None,
                    "d_sel": None,
                    "d_sel_worst_case": None,
                    "d_sel_best_case": None,
                }
            )

    # Include supervised meta-labeling selection summaries from E04 if available
    meta_csv = root / "stage1_baselines" / "meta_labeling_results.csv"
    if meta_csv.is_file():
        meta_df = pd.read_csv(meta_csv)
        for _, mrow in meta_df[meta_df["split"] == "exposed_report_only"].iterrows():
            rq1_rows.append(
                {
                    "arm": f"SUP_{mrow['arm_id']}",
                    "variant": str(mrow["arm_id"]),
                    "rq1_applicable": True,
                    "status": "AVAILABLE",
                    "n_eligible": int(mrow["n_selected"]) + int(mrow["n_skipped"]),
                    "n_selected_resolved": int(mrow["n_selected"]),
                    "n_skipped_resolved": int(mrow["n_skipped"]),
                    "selection_rate": float(mrow["selection_rate"])
                    if pd.notna(mrow["selection_rate"])
                    else None,
                    "mean_net_r_selected": float(mrow["mean_net_r_selected"])
                    if pd.notna(mrow["mean_net_r_selected"])
                    else None,
                    "mean_net_r_skipped": float(mrow["mean_net_r_skipped"])
                    if pd.notna(mrow["mean_net_r_skipped"])
                    else None,
                    "d_sel": float(mrow["d_sel"]) if pd.notna(mrow["d_sel"]) else None,
                    "d_sel_worst_case": None,
                    "d_sel_best_case": None,
                }
            )

    pd.DataFrame(rq1_rows).to_csv(s5_dir / "rq1_common_replay_selection.csv", index=False)
    pd.DataFrame(
        stratum_rows
        if stratum_rows
        else [
            {
                "arm": "NONE",
                "variant": "NONE",
                "setup_family": "NONE",
                "source_timeframe": "NONE",
                "n_eligible": 0,
                "d_sel": None,
            }
        ]
    ).to_csv(s5_dir / "rq1_setup_family_breakdown.csv", index=False)

    # 3. RQ2 & RQ3 paired inference across designated seeds 42..47 (preserving breached paths)
    contrasts: list[dict[str, Any]] = []
    if not seed_df.empty:
        expected_seeds = [42, 43, 44, 45, 46, 47]
        arm_tables: dict[str, pd.DataFrame] = {}
        for var in (
            "price_only_m1",
            "setup_m1",
            "setup_mtf_masked_history",
            "setup_mtf_completed_history",
        ):
            sub = seed_df[seed_df["variant"] == var].sort_values("seed")
            arm_tables[var] = sub

        pairs_spec = [
            (
                "RQ3_C_minus_B_primary",
                "setup_mtf_masked_history",
                "setup_mtf_completed_history",
                "primary_confirmatory",
            ),
            (
                "RQ3_B_minus_A_bundled",
                "setup_m1",
                "setup_mtf_masked_history",
                "secondary_descriptive",
            ),
            (
                "RQ3_C_minus_A_bundled",
                "setup_m1",
                "setup_mtf_completed_history",
                "secondary_descriptive",
            ),
            ("RQ2_A_minus_P_bundled", "price_only_m1", "setup_m1", "secondary_descriptive"),
        ]
        for cid, ctrl_var, trt_var, role in pairs_spec:
            c_df = arm_tables.get(ctrl_var, pd.DataFrame())
            t_df = arm_tables.get(trt_var, pd.DataFrame())
            merged = pd.merge(c_df, t_df, on="seed", suffixes=("_c", "_t")).sort_values("seed")
            valid_seeds = [int(s) for s in merged["seed"].tolist() if int(s) in expected_seeds]
            for metric_col in (
                "exposed_net_return_pct",
                "exposed_net_pnl_usd",
                "exposed_max_drawdown_pct",
            ):
                if metric_col in c_df.columns and metric_col in t_df.columns and valid_seeds:
                    sub_m = merged[
                        merged[f"{metric_col}_c"].notna() & merged[f"{metric_col}_t"].notna()
                    ]
                    contrasts.append(
                        _paired_contrast(
                            comparison_id=cid,
                            control_label=ctrl_var,
                            treatment_label=trt_var,
                            seeds=[int(s) for s in sub_m["seed"].tolist()],
                            control_vals=[float(x) for x in sub_m[f"{metric_col}_c"].tolist()],
                            treatment_vals=[float(x) for x in sub_m[f"{metric_col}_t"].tolist()],
                            metric=metric_col,
                            role=role,
                        )
                    )
        # Q0: each arm vs flat zero-return benchmark
        for var, label in (
            ("price_only_m1", "P_minus_flat"),
            ("setup_m1", "A_minus_flat"),
            ("setup_mtf_masked_history", "B_minus_flat"),
            ("setup_mtf_completed_history", "C_minus_flat"),
        ):
            sub = arm_tables.get(var, pd.DataFrame())
            if not sub.empty and "exposed_net_return_pct" in sub.columns:
                sub_v = sub[sub["exposed_net_return_pct"].notna()].sort_values("seed")
                seeds_v = [int(s) for s in sub_v["seed"].tolist()]
                vals_v = [float(x) for x in sub_v["exposed_net_return_pct"].tolist()]
                contrasts.append(
                    _paired_contrast(
                        comparison_id=f"RQ2_{label}",
                        control_label="always_no_trade_flat",
                        treatment_label=var,
                        seeds=seeds_v,
                        control_vals=[0.0] * len(seeds_v),
                        treatment_vals=vals_v,
                        metric="exposed_net_return_pct",
                        role="secondary_descriptive",
                    )
                )

    paired_summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "primary_family": {
            "comparison_id": "RQ3_C_minus_B_primary",
            "alpha": 0.05,
            "alternative": "two-sided",
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": 42,
            "minimum_exact_two_sided_p_for_6_pairs": 2.0 / (2.0**6),
            "note": "Breached paths are retained in full-cohort summaries; training seeds share the same market path.",
        },
        "contrasts": contrasts,
    }
    write_json_atomic(s5_dir / "paired_inference_summary.json", paired_summary)

    # 4. Result completion inventory TSV
    inventory_rows = [
        ("E00", "manifest/run.json", (root / "manifest/run.json").is_file()),
        ("E00", "manifest/input_identity.json", (root / "manifest/input_identity.json").is_file()),
        ("E00", "manifest/splits.json", (root / "manifest/splits.json").is_file()),
        (
            "E00",
            "manifest/resolved_configs.json",
            (root / "manifest/resolved_configs.json").is_file(),
        ),
        ("E00", "manifest/fit_ledger.csv", (root / "manifest/fit_ledger.csv").is_file()),
        (
            "E01",
            "stage0_validation/sim_parity_report.json",
            (root / "stage0_validation/sim_parity_report.json").is_file(),
        ),
        (
            "E01",
            "stage0_validation/worked_real_trade_example.json",
            (root / "stage0_validation/worked_real_trade_example.json").is_file(),
        ),
        (
            "E02",
            "stage0_validation/capacity_benchmark.json",
            (root / "stage0_validation/capacity_benchmark.json").is_file(),
        ),
        (
            "E03",
            "stage1_baselines/nonlearning_baselines.csv",
            (root / "stage1_baselines/nonlearning_baselines.csv").is_file(),
        ),
        (
            "E04",
            "stage1_baselines/meta_labeling_results.csv",
            (root / "stage1_baselines/meta_labeling_results.csv").is_file(),
        ),
        (
            "E05",
            "stage2_pilot/control_diagnostic.csv",
            (root / "stage2_pilot/control_diagnostic.csv").is_file(),
        ),
        (
            "E06",
            "stage3_primary/primary_seed_outcomes.csv",
            (root / "stage3_primary/primary_seed_outcomes.csv").is_file(),
        ),
        (
            "E07",
            "stage4_walkforward/wf_fold_outcomes.csv",
            (root / "stage4_walkforward/wf_fold_outcomes.csv").is_file(),
        ),
        (
            "E08",
            "stage5_synthesis/paired_inference_summary.json",
            (s5_dir / "paired_inference_summary.json").is_file(),
        ),
        (
            "E08",
            "stage5_synthesis/stress_test_sensitivity.csv",
            (s5_dir / "stress_test_sensitivity.csv").is_file(),
        ),
    ]
    inv_df = pd.DataFrame(
        [
            {
                "artifact_group": grp,
                "relative_path": rel,
                "exists": exists,
                "status": "PRESENT" if exists else "MISSING",
            }
            for grp, rel, exists in inventory_rows
        ]
    )
    inv_df.to_csv(s5_dir / "result_completion_inventory.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
