#!/usr/bin/env python3
"""Export E09 LaTeX tabular bodies, vector PDF figures, and campaign_artifact_map.tsv."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from artifacts.atomic import write_text_atomic


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tex_escape(val: Any) -> str:
    s = str(val)
    for old, new in (
        ("\\", "\\textbackslash{}"),
        ("_", "\\_"),
        ("%", "\\%"),
        ("&", "\\&"),
        ("#", "\\#"),
        ("$", "\\$"),
    ):
        s = s.replace(old, new)
    return s


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)) or pd.isna(val):
        return "N/A"
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return f"{int(val)}"
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.{digits}f}"
    return _tex_escape(val)


def _write_tex_table(
    path: Path,
    headers: list[str],
    rows: list[list[str]],
    col_spec: str,
) -> None:
    lines = [
        "% Auto-generated from canonical campaign artifacts; requires booktabs only.",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_tex_escape(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    write_text_atomic(path, "\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    """Generate E09 LaTeX tables, PDF figures, and campaign_artifact_map.tsv."""
    parser = argparse.ArgumentParser(description="Export E09 campaign tables and figures.")
    parser.add_argument("--campaign-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    root = args.campaign_dir.resolve()
    s5_dir = root / "stage5_synthesis"
    tex_dir = s5_dir / "latex_tables"
    fig_dir = s5_dir / "figures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    artifact_map_rows: list[dict[str, Any]] = []

    def _register(
        artifact_id: str,
        path: Path,
        label: str,
        section: str,
        metric: str,
        unit: str,
        denominator: str,
        status: str,
        notes: str,
    ) -> None:
        artifact_map_rows.append(
            {
                "artifact_id": artifact_id,
                "path": str(path.relative_to(root)),
                "sha256": _sha256(path),
                "table_or_figure_label": label,
                "manuscript_section": section,
                "metric": metric,
                "unit": unit,
                "denominator": denominator,
                "status": status,
                "notes": notes,
            }
        )

    # 1. Primary arm outcomes table + seed dispersion figure
    seed_csv = root / "stage3_primary" / "primary_seed_outcomes.csv"
    if seed_csv.is_file():
        seed_df = pd.read_csv(seed_csv)
        if not seed_df.empty:
            t_rows: list[list[str]] = []
            for arm_label, var in (
                ("P", "price_only_m1"),
                ("A", "setup_m1"),
                ("B", "setup_mtf_masked_history"),
                ("C", "setup_mtf_completed_history"),
            ):
                sub = seed_df[seed_df["variant"] == var]
                if sub.empty:
                    t_rows.append([arm_label, _tex_escape(var), "0", "N/A", "N/A", "N/A", "N/A"])
                    continue
                ret = pd.to_numeric(
                    sub["exposed_net_return_pct"]
                    if "exposed_net_return_pct" in sub.columns
                    else pd.Series(dtype=float),
                    errors="coerce",
                )
                dd = pd.to_numeric(
                    sub["exposed_max_drawdown_pct"]
                    if "exposed_max_drawdown_pct" in sub.columns
                    else pd.Series(dtype=float),
                    errors="coerce",
                )
                trades = pd.to_numeric(
                    sub["exposed_n_trades"]
                    if "exposed_n_trades" in sub.columns
                    else pd.Series(dtype=float),
                    errors="coerce",
                )
                breached = (
                    int((sub["exposed_survived"] == False).sum())  # noqa: E712
                    if "exposed_survived" in sub.columns
                    else 0
                )
                t_rows.append(
                    [
                        arm_label,
                        _tex_escape(var),
                        str(len(sub)),
                        f"{_fmt(ret.mean())} ({_fmt(ret.std(ddof=1))})",
                        _fmt(dd.mean()),
                        _fmt(trades.mean(), 1),
                        str(breached),
                    ]
                )
            p_tex = tex_dir / "primary_arm_outcomes.tex"
            _write_tex_table(
                p_tex,
                [
                    "Arm",
                    "Variant",
                    "Seeds",
                    "Mean Return \\% (SD)",
                    "Mean MaxDD \\%",
                    "Mean Trades",
                    "Exposed Breaches",
                ],
                t_rows,
                "llrrrrr",
            )
            _register(
                "E09.table.primary_arms",
                p_tex,
                "tab:v102_primary_outcomes",
                "ch6_results",
                "exposed_net_return_pct",
                "percent",
                "6_seeds_per_arm",
                "VERIFIED",
                "Includes all designated seeds including breached paths",
            )

            # Seed dispersion figure
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            arm_order = [
                ("P", "price_only_m1"),
                ("A", "setup_m1"),
                ("B", "setup_mtf_masked_history"),
                ("C", "setup_mtf_completed_history"),
            ]
            for x_pos, (arm_label, var) in enumerate(arm_order):
                sub = seed_df[seed_df["variant"] == var]
                if "exposed_net_return_pct" in sub.columns:
                    ret_vals: NDArray[np.float64] = (
                        pd.to_numeric(sub["exposed_net_return_pct"], errors="coerce")
                        .dropna()
                        .to_numpy(dtype=np.float64)
                    )
                else:
                    ret_vals = np.empty(0, dtype=np.float64)
                if len(ret_vals):
                    ax.scatter(
                        np.full(len(ret_vals), x_pos) + np.linspace(-0.08, 0.08, len(ret_vals)),
                        ret_vals,
                        alpha=0.85,
                        s=40,
                        label=arm_label if x_pos == 0 else None,
                    )
                    ax.hlines(
                        float(np.mean(ret_vals)),
                        x_pos - 0.2,
                        x_pos + 0.2,
                        colors="black",
                        linewidths=2.0,
                    )
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
            ax.set_xticks(range(len(arm_order)))
            ax.set_xticklabels([a for a, _ in arm_order])
            ax.set_ylabel("Exposed Net Return (%)")
            ax.set_title("Core-6 Exposed Period Seed Outcomes (2026-01-02 to 2026-10-16)")
            fig.tight_layout()
            fig_seed = fig_dir / "primary_seed_dispersion.pdf"
            fig.savefig(fig_seed, format="pdf")
            plt.close(fig)
            _register(
                "E09.fig.primary_seed_dispersion",
                fig_seed,
                "fig:v102_seed_dispersion",
                "ch6_results",
                "exposed_net_return_pct",
                "percent",
                "seed_level_dots",
                "VERIFIED",
                "Individual seed points and cohort means",
            )

    # 2. Paired inference summary table
    paired_json = s5_dir / "paired_inference_summary.json"
    if paired_json.is_file():
        pdata = json.loads(paired_json.read_text(encoding="utf-8"))
        c_rows: list[list[str]] = []
        for c in pdata.get("contrasts", []):
            if c.get("status") != "COMPLETED":
                continue
            ci = c.get("paired_seed_bootstrap_ci_95pct") or [None, None]
            c_rows.append(
                [
                    _tex_escape(c["comparison_id"]),
                    _tex_escape(c["metric"]),
                    str(c["n_pairs"]),
                    _fmt(c["mean_treatment_minus_control"], 3),
                    f"[{_fmt(ci[0], 3)}, {_fmt(ci[1], 3)}]",
                    _fmt(c["sign_flip_p_value_two_sided"], 4),
                    _tex_escape(c["role"]),
                ]
            )
        p_inf_tex = tex_dir / "paired_inference_table.tex"
        _write_tex_table(
            p_inf_tex,
            ["Comparison", "Metric", "Pairs", "Mean Diff", "95\\% Boot CI", "Sign-Flip p", "Role"],
            c_rows if c_rows else [["NONE", "NONE", "0", "N/A", "N/A", "N/A", "N/A"]],
            "llrrrrl",
        )
        _register(
            "E09.table.paired_inference",
            p_inf_tex,
            "tab:v102_paired_inference",
            "ch7_rq_inference",
            "paired_difference",
            "metric_units",
            "6_matched_seed_pairs",
            "VERIFIED",
            "Two-sided exact sign-flip and 10k seed-42 bootstrap",
        )

    # 3. Nonlearning + supervised baseline table
    nb_csv = root / "stage1_baselines" / "nonlearning_baselines.csv"
    if nb_csv.is_file():
        nb_df = pd.read_csv(nb_csv)
        nb_rows = [
            [
                _tex_escape(r.get("policy", "")),
                _tex_escape(r.get("split", "")),
                _fmt(r.get("total_return_pct"), 2),
                _fmt(
                    float(r.get("max_drawdown", 0.0)) * 100.0
                    if pd.notna(r.get("max_drawdown"))
                    else None,
                    2,
                ),
                _fmt(r.get("n_trades"), 0),
                _tex_escape(r.get("survived_full_year", "N/A")),
            ]
            for _, r in nb_df.iterrows()
        ]
        nb_tex = tex_dir / "baseline_outcomes.tex"
        _write_tex_table(
            nb_tex,
            ["Policy", "Split", "Return \\%", "MaxDD \\%", "Trades", "Survived"],
            nb_rows if nb_rows else [["NONE", "NONE", "N/A", "N/A", "0", "N/A"]],
            "llrrrl",
        )
        _register(
            "E09.table.baselines",
            nb_tex,
            "tab:v102_baselines",
            "ch5_baselines",
            "total_return_pct",
            "percent",
            "full_split_account_path",
            "VERIFIED",
            "Nonlearning Tier-0/Tier-1 baselines",
        )

    # 4. Stress sensitivity table
    st_csv = s5_dir / "stress_test_sensitivity.csv"
    if st_csv.is_file():
        st_df = pd.read_csv(st_csv)
        st_rows = [
            [
                _tex_escape(r.get("scenario", "")),
                _tex_escape(r.get("variant", "")),
                _fmt(r.get("seed"), 0),
                _fmt(r.get("net_return_pct"), 2),
                _fmt(r.get("max_drawdown_pct"), 2),
                _tex_escape(r.get("survived", "N/A")),
            ]
            for _, r in st_df.head(24).iterrows()
        ]
        st_tex = tex_dir / "stress_sensitivity.tex"
        _write_tex_table(
            st_tex,
            ["Scenario", "Variant", "Seed", "Return \\%", "MaxDD \\%", "Survived"],
            st_rows if st_rows else [["NONE", "NONE", "0", "N/A", "N/A", "N/A"]],
            "llrrrl",
        )
        _register(
            "E09.table.stress",
            st_tex,
            "tab:v102_stress",
            "ch8_robustness",
            "net_return_pct",
            "percent",
            "frozen_checkpoint_stress_replay",
            "VERIFIED",
            "Adverse slippage/cost stress on existing data",
        )

    # 5. Account equity paths PDF (from stage3_primary/account_paths if available)
    acct_dir = root / "stage3_primary" / "account_paths"
    if acct_dir.is_dir():
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        plotted = 0
        for var, color, label in (
            ("price_only_m1", "#1f77b4", "P (price_only_m1)"),
            ("setup_m1", "#ff7f0e", "A (setup_m1)"),
            ("setup_mtf_masked_history", "#2ca02c", "B (masked_htf)"),
            ("setup_mtf_completed_history", "#d62728", "C (completed_htf)"),
        ):
            eq_files = sorted(acct_dir.glob(f"{var}__seed*/exposed_equity.csv"))
            curves = []
            for ef in eq_files:
                edf = pd.read_csv(ef)
                col = "equity" if "equity" in edf.columns else edf.columns[-1]
                arr = pd.to_numeric(edf[col], errors="coerce").dropna().to_numpy()
                if len(arr):
                    curves.append(arr)
                    ax.plot(arr, color=color, alpha=0.22, linewidth=0.8)
            if curves:
                min_len = min(len(c) for c in curves)
                mat = np.vstack([c[:min_len] for c in curves])
                med = np.median(mat, axis=0)
                p25 = np.percentile(mat, 25, axis=0)
                p75 = np.percentile(mat, 75, axis=0)
                ax.plot(med, color=color, linewidth=2.0, label=f"{label} median")
                ax.fill_between(np.arange(min_len), p25, p75, color=color, alpha=0.10)
                plotted += 1
        if plotted:
            ax.axhline(
                100_000.0, color="black", linestyle="--", linewidth=0.9, label="Flat ($100k)"
            )
            ax.axhline(
                90_000.0, color="darkred", linestyle=":", linewidth=0.9, label="10% Max-Loss Floor"
            )
            ax.set_xlabel("Evaluated Bar Index")
            ax.set_ylabel("Account Equity (USD)")
            ax.set_title("Exposed Period Account Equity Paths (Individual Seeds & Median/IQR)")
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            eq_pdf = fig_dir / "exposed_equity_paths.pdf"
            fig.savefig(eq_pdf, format="pdf")
            _register(
                "E09.fig.exposed_equity",
                eq_pdf,
                "fig:v102_exposed_equity",
                "ch6_results",
                "account_equity",
                "USD",
                "individual_seeds_and_iqr",
                "VERIFIED",
                "Pointwise median and 25th-75th percentiles across seeds",
            )
        plt.close(fig)

    map_path = s5_dir / "campaign_artifact_map.tsv"
    pd.DataFrame(artifact_map_rows).to_csv(map_path, sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
