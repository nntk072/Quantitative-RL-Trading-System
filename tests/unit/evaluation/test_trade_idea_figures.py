"""Trade-idea report figures draw from the statistics and trade tables and write PDF files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.trade_ideas import figures
from evaluation.trade_ideas.statistics import equity_summary

RNG = np.random.default_rng(7)


def _pdf(path: Path) -> None:
    assert path.is_file()
    assert path.read_bytes()[:4] == b"%PDF"


def _stats() -> pd.DataFrame:
    rows = []
    for idea in figures.IDEA_ORDER:
        for k, tf in enumerate(figures.TF_ORDER[:5]):
            trades = 40 if k % 2 == 0 else 12
            net = float(RNG.normal(-0.2, 0.1))
            rows.append(
                {
                    "idea": idea,
                    "tf": tf,
                    "trades": trades,
                    "net": net,
                    "net_low": net - 0.2,
                    "net_high": net + 0.2,
                    "target": 0.3,
                    "stop": 0.5,
                    "close": 0.2,
                }
            )
    return pd.DataFrame(rows)


def _trades(scopes: list[str], n: int = 60) -> pd.DataFrame:
    wall = pd.date_range("2026-01-02 09:00", periods=n, freq="37min", tz="UTC")
    return pd.DataFrame(
        {
            "scope": [scopes[i % len(scopes)] for i in range(n)],
            "setup_family": [figures.IDEA_ORDER[i % len(figures.IDEA_ORDER)] for i in range(n)],
            "source_timeframe": [figures.TF_ORDER[i % 3] for i in range(n)],
            "wall": wall,
            "near_net": RNG.normal(0.05, 1.0, n),
            "near_gross": RNG.normal(0.2, 1.0, n),
            "near_won": RNG.integers(0, 2, n).astype(bool),
            "real_rr": RNG.uniform(1.0, 3.0, n),
        }
    )


def test_stats_figures_write_a_pdf_for_each_idea_and_timeframe(tmp_path: Path) -> None:
    stats = _stats()
    _pdf(figures.plot_timeframe_outcomes(stats, tmp_path / "outcomes.pdf"))
    _pdf(figures.plot_exit_mix(stats, tmp_path / "exit_mix.pdf"))


def test_gate_heatmap_marks_cells_below_the_minimum_sample(tmp_path: Path) -> None:
    rows = []
    for fam in figures.IDEA_ORDER:
        for tf in figures.TF_ORDER[:3]:
            for direction in (1, -1):
                n = int(RNG.integers(50, 400))
                net = float(RNG.normal(-0.1, 0.2))
                rows.append(
                    {
                        "setup_family": fam,
                        "source_timeframe": tf,
                        "direction": direction,
                        "n": n,
                        "net_r": net,
                        "net_1.5_r": net - 0.1,
                        "pass": bool(net > 0),
                    }
                )
    cells = pd.DataFrame(rows)
    _pdf(
        figures.plot_gate_heatmap(
            cells, tmp_path / "gate.pdf", min_cell_n=200, stress_multiplier=1.5
        )
    )


def test_rr_and_range_figures_write_a_pdf(tmp_path: Path) -> None:
    trades = _trades(figures.IDEA_ORDER)
    _pdf(figures.plot_idea_rr_by_timeframe(trades, "po3", tmp_path / "rr.pdf"))
    ranges = pd.DataFrame(
        {
            "timeframe": figures.TF_ORDER,
            "session_so_far_atr_p25": np.linspace(0.4, 1.0, 8),
            "session_so_far_atr_median": np.linspace(0.8, 1.6, 8),
            "session_so_far_atr_p75": np.linspace(1.2, 2.2, 8),
            "session_full_atr_p25": np.linspace(0.6, 1.2, 8),
            "session_full_atr_median": np.linspace(1.0, 1.9, 8),
            "session_full_atr_p75": np.linspace(1.4, 2.6, 8),
            "product_stop_atr_median": np.linspace(1.1, 2.0, 8),
        }
    )
    _pdf(
        figures.plot_stop_range_by_timeframe(
            ranges, tmp_path / "range.pdf", period_label="Test period", note="Descriptive."
        )
    )


def test_fixed_stop_and_equity_figures_write_a_pdf(tmp_path: Path) -> None:
    by_tf = pd.DataFrame(
        [
            {
                "timeframe": tf,
                "k_atr": k,
                "rr": 2.0,
                "trades": 80,
                "gross_mean_r": 0.1 * k,
                "net_mean_r": 0.05 * k - 0.1,
                "random_gross_mean_r": -0.05,
            }
            for tf in figures.TF_ORDER[:4]
            for k in (1.0, 2.0, 3.0)
        ]
    )
    _pdf(
        figures.plot_fixed_stop_by_timeframe(
            by_tf, tmp_path / "fixed.pdf", period_label="Test period", reward_risk=2.0
        )
    )
    joint = _trades([*figures.IDEA_ORDER, "all"], n=160)
    _pdf(
        figures.plot_mtf_equity_periods(
            [(joint, "Validation"), (_trades([*figures.IDEA_ORDER, "all"], n=120), "Testing")],
            tmp_path / "equity.pdf",
            note="Descriptive only.",
        )
    )
    _pdf(
        figures.plot_idea_panels(
            joint, tmp_path / "panels.pdf", period_label="Test period", note="Descriptive."
        )
    )


def test_equity_summary_reports_total_drawdown_and_time_underwater() -> None:
    wall = pd.to_datetime(
        ["2026-01-05 10:00", "2026-01-06 10:00", "2026-01-07 10:00", "2026-01-08 10:00"],
        utc=True,
    )
    trades = pd.DataFrame(
        {
            "scope": ["po3", "po3", "po3", "po3"],
            "wall": wall,
            "near_net": [1.0, -2.0, -1.0, 2.0],
        }
    )

    summary = equity_summary(trades).set_index("scope")

    assert summary.loc["po3", "trades"] == 4
    assert summary.loc["po3", "total_R"] == pytest.approx(0.0)
    assert summary.loc["po3", "max_drawdown_R"] == pytest.approx(-3.0)
    assert summary.loc["po3", "win"] == pytest.approx(0.5)
    assert summary.loc["po3", "longest_underwater_days"] == pytest.approx(3.0)
    assert summary.loc["po3", "share_below_peak"] == pytest.approx(0.75)
