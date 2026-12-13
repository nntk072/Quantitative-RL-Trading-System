"""Tests for ``qrl plot report``: built, skipped-with-reason, --out, and builder isolation."""

from __future__ import annotations

from pathlib import Path

import pytest
from qrl import cli as qrl_cli
from qrl import plot_report

from artifacts.plot_sources import record_plot_sources

_TRAINING_LOG = (
    "timestep,ep_rew_mean,policy_gradient_loss,value_loss,entropy_loss,"
    "explained_variance,approx_kl,clip_fraction,learning_rate\n"
    "1024,0.10,-0.020,0.50,-1.2,0.10,0.010,0.05,0.0003\n"
    "2048,0.25,-0.015,0.40,-1.1,0.30,0.012,0.06,0.0003\n"
    "3072,0.40,-0.010,0.30,-1.0,0.45,0.009,0.04,0.0003\n"
    "4096,0.55,-0.008,0.22,-0.9,0.60,0.011,0.05,0.0003\n"
)

_TRADE_HEADER = (
    "type,position_id,fill_id,time,bar,direction,price,pnl,net_pnl,"
    "position_net_pnl,position_complete,reason,fill_quote_source"
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _training_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    _write(run / "model" / "training_log.csv", _TRAINING_LOG)
    return run


def _records(records: list[plot_report.PlotRecord]) -> dict[str, plot_report.PlotRecord]:
    return {record.name: record for record in records}


def test_present_inputs_build_their_plot_and_only_plots_is_written(tmp_path: Path) -> None:
    run = _training_run(tmp_path)

    records = _records(plot_report.build_report(run))

    learning = records["model/learning_curve.png"]
    assert learning.status == plot_report.BUILT
    assert Path(learning.detail).is_file()
    assert Path(learning.detail) == run / "plots" / "model" / "learning_curve.png"
    assert records["model/losses.png"].status == plot_report.BUILT
    assert sorted(entry.name for entry in run.iterdir()) == ["model", "plots"]


def test_missing_input_is_skipped_with_its_reason(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()

    records = _records(plot_report.build_report(run))

    skipped = records["model/dashboard_return.png"]
    assert skipped.status == plot_report.SKIPPED
    assert skipped.detail == "model/dashboard_log.csv not found"
    assert records["model/learning_curve.png"].detail == "model/training_log.csv not found"
    assert not (run / "plots").exists()


def test_recorded_plot_source_reason_is_reported_for_a_missing_log(tmp_path: Path) -> None:
    run = tmp_path / "run"
    model = run / "model"
    model.mkdir(parents=True)
    record_plot_sources(
        model,
        {"training_log": "training_log.csv"},
        reasons={"training_log": "no SB3 progress log was written for this run"},
    )

    records = _records(plot_report.build_report(run))

    detail = records["model/learning_curve.png"].detail
    assert "model/training_log.csv not found" in detail
    assert "no SB3 progress log was written for this run" in detail


def test_split_equity_builds_from_equity_trades_and_config(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write(run / "config.yaml", "account:\n  initial_balance: 100000.0\n")
    _write(
        run / "training" / "equity.csv",
        "time,equity\n"
        "2026-01-05 10:00:00,100000.0\n"
        "2026-01-06 10:00:00,100120.0\n"
        "2026-01-07 10:00:00,100080.0\n"
        "2026-01-08 10:00:00,100300.0\n",
    )
    _write(
        run / "training" / "trades.csv",
        _TRADE_HEADER + "\n"
        "open,1,1,2026-01-05 10:05:00,10,1,100.0,,,,,,\n"
        "close,1,2,2026-01-05 12:00:00,40,-1,101.0,120.0,120.0,120.0,True,,\n",
    )

    records = _records(plot_report.build_report(run))

    assert records["training/equity.png"].status == plot_report.BUILT
    assert records["training/drawdown.png"].status == plot_report.BUILT
    assert records["training/pnl_hist.png"].status == plot_report.BUILT


def test_empty_trades_skip_trade_plots_with_reason(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write(run / "testing" / "trades.csv", _TRADE_HEADER + "\n")

    records = _records(plot_report.build_report(run))

    skipped = records["testing/pnl_hist.png"]
    assert skipped.status == plot_report.SKIPPED
    assert skipped.detail == "trades.csv has no trade rows"


def test_out_override_writes_only_to_the_given_directory(tmp_path: Path) -> None:
    run = _training_run(tmp_path)
    out = tmp_path / "figures"

    records = _records(plot_report.build_report(run, out))

    built = Path(records["model/learning_curve.png"].detail)
    assert built == out / "model" / "learning_curve.png"
    assert built.is_file()
    assert not (run / "plots").exists()


def test_builder_error_is_reported_and_other_jobs_still_run(tmp_path: Path) -> None:
    run = _training_run(tmp_path)

    def boom(ctx: plot_report.PlotContext) -> None:
        raise RuntimeError("boom")

    def writes_figure(ctx: plot_report.PlotContext) -> None:
        (ctx.out_dir / "ok.png").write_bytes(b"figure")

    jobs = (
        plot_report.PlotJob(
            name="boom",
            plots=("boom.png",),
            requires=("training_log.csv",),
            build=boom,
        ),
        plot_report.PlotJob(
            name="ok",
            plots=("ok.png",),
            requires=("training_log.csv",),
            build=writes_figure,
        ),
    )

    records = _records(plot_report.build_report(run, model_jobs=jobs, split_jobs=()))

    assert records["model/boom.png"].status == plot_report.FAILED
    assert records["model/boom.png"].detail == "RuntimeError: boom"
    assert records["model/ok.png"].status == plot_report.BUILT


def test_main_exit_status_is_one_when_a_builder_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _training_run(tmp_path)

    def boom(ctx: plot_report.PlotContext) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        plot_report,
        "MODEL_JOBS",
        (
            plot_report.PlotJob(
                name="boom",
                plots=("boom.png",),
                requires=("training_log.csv",),
                build=boom,
            ),
        ),
    )
    monkeypatch.setattr(plot_report, "SPLIT_JOBS", ())

    assert plot_report.main(["--run", str(run)]) == 1
    assert "model/boom.png\tfailed\tRuntimeError: boom" in capsys.readouterr().out


def test_main_exit_status_is_zero_when_plots_were_only_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    run.mkdir()

    assert plot_report.main(["--run", str(run)]) == 0
    output = capsys.readouterr().out
    assert "model/learning_curve.png\tskipped\tmodel/training_log.csv not found" in output
    assert "failed=0" in output


def test_main_prints_built_path_in_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _training_run(tmp_path)
    out = tmp_path / "figures"

    assert plot_report.main(["--run", str(run), "--out", str(out)]) == 0
    expected = out / "model" / "learning_curve.png"
    assert f"model/learning_curve.png\tbuilt\t{expected}" in capsys.readouterr().out


def test_main_rejects_out_equal_to_run_directory(tmp_path: Path) -> None:
    run = _training_run(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        plot_report.main(["--run", str(run), "--out", str(run)])

    assert exit_info.value.code == 2


def test_plot_report_routes_through_the_longest_prefix() -> None:
    matched = qrl_cli._match(["plot", "report", "--run", "x"])
    plot_only = qrl_cli._match(["plot", "--run", "x"])

    assert matched is not None and matched[0].target == "qrl.plot_report:main"
    assert matched[1] == ["--run", "x"]
    assert plot_only is not None and plot_only[0].path == ("plot",)
