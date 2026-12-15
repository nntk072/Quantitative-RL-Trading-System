from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.plot_sources import (
    NOT_WRITTEN,
    WRITTEN,
    read_plot_sources,
    record_plot_sources,
    require_plot_source,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_written_sources_record_columns_rows_and_hash(tmp_path):
    _write(tmp_path / "model" / "training_log.csv", "timestep,loss\n1,0.5\n2,0.4\n")

    record_plot_sources(tmp_path, {"ppo_training_log": "model/training_log.csv"})

    source = read_plot_sources(tmp_path)["ppo_training_log"]
    assert source.status == WRITTEN
    assert source.columns == ("timestep", "loss")
    assert source.row_count == 2
    assert source.sha256 is not None and len(source.sha256) == 64
    assert require_plot_source(tmp_path, "ppo_training_log") == (
        tmp_path / "model" / "training_log.csv"
    )


def test_absent_sources_keep_their_reason_and_refuse_to_load(tmp_path):
    record_plot_sources(
        tmp_path,
        {"learning_diagnostics": "model/learning_diagnostics.csv"},
        reasons={"learning_diagnostics": "callback not attached for this configuration"},
    )

    source = read_plot_sources(tmp_path)["learning_diagnostics"]
    assert source.status == NOT_WRITTEN
    assert source.relative_path is None
    assert source.reason == "callback not attached for this configuration"
    with pytest.raises(FileNotFoundError, match="callback not attached"):
        require_plot_source(tmp_path, "learning_diagnostics")


def test_unrecorded_kind_is_a_key_error(tmp_path):
    record_plot_sources(tmp_path, {})

    with pytest.raises(KeyError, match="not recorded"):
        require_plot_source(tmp_path, "dashboard_log")


@pytest.mark.parametrize("bad", ["/etc/passwd", "../outside.csv"])
def test_paths_must_stay_inside_the_run(tmp_path, bad):
    with pytest.raises(ValueError, match="relative"):
        record_plot_sources(tmp_path, {"source": bad})


def test_empty_source_kind_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        record_plot_sources(tmp_path, {"  ": "figures.csv"})


def test_unsupported_schema_version_is_rejected(tmp_path):
    (tmp_path / "plot_sources.json").write_text(
        '{"schema_version": 99, "sources": []}', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="schema version"):
        read_plot_sources(tmp_path)
