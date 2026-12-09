"""Lineage, renderers, command line, metric catalogue and the environment-path isolation of the registry."""

from __future__ import annotations

import ast
import csv
import dataclasses
import io
import json
from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from evaluation.ledger import EpisodeMetrics
from experiments.registry import cli, queries
from experiments.registry.catalog import AVAILABILITY_FIELDS, METRIC_CATALOG, METRIC_UNITS
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.records import RegistryIntegrityError, RegistryLayout
from tests.integration.parity import result_registry_support as support
from tests.integration.parity.result_registry_support import CODE, STUDY, config_bytes, scalar

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def registry(tmp_path: Path) -> tuple[RegistryLayout, BlobStore]:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "work"
    work.mkdir()
    support.publish_study(layout, work)
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    return layout, blobs


def _complete_evaluation(layout: RegistryLayout, blobs: BlobStore) -> str:
    con = open_registry(layout, blobs)
    try:
        return str(scalar(con, "SELECT evaluation_id FROM evaluations WHERE status = 'complete'"))
    finally:
        con.close()


def test_lineage_reaches_the_configuration_code_and_event_rows(
    registry: tuple[RegistryLayout, BlobStore],
) -> None:
    layout, blobs = registry
    evaluation_id = _complete_evaluation(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        found = queries.lineage(
            con, blobs, evaluation_id=evaluation_id, metric="sharpe", event_table="trades"
        )
    finally:
        con.close()
    assert found.metric["validity"] == "valid"
    assert found.attempt["code_identity"] == CODE
    assert found.evaluation["engine_version"]
    assert Path(found.config_path).read_bytes() == config_bytes("shared", 1)
    assert json.loads(found.run["implementation_digests"])
    assert [(m["study_id"], m["arm_label"], m["seed"]) for m in found.memberships] == [
        (STUDY, "A", 1)
    ]
    assert len(found.ledger_chunks) == 1
    assert [(row["position_id"], row["type"]) for row in found.event_rows] == [
        ("p1", "open"),
        ("p1", "close"),
    ]


def test_lineage_refuses_a_tampered_event_chunk(registry: tuple[RegistryLayout, BlobStore]) -> None:
    layout, blobs = registry
    evaluation_id = _complete_evaluation(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        sha = scalar(
            con,
            "SELECT artifact_sha256 FROM ledger_artifacts WHERE evaluation_id = ? "
            "AND table_name = 'trades'",
            [evaluation_id],
        )
        target = blobs.path_for(sha)
        target.chmod(0o644)
        target.write_bytes(b"not parquet")
        with pytest.raises(RegistryIntegrityError):
            queries.lineage(con, blobs, evaluation_id=evaluation_id, metric="sharpe")
    finally:
        con.close()


def test_lineage_of_an_unknown_metric_is_a_lookup_error(
    registry: tuple[RegistryLayout, BlobStore],
) -> None:
    layout, blobs = registry
    evaluation_id = _complete_evaluation(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        with pytest.raises(LookupError):
            queries.lineage(con, blobs, evaluation_id=evaluation_id, metric="not_a_metric")
    finally:
        con.close()


def test_csv_json_and_markdown_are_rendered_from_the_same_result(
    registry: tuple[RegistryLayout, BlobStore],
) -> None:
    layout, blobs = registry
    con = open_registry(layout, blobs)
    try:
        table = queries.compare_metrics(con, study_id=STUDY)
    finally:
        con.close()
    records = table.records()
    parsed_csv = list(csv.DictReader(io.StringIO(queries.render(table, "csv"))))
    assert len(parsed_csv) == len(records)
    for csv_row, record in zip(parsed_csv, records, strict=True):
        for key, value in record.items():
            expected = "" if value is None else str(value)
            assert csv_row[key] == expected
    assert json.loads(queries.render(table, "json")) == json.loads(json.dumps(records, default=str))
    markdown = queries.render(table, "md").splitlines()
    assert len(markdown) == len(records) + 2
    assert markdown[0].startswith("| study_id |")


def test_missing_values_are_empty_in_csv_and_null_in_json(
    registry: tuple[RegistryLayout, BlobStore],
) -> None:
    layout, blobs = registry
    con = open_registry(layout, blobs)
    try:
        table = queries.compare_metrics(con, study_id=STUDY, metric="daily_return_std_pct")
    finally:
        con.close()
    assert table.rows
    assert all(row[table.columns.index("value")] is None for row in table.rows)
    csv_rows = list(csv.DictReader(io.StringIO(queries.render(table, "csv"))))
    assert all(row["value"] == "" for row in csv_rows)
    assert json.loads(queries.render(table, "json"))[0]["value"] is None


def test_render_refuses_an_unknown_format() -> None:
    empty = queries.Table(columns=("a",), rows=())
    with pytest.raises(ValueError, match="unknown format"):
        queries.render(empty, "xlsx")
    assert queries.render(empty, "csv") == "a\n"


def test_incomplete_and_resource_queries_on_an_empty_registry(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "empty")
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        assert queries.incomplete_attempts(con).rows == ()
        assert queries.resource_use(con).rows == ()
        assert queries.compare_metrics(con).rows == ()
    finally:
        con.close()


def test_cli_runs_each_command_and_maps_failures_to_status_two(
    registry: tuple[RegistryLayout, BlobStore], capsys: pytest.CaptureFixture[str]
) -> None:
    layout, blobs = registry
    root = str(layout.root)
    assert cli.main(["--root", root, "rebuild"]) == 0
    assert json.loads(capsys.readouterr().out)["publications"] >= 1

    assert cli.main(["--root", root, "status", "--format", "md"]) == 0
    status_out = capsys.readouterr().out
    assert "scientific" in status_out
    assert "| table | rows |" in status_out

    assert cli.main(["--root", root, "compare", "--study", STUDY, "--format", "json"]) == 0
    compared = json.loads(capsys.readouterr().out)
    assert {row["arm_label"] for row in compared} == {"A", "B"}

    assert cli.main(["--root", root, "incomplete", "--format", "csv"]) == 0
    assert "failed" in capsys.readouterr().out

    assert cli.main(["--root", root, "resources", "--format", "md"]) == 0
    capsys.readouterr()

    evaluation_id = _complete_evaluation(layout, blobs)
    assert (
        cli.main(["--root", root, "lineage", "--evaluation", evaluation_id, "--metric", "sharpe"])
        == 0
    )
    lineage = json.loads(capsys.readouterr().out)
    assert lineage["event_table"] == "trades"
    assert len(lineage["event_rows"]) == 2

    assert (
        cli.main(["--root", root, "lineage", "--evaluation", "0" * 64, "--metric", "sharpe"]) == 2
    )
    assert "registry error" in capsys.readouterr().err


def test_cli_refuses_a_tampered_publication_store(
    registry: tuple[RegistryLayout, BlobStore], capsys: pytest.CaptureFixture[str]
) -> None:
    layout, _ = registry
    victim = next(layout.publications.glob("*.json"))
    victim.chmod(0o644)
    victim.write_bytes(b"{}")
    assert cli.main(["--root", str(layout.root), "compare"]) == 2
    assert "registry error" in capsys.readouterr().err


def test_every_computed_metric_field_is_catalogued_with_a_unit_and_definition() -> None:
    fields = {field.name for field in dataclasses.fields(EpisodeMetrics)}
    catalogued = {metric.name for metric in METRIC_CATALOG}
    assert catalogued == fields - set(AVAILABILITY_FIELDS)
    assert set(METRIC_UNITS) == catalogued
    assert all(metric.definition for metric in METRIC_CATALOG)
    owners = {
        metric.name: metric.availability_field
        for metric in METRIC_CATALOG
        if metric.availability_field
    }
    assert owners["breach_rate"] == "breach_rate_availability"
    assert owners["daily_return_std_pct"] == "daily_return_availability"


def test_the_environment_step_path_never_imports_the_registry() -> None:
    forbidden = ("experiments.registry", "duckdb", "market_data.dataset_sql")
    offenders: list[str] = []
    for package in ("simulation", "compute", "trading", "decisioning"):
        for source in sorted((REPO / package).rglob("*.py")):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    names = [node.module]
                for name in names:
                    if any(name == item or name.startswith(item + ".") for item in forbidden):
                        offenders.append(f"{source.relative_to(REPO)}: {names}")
    assert offenders == []


def test_publication_and_read_model_are_never_written_by_readers(
    registry: tuple[RegistryLayout, BlobStore],
) -> None:
    layout, blobs = registry
    before = sorted(path.name for path in layout.publications.iterdir())
    con = open_registry(layout, blobs)
    con.close()
    assert sorted(path.name for path in layout.publications.iterdir()) == before
