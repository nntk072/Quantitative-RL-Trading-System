"""PERFORMANCE-BASELINE harness: summaries, frozen metadata and the output document."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "performance_baseline_harness",
    ROOT / "planning" / "native_modernization" / "performance_baseline" / "harness.py",
)
assert _SPEC is not None and _SPEC.loader is not None
harness = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(harness)


def test_summary_percentiles_and_dispersion() -> None:
    summary = harness.summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["p50"] == 3.0
    assert summary["mean"] == 3.0
    assert summary["n"] == 5
    assert summary["std"] > 0 and summary["ci95_half_width"] > 0


def test_a_single_sample_has_no_dispersion() -> None:
    summary = harness.summarize([0.5])
    assert summary["std"] == 0.0 and summary["ci95_half_width"] == 0.0


def test_empty_samples_are_refused() -> None:
    with pytest.raises(ValueError):
        harness.summarize([])


def test_unknown_workload_and_bad_reps_are_refused() -> None:
    with pytest.raises(KeyError):
        harness.measure("not_a_workload", 10, 1)
    with pytest.raises(ValueError):
        harness.measure("buffer_copy_numpy", 10, 0)


def test_document_records_frozen_metadata_and_every_repetition(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    status = harness.main(
        ["--workload", "buffer_copy_numpy", "--rows", "32", "--reps", "3", "--out", str(out)]
    )
    assert status == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["metadata"]["schema"] == harness.SCHEMA
    assert document["metadata"]["seed"] == harness.SEED
    record = document["workloads"][0]
    assert len(record["samples_seconds"]) == 3
    assert record["summary"]["n"] == 3
