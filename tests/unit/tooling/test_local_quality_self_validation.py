"""Detector and infrastructure self-validation controls (Workstream N)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from tools.quality.local_checks.analyzer_execution import _vulnerability_db_provenance
from tools.quality.local_checks.hosted_reporting import consolidate_hosted_reports
from tools.quality.local_checks.product_oracles import exercise_product_oracles
from tools.quality.local_checks.quality_reporting import (
    compare_performance_evidence,
    generate_quality_dashboard,
)
from tools.quality.local_checks.run_evidence import (
    publish_quality_manifest,
    quality_source_identity,
    quality_timestamp,
    run_quality_process,
    verify_quality_manifest,
    write_quality_json,
)
from tools.quality.local_checks.sbom import (
    _is_non_pypi_wheel,
    generate_cyclonedx_sbom,
)


def test_n01_ruff_clean_and_defective_controls(tmp_path: Path) -> None:
    """N01: Ruff passes on clean Python and detects lint/format defects on defective code."""
    clean = tmp_path / "clean.py"
    clean.write_text(
        '"""Clean module."""\n\n\ndef add(a: int, b: int) -> int:\n    """Add two ints."""\n    return a + b\n'
    )
    bad = tmp_path / "bad.py"
    bad.write_text("import os\nx=1\n")

    ruff_exe = str(Path(sys.executable).parent / "ruff")
    res_clean = run_quality_process(
        [ruff_exe, "check", str(clean)], tmp_path / "clean.log", 15, findings_codes=(1,)
    )
    res_bad = run_quality_process(
        [ruff_exe, "check", str(bad)], tmp_path / "bad.log", 15, findings_codes=(1,)
    )
    assert res_clean["status"] == "ok"
    assert res_bad["status"] == "findings"


def test_n02_mypy_clean_and_defective_controls(tmp_path: Path) -> None:
    """N02: Mypy passes on valid typing and detects invalid assignment."""
    clean = tmp_path / "typed_ok.py"
    clean.write_text("def f(x: int) -> int:\n    return x + 1\n")
    bad = tmp_path / "typed_bad.py"
    bad.write_text('def f(x: int) -> int:\n    return "not an int"\n')

    mypy_exe = str(Path(sys.executable).parent / "mypy")
    res_clean = run_quality_process(
        [mypy_exe, "--no-error-summary", str(clean)],
        tmp_path / "mclean.log",
        30,
        findings_codes=(1,),
    )
    res_bad = run_quality_process(
        [mypy_exe, "--no-error-summary", str(bad)],
        tmp_path / "mbad.log",
        30,
        findings_codes=(1,),
    )
    assert res_clean["status"] == "ok"
    assert res_bad["status"] == "findings"


@pytest.mark.parametrize(
    ("registry", "expected"),
    [
        ("https://pypi.org/simple", False),
        ("https://pypi.org/simple/download.pytorch.org", False),
        ("https://download.pytorch.org/whl/cu130", True),
        ("https://pypi.org.attacker.example/simple", True),
    ],
)
def test_n06_registry_classification_uses_exact_url_host(registry: str, expected: bool) -> None:
    """Registry provenance is based on the URL host, not domain text in its path."""
    assert _is_non_pypi_wheel("numpy", "2.2.0", {"registry": registry}) is expected


def test_n06_sbom_reconciles_lock_and_unrepresented_packages(tmp_path: Path) -> None:
    """N06/E02: CycloneDX SBOM records locked, non-PyPI, and unrepresented distributions."""
    lock = tmp_path / "uv.lock"
    lock.write_text(
        'version = 1\n\n[[package]]\nname = "torch"\nversion = "2.14.0+cu130"\n'
        'source = { registry = "https://download.pytorch.org/whl/cu130" }\n'
        'dependencies = [{ name = "numpy" }]\n\n'
        '[[package]]\nname = "numpy"\nversion = "2.2.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n',
        encoding="utf-8",
    )
    site_dir = tmp_path / "site"
    (site_dir / "extra_pkg-1.0.0.dist-info").mkdir(parents=True)
    (site_dir / "extra_pkg-1.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: extra-pkg\nVersion: 1.0.0\n"
    )

    out = tmp_path / "out"
    out.mkdir()
    res = generate_cyclonedx_sbom(out, lock_path=lock, site_paths=[str(site_dir)])
    assert res["status"] == "scope_limited"
    assert res["format"] == "CycloneDX-1.5"
    assert any(p["name"] == "torch" for p in res["non_pypi_packages"])
    assert any(p["name"] == "extra-pkg" for p in res["unrepresented_installed"])
    sbom_doc = json.loads((out / "sbom.cdx.json").read_text(encoding="utf-8"))
    assert sbom_doc["bomFormat"] == "CycloneDX"
    assert sbom_doc["specVersion"] == "1.5"


def test_n06_vulnerability_db_provenance_discloses_missing_and_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N06/E04: Offline vulnerability scanners disclose missing or stale databases."""
    monkeypatch.setenv("TRIVY_CACHE_DIR", str(tmp_path / "trivy-missing"))
    missing = _vulnerability_db_provenance("trivy")
    assert missing is not None and missing["offline"] is True and missing["db_available"] is False

    meta_dir = tmp_path / "trivy-stale" / "db"
    meta_dir.mkdir(parents=True)
    (meta_dir / "metadata.json").write_text(
        json.dumps(
            {
                "Version": 2,
                "UpdatedAt": "2020-01-01T00:00:00Z",
                "NextUpdate": "2020-01-02T00:00:00Z",
            }
        )
    )
    monkeypatch.setenv("TRIVY_CACHE_DIR", str(tmp_path / "trivy-stale"))
    stale = _vulnerability_db_provenance("trivy")
    assert stale is not None and stale["db_available"] is True and stale["stale"] is True


def test_n09_product_oracles_reject_invalid_target_and_pass_valid_bytes() -> None:
    """N09: Product oracles exercise all 6 targets on bounded inputs and reject unknown targets."""
    exercise_product_oracles(b"\x01\x02\x03\x04" * 8, "all")
    with pytest.raises(KeyError):
        exercise_product_oracles(b"\x00", "nonexistent_target")


def test_n13_n14_manifest_tampering_and_incomplete_hosted_consolidation(tmp_path: Path) -> None:
    """N13/N14: Tampered manifest artifacts fail verification; missing hosted groups fail consolidation."""
    out = tmp_path / "run"
    out.mkdir()
    artifact = out / "data.txt"
    artifact.write_text("original")
    write_quality_json(out / "result.json", {"status": "ok"})
    publish_quality_manifest(
        out, quality_source_identity(), quality_timestamp(), "doctor", {"status": "ok"}, "advisory"
    )
    verify_quality_manifest(out / "manifest.json")

    (out / "result.json").write_text('{"status": "tampered"}\n')
    with pytest.raises(ValueError):
        verify_quality_manifest(out / "manifest.json")

    consolidated = consolidate_hosted_reports(
        [], {"commit": "abc", "head_sha": "abc", "run_id": "1"}
    )
    assert consolidated["status"] == "incomplete"
    assert len(consolidated["missing_groups"]) == 13


def test_n16_performance_repeated_samples_and_protocol_mismatch(tmp_path: Path) -> None:
    """N16/J04-J05: Performance comparator computes sample stats and rejects mismatched protocol/units."""
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"ppo_collect_fps": "higher"}))

    before.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark_identity": "ppo-cpu-v1",
                "protocol": "warmup=2,runs=3",
                "metrics": {"ppo_collect_fps": {"samples": [100.0, 102.0, 98.0], "unit": "fps"}},
            }
        )
    )
    after.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark_identity": "ppo-cpu-v1",
                "protocol": "warmup=2,runs=3",
                "metrics": {"ppo_collect_fps": {"samples": [80.0, 82.0, 78.0], "unit": "fps"}},
            }
        )
    )
    res = compare_performance_evidence(before, after, json.loads(metrics.read_text()), 0.05)
    assert res["status"] == "findings"
    assert res["comparisons"][0]["sample_count_before"] == 3
    assert res["comparisons"][0]["stdev_before"] is not None

    after.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark_identity": "ppo-cpu-v1",
                "protocol": "warmup=0,runs=1",
                "metrics": {"ppo_collect_fps": {"samples": [100.0], "unit": "fps"}},
            }
        )
    )
    with pytest.raises(ValueError, match="protocol"):
        compare_performance_evidence(before, after, json.loads(metrics.read_text()), 0.05)


def test_l03_dashboard_preserves_null_for_missing_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L03/L05: Dashboard consolidates summaries and keeps missing domains null, not zero."""
    import tools.quality.local_checks.quality_reporting as qr

    monkeypatch.setattr(qr, "OUTPUT", tmp_path)
    out = tmp_path / "dash"
    out.mkdir()
    res = generate_quality_dashboard(out, None, None, None, False)
    assert res["status"] == "ok"
    summaries = json.loads((out / "summaries.json").read_text(encoding="utf-8"))
    assert summaries["coverage"] is None
    assert summaries["mutation"] is None
