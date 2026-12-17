from __future__ import annotations

from pathlib import Path

import pytest

from compute.slurm.clusters import load_cluster_registry, partition_profile


def test_cluster_registry_tracks_x86_and_gh200_arm64_partitions() -> None:
    registry = load_cluster_registry()
    assert "triton" in registry
    gh200 = partition_profile("gpu-grace-h200-141g", cluster="triton")
    assert gh200["arch"] == "aarch64"
    assert gh200["venv"] == ".venv-arm"
    assert gh200["max_gpu_hours"] == 12
    h200 = partition_profile("gpu-h200-141g-short", cluster="triton")
    assert h200["arch"] == "x86_64"
    assert h200["venv"] == ".venv-x86"


def test_cluster_registry_validation_errors(tmp_path: Path) -> None:
    bad_root = tmp_path / "bad.yaml"
    bad_root.write_text("- item\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_cluster_registry(bad_root)

    empty = tmp_path / "empty.yaml"
    empty.write_text("clusters: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty clusters"):
        load_cluster_registry(empty)

    bad_part = tmp_path / "bad_part.yaml"
    bad_part.write_text("clusters:\n  c1:\n    partitions:\n      p1: bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        partition_profile("p1", cluster="c1", config_path=bad_part)

    with pytest.raises(KeyError, match="unknown cluster"):
        partition_profile("p1", cluster="missing")
    with pytest.raises(KeyError, match="unknown partition"):
        partition_profile("missing", cluster="triton")
