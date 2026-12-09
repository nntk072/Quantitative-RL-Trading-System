"""Resource-sample producer: fixture samples round-trip per attempt; impossible values are refused.

Fixture samples exercise this code only. They are not measurements and carry no evidence.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.records import RegistryLayout, list_publication_files
from experiments.registry.resource_completion import ResourceSample, record_resource_samples
from experiments.registry.run_completion import record_run_completion
from tests.integration.parity import result_registry_support as support
from training.configuration.variant_registry import EffectiveVariant, RunIdentity


@pytest.fixture
def run() -> tuple[EffectiveVariant, RunIdentity]:
    _family, _plan, effective = support.synthetic_effective()
    variant = effective["shared"]
    return variant, variant.run_identity(1)


def _sample(index: int, **overrides: object) -> ResourceSample:
    values: dict[str, object] = {
        "sample_index": index,
        "sampled_at": f"2026-12-02T10:0{index}:00+00:00",
        "cpu_seconds": 1.5 * (index + 1),
        "peak_rss_bytes": 1_000_000 + index,
        "gpu_memory_bytes": None,
    }
    values |= overrides
    return ResourceSample(**values)  # type: ignore[arg-type]


def test_fixture_samples_round_trip_under_their_attempt(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    record_run_completion(
        layout.root,
        effective=variant,
        identity=identity,
        attempt_number=1,
        engineering_status="succeeded",
        config_bytes=b"{}",
    )
    record_resource_samples(
        layout.root,
        identity=identity,
        attempt_number=1,
        samples=[_sample(0), _sample(1, cpu_seconds=None)],
    )

    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
            "SELECT sample_index, cpu_seconds, peak_rss_bytes, gpu_memory_bytes FROM resource_samples ORDER BY sample_index"
        ).fetchall()
    finally:
        con.close()

    assert rows == [(0, 1.5, 1_000_000, None), (1, None, 1_000_001, None)]


@pytest.mark.parametrize(
    "bad",
    [
        {"cpu_seconds": -1.0},
        {"cpu_seconds": float("nan")},
        {"peak_rss_bytes": -5},
        {"gpu_memory_bytes": 1 << 64},
        {"sampled_at": " "},
    ],
)
def test_impossible_values_are_refused_and_nothing_is_written(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity], bad: dict[str, object]
) -> None:
    _variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")

    with pytest.raises(ValueError):
        record_resource_samples(
            layout.root,
            identity=identity,
            attempt_number=1,
            samples=[_sample(0, **bad)],
        )
    assert list_publication_files(layout) == []


def test_duplicate_sample_indices_are_refused(
    tmp_path: Path, run: tuple[EffectiveVariant, RunIdentity]
) -> None:
    _variant, identity = run
    layout = RegistryLayout(tmp_path / "registry")

    with pytest.raises(ValueError, match="unique"):
        record_resource_samples(
            layout.root,
            identity=identity,
            attempt_number=1,
            samples=[_sample(0), _sample(0)],
        )
