"""Feature-set producer: the published digest is the pipeline identity hash, and bad input is refused."""

from __future__ import annotations

from pathlib import Path

import pytest

from artifacts.blobs import BlobStore
from experiments.registry.feature_set_completion import record_feature_set
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.records import RegistryLayout, list_publication_files
from features.pipeline.feature_registry import code_identity


def test_the_published_digest_is_the_pipeline_identity_hash(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    record_feature_set(layout.root, feature_set_id="full_po3_mtf", description="PO3 MTF set")

    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
            "SELECT feature_set_id, digest, description FROM feature_sets"
        ).fetchall()
    finally:
        con.close()

    assert rows == [("full_po3_mtf", code_identity(), "PO3 MTF set")]


@pytest.mark.parametrize(("feature_set_id", "description"), [("  ", "x"), ("set", "")])
def test_empty_identifier_or_description_is_refused_and_nothing_is_written(
    tmp_path: Path, feature_set_id: str, description: str
) -> None:
    layout = RegistryLayout(tmp_path / "registry")

    with pytest.raises(ValueError):
        record_feature_set(layout.root, feature_set_id=feature_set_id, description=description)
    assert list_publication_files(layout) == []
