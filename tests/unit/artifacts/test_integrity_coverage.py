"""File-index verification refusals: unsupported filesystem entries and a malformed index shape."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from artifacts.integrity import (
    INDEX_NAME,
    ArtifactIntegrityError,
    file_index_entries,
    verify_file_index,
)


def test_fifo_inside_artifact_tree_is_refused(tmp_path: Path) -> None:
    (tmp_path / "data.bin").write_bytes(b"payload")
    os.mkfifo(tmp_path / "pipe")

    with pytest.raises(ArtifactIntegrityError, match="unsupported entry in artifact: pipe"):
        file_index_entries(tmp_path)


@pytest.mark.parametrize(
    "index",
    [
        {"schema_version": 2, "files": {}},
        {"schema_version": 1, "files": []},
    ],
)
def test_index_with_wrong_schema_or_shape_is_refused(
    tmp_path: Path, index: dict[str, object]
) -> None:
    (tmp_path / INDEX_NAME).write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="file index has an invalid shape"):
        verify_file_index(tmp_path)
