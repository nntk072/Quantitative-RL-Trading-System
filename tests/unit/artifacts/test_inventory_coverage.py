"""Inventory of special filesystem entries: a named pipe is reported as kind 'other' with no digest or link data."""

from __future__ import annotations

import os
from pathlib import Path

from artifacts.inventory import inventory_tree


def test_named_pipe_is_inventoried_as_other_without_file_fields(tmp_path: Path) -> None:
    (tmp_path / "data.bin").write_bytes(b"payload")
    os.mkfifo(tmp_path / "pipe")

    inventory = inventory_tree(tmp_path, verify=True)
    entries = {entry.path: entry for entry in inventory.entries}

    pipe = entries["pipe"]
    assert pipe.kind == "other"
    assert pipe.size is None
    assert pipe.sha256 is None
    assert pipe.symlink_target is None
    assert pipe.index_state is None
    assert pipe.manifest_state is None
    assert pipe.retention is None
    assert not pipe.is_problem
    assert entries["data.bin"].kind == "file"
    assert entries["data.bin"].sha256 is not None
