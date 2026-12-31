from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from artifacts import (
    ArtifactManifest,
    BaselineValidation,
    RetentionClass,
    atomic,
    promote_to_baseline,
)
from artifacts.atomic import fsync_tree, write_bytes_atomic
from artifacts.integrity import INDEX_NAME, file_index_entries, write_file_index


def _manifest() -> ArtifactManifest:
    return ArtifactManifest(
        kind="evaluation",
        artifact_id="evaluation:durability",
        retention=RetentionClass.BASELINE_PROMOTABLE,
        parents=("run:seed42",),
        provenance={"source_revision": "abc123"},
    )


def _accept(_: Path) -> BaselineValidation:
    return BaselineValidation("durability-check", ("metrics",))


def test_promotion_flushes_staged_tree_before_rename_and_parent_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "candidate"
    source.mkdir()
    (source / "metrics.json").write_bytes(b"{}\n")
    destination = tmp_path / "baseline" / "candidate-v1"
    events: list[tuple[str, str]] = []
    real_fsync_tree = atomic.fsync_tree
    real_fsync_directory = atomic.fsync_directory
    real_rename = os.rename

    def recording_fsync_tree(root: str | Path) -> None:
        events.append(("tree", str(Path(root).name)))
        real_fsync_tree(root)

    def recording_fsync_directory(path: str | Path) -> None:
        events.append(("directory", str(Path(path).resolve())))
        real_fsync_directory(path)

    def recording_rename(src: object, dst: object, *args: object, **kwargs: object) -> None:
        events.append(("rename", str(Path(str(dst)).resolve())))
        real_rename(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr("artifacts.promotion.fsync_tree", recording_fsync_tree)
    monkeypatch.setattr("artifacts.promotion.fsync_directory", recording_fsync_directory)
    monkeypatch.setattr("os.rename", recording_rename)

    promote_to_baseline(source, destination, _manifest(), validate=_accept)

    kinds = [kind for kind, _ in events]
    rename_at = kinds.index("rename")
    assert kinds[:rename_at] == ["tree"]
    assert events[rename_at] == ("rename", str(destination.resolve()))
    assert events[rename_at + 1] == ("directory", str((tmp_path / "baseline").resolve()))
    assert len(events) == rename_at + 2


def test_atomic_replace_flushes_its_parent_directory_after_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "nested" / "metrics.json"
    flushed: list[str] = []
    real_fsync_directory = atomic.fsync_directory

    def recording(path: str | Path) -> None:
        flushed.append(str(Path(path).resolve()))
        real_fsync_directory(path)

    monkeypatch.setattr("artifacts.atomic.fsync_directory", recording)

    write_bytes_atomic(destination, b"{}\n")

    assert flushed == [str(destination.parent.resolve())]
    assert destination.read_bytes() == b"{}\n"


def test_fsync_tree_flushes_children_before_their_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "staged"
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "leaf.json").write_text("{}\n", encoding="utf-8")
    (root / "top.json").write_text("{}\n", encoding="utf-8")
    order: list[str] = []
    real_directory = atomic.fsync_directory

    def recording(path: str | Path) -> None:
        order.append(Path(path).relative_to(root).as_posix())
        real_directory(path)

    monkeypatch.setattr("artifacts.atomic.fsync_directory", recording)

    fsync_tree(root)

    assert order.index("a/b") < order.index("a") < order.index(".")
    assert order[-1] == "."


def test_fsync_tree_skips_dangling_symbolic_links(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    (root / "metrics.json").write_text("{}\n", encoding="utf-8")
    os.symlink(tmp_path / "does-not-exist.json", root / "dangling.json")

    fsync_tree(root)

    assert os.path.islink(root / "dangling.json")


def test_file_index_entries_match_the_written_index_and_exclude_it(tmp_path: Path) -> None:
    root = tmp_path / "artifact"
    (root / "payload").mkdir(parents=True)
    (root / "payload" / "metrics.json").write_bytes(b'{"net_return": 0.12}\n')
    (root / "manifest.json").write_text(
        json.dumps(_manifest().to_dict(), sort_keys=True), encoding="utf-8"
    )

    entries = file_index_entries(root)
    write_file_index(root)

    assert set(entries) == {"manifest.json", "payload/metrics.json"}
    assert INDEX_NAME not in entries
    written = json.loads((root / INDEX_NAME).read_text(encoding="utf-8"))
    assert written["files"] == entries


def test_windows_directory_flushes_are_noops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic, "_is_windows", lambda: True)
    absent = tmp_path / "not-created"
    atomic.fsync_directory(absent)
    atomic.fsync_tree(absent)
    assert not absent.exists()
