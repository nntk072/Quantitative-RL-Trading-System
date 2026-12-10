from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from artifacts import ArtifactManifest, RetentionClass, inventory_tree
from artifacts.identity import file_sha256
from artifacts.integrity import write_file_index
from artifacts.inventory import InventoryEntry, RetentionInventory


def _snapshot(root: Path) -> dict[str, tuple[str, bytes | str]]:
    """Capture every entry's kind and content so a scan can be shown to change nothing."""
    state: dict[str, tuple[str, bytes | str]] = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        if path.is_symlink():
            state[key] = ("link", os.readlink(path))
        elif path.is_dir():
            state[key] = ("dir", "")
        else:
            state[key] = ("file", path.read_bytes())
    return state


def _artifact(root: Path) -> Path:
    """Build an indexed artifact with a manifest that declares baseline retention."""
    artifact = root / "candidate-v1"
    (artifact / "payload").mkdir(parents=True)
    (artifact / "payload" / "metrics.json").write_bytes(b'{"net_return": 0.12}\n')
    manifest = ArtifactManifest(
        kind="evaluation",
        artifact_id="evaluation:inventory",
        retention=RetentionClass.BASELINE_PROMOTABLE,
        parents=("run:seed42",),
        provenance={"source_revision": "abc123"},
    )
    (artifact / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), sort_keys=True), encoding="utf-8"
    )
    write_file_index(artifact)
    return artifact


def _entry(inventory: RetentionInventory, path: str) -> InventoryEntry:
    matches = [entry for entry in inventory.entries if entry.path == path]
    assert len(matches) == 1, path
    return matches[0]


def test_inventory_reports_kind_owner_size_and_hash_without_changing_the_tree(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    artifact = _artifact(root)
    before = _snapshot(root)

    inventory = inventory_tree(root)

    assert _snapshot(root) == before
    metrics = _entry(inventory, "candidate-v1/payload/metrics.json")
    assert metrics.kind == "file"
    assert metrics.size == (artifact / "payload" / "metrics.json").stat().st_size
    assert metrics.sha256 == file_sha256(artifact / "payload" / "metrics.json")
    assert metrics.owner_uid == os.getuid()
    assert metrics.owner_gid == os.getgid()
    assert metrics.symlink_target is None
    assert metrics.dangling is False and metrics.escapes_root is False


def test_inventory_declares_indexed_artifact_state_and_retention(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _artifact(root)

    inventory = inventory_tree(root)

    artifact = _entry(inventory, "candidate-v1")
    assert artifact.kind == "directory"
    assert artifact.index_state == "valid"
    assert artifact.manifest_state == "valid"
    assert artifact.retention == "baseline-promotable"
    assert inventory.problems() == ()


def test_inventory_flags_checksum_corruption_without_repairing_it(tmp_path: Path) -> None:
    root = tmp_path / "store"
    artifact = _artifact(root)
    target = artifact / "payload" / "metrics.json"
    corrupted = bytearray(target.read_bytes())
    corrupted[0] ^= 0x01
    target.write_bytes(bytes(corrupted))

    inventory = inventory_tree(root)

    state = _entry(inventory, "candidate-v1").index_state
    assert state is not None and state.startswith("invalid: ArtifactChecksumError")
    assert "payload/metrics.json" in state
    assert target.read_bytes() == bytes(corrupted)
    assert _entry(inventory, "candidate-v1") in inventory.problems()


def test_inventory_reports_symlink_target_and_flags_dangling_and_escaping_links(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    artifact = _artifact(root)
    inside = artifact / "payload" / "metrics.json"
    os.symlink(inside, root / "inside-alias.json")
    os.symlink(tmp_path / "outside.json", root / "escape.json")
    (tmp_path / "outside.json").write_text("{}\n", encoding="utf-8")
    os.symlink(root / "missing-target.json", root / "dangling.json")

    inventory = inventory_tree(root)

    inside_alias = _entry(inventory, "inside-alias.json")
    assert inside_alias.kind == "symlink"
    assert inside_alias.symlink_target == str(inside)
    assert inside_alias.dangling is False and inside_alias.escapes_root is False

    escape = _entry(inventory, "escape.json")
    assert escape.escapes_root is True and escape.dangling is False

    dangling = _entry(inventory, "dangling.json")
    assert dangling.dangling is True
    assert dangling.symlink_target == str(root / "missing-target.json")
    assert {entry.path for entry in inventory.problems()} == {"escape.json", "dangling.json"}


def test_inventory_does_not_descend_into_symlinked_directories(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _artifact(root)
    external = tmp_path / "external"
    (external / "nested").mkdir(parents=True)
    (external / "nested" / "data.bin").write_bytes(b"x")
    os.symlink(external, root / "linked-dir")

    inventory = inventory_tree(root)

    linked = _entry(inventory, "linked-dir")
    assert linked.kind == "symlink" and linked.escapes_root is True
    assert not any(entry.path.startswith("linked-dir/") for entry in inventory.entries)


def test_invalid_manifest_is_reported_not_silently_classified(tmp_path: Path) -> None:
    root = tmp_path / "store"
    artifact = _artifact(root)
    (artifact / "manifest.json").write_text('{"retention": "shred-it"}', encoding="utf-8")

    inventory = inventory_tree(root)

    entry = _entry(inventory, "candidate-v1")
    assert entry.manifest_state is not None and entry.manifest_state.startswith("invalid")
    assert entry.retention is None
    assert entry in inventory.problems()


def test_unindexed_directory_is_unclassified_and_not_a_problem(tmp_path: Path) -> None:
    root = tmp_path / "store"
    (root / "logs").mkdir(parents=True)
    (root / "logs" / "worker.log").write_text("ok\n", encoding="utf-8")

    inventory = inventory_tree(root)

    logs = _entry(inventory, "logs")
    assert logs.index_state is None and logs.manifest_state is None and logs.retention is None
    assert inventory.problems() == ()


def test_verify_false_skips_hashing_and_marks_indexes_not_verified(tmp_path: Path) -> None:
    root = tmp_path / "store"
    artifact = _artifact(root)
    (artifact / "payload" / "metrics.json").write_bytes(b"tampered\n")

    inventory = inventory_tree(root, verify=False)

    assert _entry(inventory, "candidate-v1").index_state == "not-verified"
    assert _entry(inventory, "candidate-v1/payload/metrics.json").sha256 is None


def test_inventory_serializes_to_json_compatible_mapping(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _artifact(root)

    payload = inventory_tree(root).to_dict()

    assert payload["root"] == str(root.resolve())
    assert json.loads(json.dumps(payload))["entries"][0]["path"] == "."


def test_inventory_refuses_a_non_directory_root(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        inventory_tree(target)
