"""Attempt publication: atomic commit order, partial-file detection and duplicate completions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.runs.task_commit import (
    COMPLETE_MARKER,
    MANIFEST,
    AttemptVerdict,
    CommitConflictError,
    publish_attempt,
    publish_failure,
    verify_attempt,
)
from experiments.runs.task_graph import DagError
from experiments.runs.task_state import ScientificOutcome

KEY = "k" * 64


def _attempt(tmp_path: Path, attempt_id: str = "a001") -> Path:
    """Create an attempt directory holding one finished output file.

    Args:
        tmp_path: Pytest temporary directory.
        attempt_id: Attempt directory name.

    Returns:
        Attempt directory with ``outputs/bars.bin``.
    """
    attempt_dir = tmp_path / KEY / attempt_id
    (attempt_dir / "outputs").mkdir(parents=True)
    (attempt_dir / "outputs" / "bars.bin").write_bytes(b"bars-v1")
    return attempt_dir


def _publish(attempt_dir: Path, outcome: ScientificOutcome = ScientificOutcome.COMPLETED) -> None:
    """Publish the single output of an attempt directory.

    Args:
        attempt_dir: Attempt directory built by ``_attempt``.
        outcome: Scientific outcome to declare.
    """
    publish_attempt(
        attempt_dir,
        task_key=KEY,
        attempt_id=attempt_dir.name,
        outputs={"bars": "outputs/bars.bin"},
        outcome=outcome,
    )


def test_published_attempt_verifies_with_outputs_and_outcome(tmp_path: Path) -> None:
    attempt_dir = _attempt(tmp_path)

    _publish(attempt_dir, ScientificOutcome.BREACHED)
    verdict = verify_attempt(attempt_dir, task_key=KEY, attempt_id="a001")

    assert verdict.verdict is AttemptVerdict.COMMITTED
    assert verdict.outcome is ScientificOutcome.BREACHED
    assert verdict.outputs == ("bars",)
    assert verdict.manifest_sha256 is not None


def test_attempt_without_completion_marker_is_incomplete(tmp_path: Path) -> None:
    attempt_dir = _attempt(tmp_path)
    (attempt_dir / MANIFEST).write_text("{}", encoding="utf-8")

    verdict = verify_attempt(attempt_dir, task_key=KEY, attempt_id="a001")

    assert verdict.verdict is AttemptVerdict.INCOMPLETE
    assert verdict.reason == "no completion marker"


def test_truncated_manifest_and_changed_output_are_incomplete(tmp_path: Path) -> None:
    attempt_dir = _attempt(tmp_path)
    _publish(attempt_dir)
    manifest = attempt_dir / MANIFEST
    manifest.write_bytes(manifest.read_bytes()[:20])

    assert verify_attempt(attempt_dir, task_key=KEY, attempt_id="a001").reason == (
        "manifest checksum does not match marker"
    )

    attempt_dir = _attempt(tmp_path, "a002")
    _publish(attempt_dir)
    (attempt_dir / "outputs" / "bars.bin").write_bytes(b"bars-cut")

    verdict = verify_attempt(attempt_dir, task_key=KEY, attempt_id="a002")

    assert verdict.verdict is AttemptVerdict.INCOMPLETE
    assert "checksum mismatch" in verdict.reason


def test_marker_for_another_attempt_or_unreadable_marker_is_incomplete(tmp_path: Path) -> None:
    attempt_dir = _attempt(tmp_path)
    _publish(attempt_dir)

    assert (
        verify_attempt(attempt_dir, task_key=KEY, attempt_id="a009").reason
        == "marker belongs to another task or attempt"
    )

    (attempt_dir / COMPLETE_MARKER).write_text("{half", encoding="utf-8")
    assert (
        verify_attempt(attempt_dir, task_key=KEY, attempt_id="a001").reason
        == "unreadable completion marker"
    )


def test_completion_and_failure_markers_together_fail_closed(tmp_path: Path) -> None:
    attempt_dir = _attempt(tmp_path)
    _publish(attempt_dir)
    (attempt_dir / "_FAILED.json").write_text(json.dumps({"reason": "x"}), encoding="utf-8")

    verdict = verify_attempt(attempt_dir, task_key=KEY, attempt_id="a001")

    assert verdict.verdict is AttemptVerdict.INCOMPLETE
    assert "both" in verdict.reason


def test_republishing_identical_result_is_a_noop_and_different_result_is_refused(
    tmp_path: Path,
) -> None:
    attempt_dir = _attempt(tmp_path)
    _publish(attempt_dir)
    first = verify_attempt(attempt_dir, task_key=KEY, attempt_id="a001")

    _publish(attempt_dir)
    assert verify_attempt(attempt_dir, task_key=KEY, attempt_id="a001") == first

    (attempt_dir / "outputs" / "bars.bin").write_bytes(b"bars-v2")
    with pytest.raises(CommitConflictError, match="different result"):
        _publish(attempt_dir)


def test_outputs_must_stay_inside_the_attempt_directory(tmp_path: Path) -> None:
    attempt_dir = _attempt(tmp_path)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")

    for relpath in ("../outside.bin", str(outside)):
        with pytest.raises(DagError, match="outside the attempt directory"):
            publish_attempt(
                attempt_dir,
                task_key=KEY,
                attempt_id="a001",
                outputs={"bars": relpath},
                outcome=ScientificOutcome.COMPLETED,
            )
    (attempt_dir / "outputs" / "link.bin").symlink_to(outside)
    with pytest.raises(DagError, match="outside the attempt directory"):
        publish_attempt(
            attempt_dir,
            task_key=KEY,
            attempt_id="a001",
            outputs={"bars": "outputs/link.bin"},
            outcome=ScientificOutcome.COMPLETED,
        )


def test_engineering_failure_marker_is_a_failed_verdict_and_blocks_commit(tmp_path: Path) -> None:
    attempt_dir = _attempt(tmp_path)

    verdict = publish_failure(attempt_dir, task_key=KEY, attempt_id="a001", reason="bad bars")

    assert verdict.verdict is AttemptVerdict.FAILED
    assert verdict.reason == "bad bars"
    with pytest.raises(CommitConflictError):
        _publish(attempt_dir)
