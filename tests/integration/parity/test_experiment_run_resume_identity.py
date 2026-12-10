"""A resumed experiment-run attempt uses the resume identity recorded by its interrupted attempt.

The executor resolves each job's variant with the component registry, records the resume
identity in every attempt's provenance, and reuses an interrupted attempt's checkpoint only when
the recorded identity is the same. The end-to-end checks drive the real controller with a fake
worker and the synthetic registry fixture, so they use no data and no compute.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest

from artifacts.blobs import BlobStore
from experiments.registry.code_identity import current_code_identity
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.records import RegistryLayout
from experiments.runs import checkpoint_lineage
from experiments.runs.resume_identity import job_effective_variant
from tests.integration.parity import result_registry_support as support

MODULE_PATH = Path(__file__).resolve().parents[3] / "experiments/runs/execution.py"
SPEC = importlib.util.spec_from_file_location("experiment_run_controller_resume", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
controller = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controller)

KEY = "test_variant__seed1"
FINGERPRINT = "c" * 64


def _write_checkpoint(path: Path, steps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("checkpoint", str(steps))


def _write_provenance(attempt_dir: Path, *, attempt: int, resume_id: str | None) -> None:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, Any] = {
        "experiment_run_fingerprint": FINGERPRINT,
        "run_key": KEY,
        "attempt": attempt,
    }
    if resume_id is not None:
        provenance["resume_id"] = resume_id
    (attempt_dir / "attempt_provenance.json").write_text(json.dumps(provenance), encoding="utf-8")


def test_interrupted_attempt_checkpoint_is_reused_only_with_the_recorded_resume_id(
    tmp_path: Path,
) -> None:
    run_out = tmp_path / "run"
    attempt_dir = run_out / "runs" / "attempts" / KEY / "attempt1"
    _write_provenance(attempt_dir, attempt=1, resume_id="recorded-resume")
    checkpoint = attempt_dir / "model" / "ppo_ckpt_2_steps.zip"
    _write_checkpoint(checkpoint, 2)

    matching = checkpoint_lineage.choose_resume_checkpoint(
        run_out, KEY, 1, FINGERPRINT, {}, resume_id="recorded-resume"
    )
    other_backend = checkpoint_lineage.choose_resume_checkpoint(
        run_out, KEY, 1, FINGERPRINT, {}, resume_id="other-backend-resume"
    )
    unknown = checkpoint_lineage.choose_resume_checkpoint(run_out, KEY, 1, FINGERPRINT, {})

    assert matching == (checkpoint, "interrupted_experiment_run_attempt")
    assert other_backend == (None, None)
    assert unknown == (None, None)


def test_attempt_without_a_recorded_resume_id_is_not_reused_for_a_resume(tmp_path: Path) -> None:
    run_out = tmp_path / "run"
    attempt_dir = run_out / "runs" / "attempts" / KEY / "attempt1"
    _write_provenance(attempt_dir, attempt=1, resume_id=None)
    _write_checkpoint(attempt_dir / "model" / "ppo_ckpt_2_steps.zip", 2)

    assert (
        checkpoint_lineage.latest_resumable_checkpoint(
            run_out, KEY, 1, FINGERPRINT, resume_id="recorded-resume"
        )
        is None
    )
    assert checkpoint_lineage.latest_resumable_checkpoint(run_out, KEY, 1, FINGERPRINT) is not None


def test_job_identity_is_the_registry_identity_of_a_catalogued_variant() -> None:
    variant = "entry_execution_market_control"
    first, reason = job_effective_variant(variant, 7, steps=1000)
    again, _ = job_effective_variant(variant, 7, steps=1000)
    longer, _ = job_effective_variant(variant, 7, steps=2000)
    other_seed, _ = job_effective_variant(variant, 8, steps=1000)

    assert reason is None and first is not None and again is not None
    assert longer is not None and other_seed is not None
    assert first.run_identity(7).resume_id == again.run_identity(7).resume_id
    assert first.run_identity(7).resume_id != other_seed.run_identity(8).resume_id
    assert first.run_identity(7).resume_id != longer.run_identity(7).resume_id


def test_unknown_variant_has_no_resume_identity_and_says_why() -> None:
    effective, reason = job_effective_variant("no_such_variant_in_catalog", 7, steps=10)

    assert effective is None
    assert reason is not None and reason.startswith("variant identity unavailable")


@pytest.fixture
def controller_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "config" / "base").mkdir(parents=True)
    (root / "config" / "experiment_runs").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "config" / "base" / "default.yaml").write_text(
        "data:\n  split:\n    train_end: '2025-12-31'\n    test_start: '2026-01-01'\n"
        "  raw_dir: data\n  m1_files: {}\n  tick_files: {}\n",
        encoding="utf-8",
    )
    (root / "config" / "experiments.yaml").write_text(
        "variants:\n  - name: test_variant\n", encoding="utf-8"
    )
    (root / "config" / "experiment_runs" / "variant_list.txt").write_text(
        "test_variant\n", encoding="utf-8"
    )
    (root / "config" / "experiment_runs" / "test.yaml").write_text(
        "schema_version: 1\n"
        "experiment_run_id: test_resume_identity\n"
        "variant_file: config/experiment_runs/variant_list.txt\n"
        "variants: [test_variant]\n"
        "seeds: [1]\n"
        "timesteps: 2\n"
        "data_source: frames\n"
        "split:\n  train_end: '2025-12-31'\n  test_start: '2026-01-01'\n"
        "evaluation:\n  locked_oos_role: final_report_only\n  selection_allowed: false\n  deterministic: true\n",
        encoding="utf-8",
    )
    worker = root / "fake_worker.py"
    worker.write_text(
        f"#!{sys.executable}\n"
        "import os\nimport zipfile\nfrom pathlib import Path\nimport sys\n"
        "out = Path(os.environ['OUT_DIR'])\n"
        "(out / 'model').mkdir(exist_ok=True)\n"
        "with zipfile.ZipFile(out / 'model' / 'ppo_ckpt_1_steps.zip', 'w') as archive:\n"
        "    archive.writestr('checkpoint', 'interrupted weights')\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    worker.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Codex Test"], check=True)
    subprocess.run(
        ["git", "-C", str(root), "config", "user.email", "codex-test@example.invalid"],
        check=True,
    )
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)
    monkeypatch.setattr(controller, "ROOT", root)
    monkeypatch.setattr(
        controller,
        "available_resources",
        lambda: {"cpu_affinity": 16, "cpu_ids": list(range(16)), "memory_limit_bytes": 0},
    )
    monkeypatch.setattr(
        controller,
        "runtime_metadata",
        lambda: {"python": "3.12", "machine": "x86_64", "packages": {}, "gpu": "test"},
    )
    monkeypatch.setattr(controller.signal, "signal", lambda *_args: None)
    return root


def _run_controller(
    monkeypatch: pytest.MonkeyPatch, root: Path, *, resume: bool, variant_effective: Any
) -> int:
    argv = [
        "experiment_run_controller.py",
        "--experiment-run-spec",
        str(root / "config" / "experiment_runs" / "test.yaml"),
        "--test-worker",
        str(root / "fake_worker.py"),
        "--launch-engine",
        "legacy",
    ]
    if resume:
        argv.append("--resume")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        controller,
        "job_effective_variant",
        lambda _variant, _seed, **_kwargs: (variant_effective, None),
    )
    cast(Any, controller).STOP = False
    return int(controller.main())


def _interrupt_first_job(out: Path) -> None:
    manifest_path = out / "experiment_run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["jobs"][0]["status"] = "running"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


@pytest.mark.parametrize(
    ("resumed_effective_name", "expect_reuse"),
    [("shared", True), ("other", False)],
)
def test_resumed_attempt_uses_the_recorded_resume_id(
    controller_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    resumed_effective_name: str,
    expect_reuse: bool,
) -> None:
    _family, _plan, effective = support.synthetic_effective()
    recorded = effective["shared"]
    resumed = effective[resumed_effective_name]
    out = controller_root / "outputs" / "gpu_experiment_runs" / "test_resume_identity"

    assert (
        _run_controller(monkeypatch, controller_root, resume=False, variant_effective=recorded) == 1
    )
    first = json.loads(
        (out / "runs" / "attempts" / KEY / "attempt1" / "attempt_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert first["resume_id"] == recorded.run_identity(1).resume_id

    _interrupt_first_job(out)
    assert (
        _run_controller(monkeypatch, controller_root, resume=True, variant_effective=resumed) == 1
    )

    second = json.loads(
        (out / "runs" / "attempts" / KEY / "attempt2" / "attempt_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert second["resume_from_attempt"] == 1
    assert second["resume_id"] == resumed.run_identity(1).resume_id
    if expect_reuse:
        assert second["resume_checkpoint"] is not None
        assert second["resume_origin"] == "interrupted_experiment_run_attempt"
    else:
        assert second["resume_checkpoint"] is None
        assert second["resume_id"] != first["resume_id"]


def test_attempts_are_published_to_the_run_registry(
    controller_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _family, _plan, effective = support.synthetic_effective()
    recorded = effective["shared"]
    out = controller_root / "outputs" / "gpu_experiment_runs" / "test_resume_identity"

    assert (
        _run_controller(monkeypatch, controller_root, resume=False, variant_effective=recorded) == 1
    )

    layout = RegistryLayout(out / "registry")
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        rows = con.execute(
            "SELECT attempt_id, resume_id, engineering_status, scientific_outcome, code_identity"
            " FROM run_attempts"
        ).fetchall()
    finally:
        con.close()
    assert rows == [
        (
            f"{recorded.run_identity(1).resume_id}/attempt-001",
            recorded.run_identity(1).resume_id,
            "failed",
            "not_evaluated",
            current_code_identity(),
        )
    ]
