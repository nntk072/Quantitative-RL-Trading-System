"""Focused contracts for Studio subprocess dispatch and completion."""

import subprocess
import sys
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from qrl.studio.jobs import StudioJob, StudioJobManager

from artifacts.invariants import InvariantViolationError, require_present


class FakeProcess:
    def __init__(self, output: str, code: int = 0) -> None:
        self.stdout = StringIO(output)
        self.code = code

    def wait(self) -> int:
        return self.code


class StudioJobTests(TestCase):
    def test_worker_observation_uses_process_handles(self) -> None:
        from types import SimpleNamespace

        with TemporaryDirectory() as directory:
            manager = StudioJobManager(Path(directory))
            for name in ("live", "exited", "recovered"):
                manager._jobs[name] = StudioJob(
                    job_id=name, kind="train", command=[], status="running"
                )
            manager._processes["live"] = SimpleNamespace(pid=123, poll=lambda: None)  # type: ignore[assignment]
            manager._processes["exited"] = SimpleNamespace(pid=124, poll=lambda: 1)  # type: ignore[assignment]
            snapshots = {job["job_id"]: job["worker_process"] for job in manager.list_jobs()}
            self.assertEqual(snapshots["live"], {"status": "running", "pid": 123})
            self.assertEqual(snapshots["exited"]["status"], "exited")
            self.assertEqual(snapshots["recovered"], {"status": "unverified", "pid": None})

    def test_module_help_dispatch(self) -> None:
        for args, expected in (
            (["qrl.cli", "train", "--help"], "--algo"),
            (["training.cli", "train", "--help"], "--algo"),
            (["qrl.cli", "evaluate", "reanalyze", "--help"], "--output"),
            (["evaluation.cli", "reanalyze", "--help"], "--run"),
            (["qrl.cli", "config", "validate", "--help"], "--json"),
            (["qrl.cli", "study", "validate", "--help"], "--study"),
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, "-m", *args], capture_output=True, text=True, timeout=30
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected, result.stdout)
                self.assertEqual(result.stderr, "")

    def test_launch_requires_new_outputs_for_research_jobs(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root))
            with self.assertRaises(InvariantViolationError):
                manager.launch("train")
            existing = Path(root) / "existing.json"
            existing.write_text("{}")
            with self.assertRaises(InvariantViolationError):
                manager.launch("evaluate", required_outputs=[existing])

    def test_completion_requires_evidence(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root))
            for kind, output, code, expected in (
                ("doctor", "", 0, "incomplete"),
                ("doctor", "diagnostic result\n", 0, "succeeded"),
                ("doctor", "failure detail\n", 2, "failed"),
                ("train", "started\n", 0, "incomplete"),
                ("evaluate", "started\n", 0, "incomplete"),
            ):
                with self.subTest(kind=kind, output=output, code=code):
                    job = StudioJob(job_id="test", kind=kind, command=["fake"])
                    with patch(
                        "qrl.studio.jobs.subprocess.Popen", return_value=FakeProcess(output, code)
                    ) as popen:
                        manager._run_job(job)
                    popen.assert_called_once()
                    self.assertEqual(job.status, expected)
                    self.assertEqual(job.exit_code, code)
                    if output:
                        self.assertIn(output.strip(), job.log_lines)

    def test_required_output_must_exist(self) -> None:
        with TemporaryDirectory() as root:
            path = Path(root) / "manifest.json"
            manager = StudioJobManager(Path(root))
            job = StudioJob(job_id="test", kind="train", command=["fake"], required_outputs=(path,))
            with patch("qrl.studio.jobs.subprocess.Popen", return_value=FakeProcess("done\n")):
                manager._run_job(job)
            self.assertEqual(job.status, "incomplete")
            path.write_text("{}")
            job = StudioJob(
                job_id="test2", kind="train", command=["fake"], required_outputs=(path,)
            )
            with patch("qrl.studio.jobs.subprocess.Popen", return_value=FakeProcess("done\n")):
                manager._run_job(job)
            self.assertEqual(job.status, "unverified")

    def test_receipt_precedes_dispatch_and_request_deduplicates(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root), max_jobs=1)
            with patch("qrl.studio.jobs.Thread") as thread:
                first = manager.launch("doctor", request_id="request-1")
                receipt = Path(root) / "logs" / "studio" / "jobs" / f"{first.job_id}.json"
                self.assertTrue(receipt.is_file())
                second = manager.launch("doctor", request_id="request-1")
                self.assertEqual(first.job_id, second.job_id)
                with self.assertRaises(InvariantViolationError):
                    manager.launch("config_validate", request_id="request-1")
                manager.launch("doctor", request_id="request-2")
                self.assertIsNotNone(manager.get_job(first.job_id))
                self.assertEqual(thread.return_value.start.call_count, 2)

    def test_restart_never_replays_pending_dispatch(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root))
            with patch("qrl.studio.jobs.Thread"):
                job = manager.launch("doctor", request_id="request-1")
            with patch("qrl.studio.jobs.subprocess.Popen") as popen:
                recovered = StudioJobManager(Path(root))
                self.assertIn(
                    require_present(recovered.get_job(job.job_id), "fixture value is required")[
                        "status"
                    ],
                    {"unknown", "interrupted"},
                )
                self.assertEqual(
                    recovered.launch("doctor", request_id="request-1").job_id, job.job_id
                )
                popen.assert_not_called()

    def test_receipt_recovery_checks_pid_without_signaling(self) -> None:
        for exists, expected in ((True, "unknown"), (False, "interrupted")):
            with self.subTest(exists=exists), TemporaryDirectory() as root:
                manager = StudioJobManager(Path(root))
                manager._persist(
                    StudioJob(
                        job_id="fixture",
                        kind="doctor",
                        command=["fake"],
                        status="running",
                        owner_pid=12345678,
                    )
                )
                with (
                    patch("psutil.pid_exists", return_value=exists) as probe,
                    patch("os.kill", side_effect=AssertionError("PID probe must not signal")),
                    patch("qrl.studio.jobs.subprocess.Popen") as popen,
                ):
                    recovered = StudioJobManager(Path(root)).get_job("fixture")
                self.assertIsNotNone(recovered)
                self.assertEqual(
                    require_present(recovered, "fixture value is required")["status"], expected
                )
                probe.assert_called_once_with(12345678)
                popen.assert_not_called()

    def test_receipt_recovery_keeps_unobservable_owner_unknown(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root))
            manager._persist(
                StudioJob(
                    job_id="fixture",
                    kind="doctor",
                    command=["fake"],
                    status="running",
                    owner_pid=12345678,
                )
            )
            with patch("psutil.pid_exists", side_effect=PermissionError("unavailable")):
                recovered = StudioJobManager(Path(root)).get_job("fixture")
            self.assertIsNotNone(recovered)
            self.assertEqual(
                require_present(recovered, "fixture value is required")["status"], "unknown"
            )

    def test_receipt_write_failure_prevents_dispatch(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root))
            with (
                patch("qrl.studio.jobs.write_json_atomic", side_effect=OSError("disk full")),
                patch("qrl.studio.jobs.Thread") as thread,
            ):
                with self.assertRaises(OSError):
                    manager.launch("doctor")
                thread.assert_not_called()

    def test_log_buffer_is_bounded_and_persisted(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root))
            job = StudioJob(job_id="bounded", kind="doctor", command=["fake"])
            with patch(
                "qrl.studio.jobs.subprocess.Popen",
                return_value=FakeProcess("line\n" * 2100),
            ):
                manager._run_job(job)
            self.assertEqual(len(job.log_lines), 2000)
            recovered = StudioJobManager(Path(root)).get_job("bounded")
            self.assertEqual(
                len(require_present(recovered, "fixture value is required")["log_lines"]), 2000
            )
            self.assertEqual(
                require_present(recovered, "fixture value is required")["status"], "succeeded"
            )

    def test_direct_dispatch_requires_scoped_admission(self) -> None:
        with TemporaryDirectory() as root:
            manager = StudioJobManager(Path(root))
            with patch("qrl.studio.jobs.Thread") as thread:
                for kind in ("train", "evaluate", "pytest", "mt5_history"):
                    with self.subTest(kind=kind), self.assertRaises(InvariantViolationError):
                        manager.launch(kind, required_outputs=[Path(root) / "new.json"])
                with self.assertRaises(InvariantViolationError):
                    manager.launch("doctor", ["--root", "/tmp"])
                thread.assert_not_called()

    def test_admitted_draft_binds_command_receipt_and_deduplicates(self) -> None:
        import hashlib
        import json

        from qrl.studio.jobs import AdmittedJob, command_identity

        with TemporaryDirectory() as root:
            base = Path(root)
            output = base / "outputs" / "new.json"
            evidence = base / "evidence.json"
            evidence.write_text("verified", encoding="utf-8")
            receipt = base / "admission.json"
            args = ("train", "--algo", "ppo")
            identity = {
                "study_id": "registered",
                "source_commit": "commit",
                "data_manifest_sha256": "b" * 64,
                "period_role": "development_validation",
                "draft_sha256": "a" * 64,
                "config_sha256": "c" * 64,
                "command_sha256": command_identity("train", args, (output,)),
            }
            receipt.write_text(
                json.dumps(
                    {
                        "schema_version": "run-admission-v1",
                        "status": "ADMITTED",
                        "identity": identity,
                        "gates": {"study": "PASS"},
                        "evidence": {
                            "study": {
                                "path": "evidence.json",
                                "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            from qrl.studio.jobs import admission_preview_id

            job = AdmittedJob("train", args, (output,), receipt, identity, {"study": "PASS"})
            manager = StudioJobManager(base)
            selector = {"action": "train", "study_id": "registered", "revision": "r1"}
            preview = admission_preview_id(job)
            with (
                patch(
                    "qrl.studio.admission.resolve_registered_action",
                    return_value=(job, "a" * 64, "c" * 64),
                ) as resolver,
                patch("qrl.studio.jobs.Thread") as thread,
            ):
                with self.assertRaises(InvariantViolationError):
                    manager.launch_registered(selector, preview_id="changed", request_id="r")
                first = manager.launch_registered(selector, preview_id=preview, request_id="r")
                second = manager.launch_registered(selector, preview_id=preview, request_id="r")
                self.assertEqual(first.job_id, second.job_id)
                self.assertEqual(resolver.call_count, 3)
                thread.return_value.start.assert_called_once()
                evidence.write_text("changed", encoding="utf-8")
                with self.assertRaises(ValueError):
                    manager.launch_registered(selector, preview_id=preview, request_id="r")
