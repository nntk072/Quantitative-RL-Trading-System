"""Focused Studio transport and workspace security contracts."""

import http.client
import json
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from qrl.studio.disk_browser import list_disk_directory, preview_disk_file, write_workspace_file
from qrl.studio.server import serve_studio

from artifacts.invariants import InvariantViolationError


class StudioSecurityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state: Any = SimpleNamespace(
            bearer_token="test-token",
            token_expires_at=time.monotonic() + 60,
            job_manager=object(),
            tracer=SimpleNamespace(span=lambda _: nullcontext()),
            metrics_registry=SimpleNamespace(render=lambda: "test_metric 1\n"),
            client_events=[],
        )
        self.server = serve_studio(cast(Any, self.state), host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method: Any, path: Any, headers: Any = None, body: Any = None) -> Any:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_metrics_and_expired_credentials(self):
        self.assertEqual(self.request("GET", "/metrics")[0], 401)
        self.assertEqual(
            self.request("GET", "/metrics", {"Authorization": "Bearer test-token"})[0], 200
        )
        self.state.token_expires_at = time.monotonic() - 1
        self.assertEqual(
            self.request("GET", "/api/overview", {"Authorization": "Bearer test-token"})[0], 401
        )

    def test_origin_and_host_are_exact(self):
        auth = {"Authorization": "Bearer test-token"}
        for origin in ("http://localhost:1", "http://evil.example", "null"):
            self.assertEqual(
                self.request("POST", "/api/control/pause", {**auth, "Origin": origin}, "{}")[0], 403
            )
        self.assertEqual(self.request("GET", "/healthz", {"Host": "evil.example"})[0], 403)
        origin = f"http://127.0.0.1:{self.server.server_port}"
        headers = {**auth, "Origin": origin, "Content-Type": "application/json"}
        self.assertEqual(
            self.request("POST", "/api/debug/client-events", headers, '{"message":"private"}')[0],
            200,
        )
        self.assertNotIn("private", json.dumps(self.state.client_events))

    def test_mutation_requires_authentication_and_json(self):
        self.assertEqual(self.request("POST", "/api/debug/client-events", {}, "{}")[0], 401)
        self.assertEqual(
            self.request(
                "POST", "/api/debug/client-events", {"Authorization": "Bearer test-token"}, "{}"
            )[0],
            400,
        )
        headers = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
        self.assertEqual(
            self.request("POST", "/api/debug/client-events", headers, '{"value":NaN}')[0], 400
        )

    def test_client_event_history_is_bounded(self):
        self.state.client_events = [{"index": i} for i in range(100)]
        headers = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
        self.assertEqual(
            self.request("POST", "/api/debug/client-events", headers, '{"message":"fixture"}')[0],
            200,
        )
        self.assertEqual(len(self.state.client_events), 100)
        self.assertEqual(self.state.client_events[0]["index"], 1)

    def test_bad_body_is_rejected_before_dispatch(self):
        auth = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
        for body, status in (("[", 400), ("[]", 400)):
            self.assertEqual(
                self.request("POST", "/api/debug/client-events", auth, body)[0], status
            )
        self.assertEqual(
            self.request(
                "POST",
                "/api/debug/client-events",
                {**auth, "Content-Length": str(40 * 1024 * 1024)},
                "",
            )[0],
            413,
        )

    def test_remote_requires_authentication(self):
        self.state.bearer_token = None
        with self.assertRaises(ValueError):
            serve_studio(self.state, host="0.0.0.0", port=0)

    def test_browser_rejects_sensitive_ancestors_and_escape(self):
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("private")
        (self.root / "qrl").mkdir()
        with self.assertRaises(InvariantViolationError):
            preview_disk_file(self.root, ".git/config")
        with self.assertRaises(InvariantViolationError):
            list_disk_directory(self.root, "", root_scope="scratch_root")
        with self.assertRaises(InvariantViolationError):
            write_workspace_file(self.root, "qrl/module.py", "bad")
        (self.root / "alias.txt").symlink_to(self.root / ".git" / "config")
        with self.assertRaises(InvariantViolationError):
            preview_disk_file(self.root, "alias.txt")


def test_evidence_trees_cannot_be_modified_or_renamed(tmp_path: Path) -> None:
    """Evidence and receipts remain read-only through every file mutation."""
    from qrl.studio.disk_browser import (
        delete_workspace_paths,
        rename_workspace_path,
        write_workspace_file,
    )

    for relative in (
        "outputs/run/summary.json",
        "logs/studio/jobs/receipt.json",
        "learning/model.py",
        "configuration/default.yaml",
        "compute/worker.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original", encoding="utf-8")
        with unittest.TestCase().assertRaises(InvariantViolationError):
            write_workspace_file(tmp_path, relative, "changed")
        with unittest.TestCase().assertRaises(InvariantViolationError):
            delete_workspace_paths(tmp_path, [relative])
        with unittest.TestCase().assertRaises(InvariantViolationError):
            rename_workspace_path(tmp_path, relative, "renamed.json")
        assert path.read_text(encoding="utf-8") == "original"


def test_notes_reject_filesystem_aliases(tmp_path: Path) -> None:
    import os

    from qrl.studio.disk_browser import delete_workspace_paths, rename_workspace_path

    source = tmp_path / "learning/source.py"
    source.parent.mkdir()
    source.write_text("original")
    notes = tmp_path / "logs/studio/notes"
    notes.mkdir(parents=True)
    (notes / "symlink").symlink_to(source)
    os.link(source, notes / "hardlink")
    for name in ("symlink", "hardlink"):
        path = f"logs/studio/notes/{name}"
        with unittest.TestCase().assertRaises(InvariantViolationError):
            write_workspace_file(tmp_path, path, "changed")
        with unittest.TestCase().assertRaises(InvariantViolationError):
            delete_workspace_paths(tmp_path, [path])
        with unittest.TestCase().assertRaises(InvariantViolationError):
            rename_workspace_path(tmp_path, path, "renamed")
    assert source.read_text() == "original"
