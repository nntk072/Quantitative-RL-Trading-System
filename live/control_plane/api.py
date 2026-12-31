"""Authenticated stdlib HTTP control-plane API and lightweight live dashboard."""

from __future__ import annotations

import hmac
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from typing import Any

_JSON_TYPE = "application/json; charset=utf-8"
_HTML_TYPE = "text/html; charset=utf-8"

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>QRL Live Control Plane</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }
    .card { background: #1e293b; border-radius: 8px; padding: 1.25rem; max-width: 720px; }
    button { margin-right: 0.5rem; padding: 0.5rem 1rem; border-radius: 6px; border: none; cursor: pointer; }
    pre { background: #0b1120; padding: 1rem; border-radius: 6px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="card">
    <h1>QRL Live Control Plane</h1>
    <p>Provide your Bearer token to inspect status or issue pause/resume/flatten actions.</p>
    <input id="tok" type="password" placeholder="Bearer token" style="width: 60%; padding: 0.4rem;" />
    <button onclick="refreshStatus()">Refresh</button>
    <button onclick="postAction('/pause')">Pause</button>
    <button onclick="postAction('/resume')">Resume</button>
    <button onclick="postAction('/flatten')">Flatten</button>
    <pre id="out">Waiting for refresh...</pre>
  </div>
  <script>
    function headers() {
      const t = document.getElementById('tok').value;
      return { 'Authorization': 'Bearer ' + t };
    }
    async function refreshStatus() {
      const r = await fetch('/status', { headers: headers() });
      document.getElementById('out').textContent = await r.text();
    }
    async function postAction(path) {
      const r = await fetch(path, { method: 'POST', headers: headers() });
      document.getElementById('out').textContent = await r.text();
    }
  </script>
</body>
</html>
"""


@dataclass
class ControlPlaneController:
    """In-memory state and callbacks backing the authenticated control-plane API."""

    paused: bool = False
    flattened: bool = False
    open_positions: int = 0
    drift_multiplier: float = 1.0
    on_pause: Callable[[], None] | None = None
    on_resume: Callable[[], None] | None = None
    on_flatten: Callable[[], None] | None = None
    audit_log: list[dict[str, Any]] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def _record(self, action: str) -> None:
        """Append one immutable UTC audit entry for a control-plane mutation.

        Args:
            action: Name of the executed control-plane action.
        """
        self.audit_log.append(
            {
                "action": action,
                "timestamp_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "paused": self.paused,
                "flattened": self.flattened,
            }
        )

    def status_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe JSON snapshot of current control-plane state.

        Returns:
            Dictionary containing runtime state and recent audit events.
        """
        with self._lock:
            return {
                "paused": self.paused,
                "flattened": self.flattened,
                "open_positions": self.open_positions,
                "drift_multiplier": self.drift_multiplier,
                "recent_audit_events": list(self.audit_log[-20:]),
            }

    def pause(self) -> dict[str, Any]:
        """Pause new entry submissions and invoke the optional callback.

        Returns:
            Updated control-plane status snapshot.
        """
        with self._lock:
            self.paused = True
            if self.on_pause is not None:
                self.on_pause()
            self._record("pause")
            return {
                "paused": self.paused,
                "flattened": self.flattened,
                "open_positions": self.open_positions,
                "drift_multiplier": self.drift_multiplier,
            }

    def resume(self) -> dict[str, Any]:
        """Resume trading after a manual pause and invoke the optional callback.

        Returns:
            Updated control-plane status snapshot.
        """
        with self._lock:
            self.paused = False
            self.flattened = False
            if self.on_resume is not None:
                self.on_resume()
            self._record("resume")
            return {
                "paused": self.paused,
                "flattened": self.flattened,
                "open_positions": self.open_positions,
                "drift_multiplier": self.drift_multiplier,
            }

    def flatten(self) -> dict[str, Any]:
        """Request immediate position flattening and pause further entries.

        Returns:
            Updated control-plane status snapshot.
        """
        with self._lock:
            self.paused = True
            self.flattened = True
            if self.on_flatten is not None:
                self.on_flatten()
            self._record("flatten")
            return {
                "paused": self.paused,
                "flattened": self.flattened,
                "open_positions": self.open_positions,
                "drift_multiplier": self.drift_multiplier,
            }


def make_control_plane_handler(
    controller: ControlPlaneController,
    *,
    bearer_token: str,
) -> type[BaseHTTPRequestHandler]:
    """Create an authenticated HTTP handler for the live control plane.

    Args:
        controller: State and callbacks mutated by control requests.
        bearer_token: Non-empty secret checked with constant-time comparison.

    Returns:
        Configured ``BaseHTTPRequestHandler`` subclass.

    Raises:
        ValueError: If ``bearer_token`` is empty.
    """
    if not bearer_token:
        raise ValueError("bearer_token must be non-empty")
    expected_header = f"Bearer {bearer_token}"

    class ControlPlaneHandler(BaseHTTPRequestHandler):
        """HTTP handler serving ``/dashboard``, ``/status``, ``/pause``, ``/resume``, ``/flatten``."""

        def _is_authorized(self) -> bool:
            """Check the ``Authorization`` header using constant-time comparison.

            Returns:
                ``True`` when the supplied Bearer token matches ``bearer_token``.
            """
            supplied = self.headers.get("Authorization", "")
            return hmac.compare_digest(supplied, expected_header)

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            """Write an HTTP response with explicit status, MIME type, and length.

            Args:
                status: HTTP status code.
                content_type: MIME type header value.
                body: Response payload bytes.
            """
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            """Serve the unauthenticated dashboard shell or authenticated status JSON."""
            if self.path == "/dashboard":
                self._send(200, _HTML_TYPE, _DASHBOARD_HTML.encode("utf-8"))
                return
            if self.path == "/status":
                if not self._is_authorized():
                    self._send(401, _JSON_TYPE, b'{"error": "unauthorized"}')
                    return
                body = json.dumps(controller.status_snapshot()).encode("utf-8")
                self._send(200, _JSON_TYPE, body)
                return
            self._send(404, _JSON_TYPE, b'{"error": "not_found"}')

        def do_POST(self) -> None:
            """Handle authenticated ``/pause``, ``/resume``, and ``/flatten`` mutations."""
            if not self._is_authorized():
                self._send(401, _JSON_TYPE, b'{"error": "unauthorized"}')
                return
            if self.path == "/pause":
                payload = controller.pause()
            elif self.path == "/resume":
                payload = controller.resume()
            elif self.path == "/flatten":
                payload = controller.flatten()
            else:
                self._send(404, _JSON_TYPE, b'{"error": "not_found"}')
                return
            self._send(200, _JSON_TYPE, json.dumps(payload).encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:
            """Suppress default request logging so credentials are never echoed.

            Args:
                format: Unused format string.
                *args: Unused format arguments.
            """
            return

    return ControlPlaneHandler


def serve_control_plane(
    controller: ControlPlaneController,
    *,
    bearer_token: str,
    host: str = "127.0.0.1",
    port: int = 8081,
) -> ThreadingHTTPServer:
    """Create (without starting) an authenticated control-plane HTTP server.

    Args:
        controller: Backing runtime controller.
        bearer_token: Secret bearer token required on API routes.
        host: Bind address (defaults to loopback).
        port: Bind port (0 selects a free ephemeral port).

    Returns:
        Bound ``ThreadingHTTPServer`` instance.
    """
    return ThreadingHTTPServer(
        (host, port),
        make_control_plane_handler(controller, bearer_token=bearer_token),
    )
