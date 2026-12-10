"""Serve a metrics Registry over HTTP for scraping (stdlib only; no external monitoring dependency).

``GET /metrics`` returns the registry's text exposition; any other path is a 404. The server binds to the address
given (default loopback). It has no write path and does not change any metric.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .metrics import Registry

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def make_handler(registry: Registry) -> type[BaseHTTPRequestHandler]:
    """Return a request handler bound to one registry.

    Args:
        registry: Registry whose exposition is served at ``/metrics``.

    Returns:
        A ``BaseHTTPRequestHandler`` subclass.
    """

    class MetricsHandler(BaseHTTPRequestHandler):
        """HTTP handler that serves one registry's exposition on ``/metrics``."""

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            """Serves the registry on ``/metrics``; any other path is a 404."""
            if self.path != "/metrics":
                self.send_error(404)
                return
            body = registry.render().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - base signature
            """Suppresses the per-request access log of the base handler.

            Args:
                format: Format string of the base handler's message; unused.
                *args: Arguments for the format string; unused.
            """
            return

    return MetricsHandler


def serve(registry: Registry, host: str = "127.0.0.1", port: int = 9464) -> ThreadingHTTPServer:
    """Create (but do not start) a server for the registry.

    Args:
        registry: Registry to expose.
        host: Bind address; loopback by default.
        port: Bind port; 0 picks a free port.

    Returns:
        The bound server; call ``serve_forever`` or ``shutdown`` on it.
    """
    return ThreadingHTTPServer((host, port), make_handler(registry))
