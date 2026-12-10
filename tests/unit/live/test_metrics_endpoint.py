"""The metrics endpoint serves the registry exposition at /metrics and nothing else."""

from __future__ import annotations

import threading
import urllib.error
import urllib.request

from live.operability.endpoint import serve
from live.operability.metrics import Registry


def _server_for(registry: Registry):
    server = serve(registry, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_metrics_path_serves_the_registry_exposition() -> None:
    registry = Registry()
    fills = registry.counter("fills_recorded_total", "fills stored once")
    fills.inc(3)
    server = _server_for(registry)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/metrics"
        with urllib.request.urlopen(url, timeout=10) as response:
            body = response.read().decode("utf-8")
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/plain")
    finally:
        server.shutdown()
        server.server_close()
    assert "fills_recorded_total 3" in body


def test_other_paths_are_not_served() -> None:
    server = _server_for(Registry())
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/admin"
        try:
            urllib.request.urlopen(url, timeout=10)
            raised = False
        except urllib.error.HTTPError as error:
            raised = error.code == 404
    finally:
        server.shutdown()
        server.server_close()
    assert raised
