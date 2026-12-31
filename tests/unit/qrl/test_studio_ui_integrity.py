"""Static DOM, JS handler, and API route integrity checks for QRL Studio HTML."""

from __future__ import annotations

import json
import re
import threading
import urllib.request
from pathlib import Path

from qrl.studio.server import StudioState, serve_studio
from qrl.studio.ui import render_studio_html

_SERVER_PATH = Path(__file__).resolve().parents[3] / "qrl" / "studio" / "server.py"


def _extract_script(html: str) -> str:
    """Return concatenated inline ``<script>`` bodies from the rendered HTML.

    Args:
        html: Full rendered HTML document string.

    Returns:
        Concatenated JavaScript source code from inline script tags.
    """
    blocks = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    return "\n".join(blocks)


def _extract_server_routes() -> set[str]:
    """Collect literal ``/api/...`` route paths declared in ``qrl/studio/server.py``.

    Returns:
        Set of exact API route strings handled by ``do_GET`` or ``do_POST``.
    """
    src = _SERVER_PATH.read_text(encoding="utf-8")
    return set(
        re.findall(r'"/api/[^"]+"', src)[i][1:-1]
        for i in range(len(re.findall(r'"/api/[^"]+"', src)))
    ) | set(re.findall(r'route\.startswith\("(/api/[^"]+)"\)', src))


def test_studio_html_has_no_unreplaced_placeholders() -> None:
    """Verify template placeholders are fully expanded in rendered Studio HTML."""
    html = render_studio_html()
    for token in ("__CSS__", "__CHART_PANEL__", "__CHART_JS__"):
        assert token not in html
    assert not re.search(r'onclick="[^"]*\(\'\'', html), (
        "Found Python-unescaped single quote inside JS onclick handler"
    )


def test_studio_onclick_handlers_are_defined() -> None:
    """Verify every inline ``onclick="fn(...)"`` calls a defined JS function."""
    html = render_studio_html()
    script = _extract_script(html)
    defined = set(re.findall(r"(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", script))
    calls = re.findall(r'onclick="([A-Za-z_][A-Za-z0-9_]*)\s*\(', html)
    missing = sorted({fn for fn in calls if fn != "if" and fn not in defined})
    assert missing == [], f"Undefined onclick handlers: {missing}"


def test_studio_get_element_by_id_targets_exist() -> None:
    """Verify every literal ``document.getElementById('...')`` exists in HTML."""
    html = render_studio_html()
    script = _extract_script(html)
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    refs = re.findall(r"document\.getElementById\('([^']+)'\)", script)
    # Ignore dynamic prefix patterns like 'tab-' concatenated with a variable.
    missing = sorted({ref for ref in refs if not ref.endswith("-") and ref not in ids})
    assert missing == [], f"Missing DOM id targets: {missing}"


def test_studio_datalist_and_auth_controls_present() -> None:
    """Verify KLineChart Pro host, Feature Lab, Alert modal, and auth controls exist."""
    html = render_studio_html()
    assert 'id="sb-operands"' in html
    assert 'id="auth-token"' in html
    assert 'id="sb-saved-presets"' in html
    assert 'id="kline-pro-host"' in html
    assert 'id="alert-modal"' in html
    assert 'id="replay-slider"' in html
    assert 'id="fl-features-body"' in html
    assert 'id="tr-promoted-features"' in html
    assert 'id="tearsheet-strip"' in html
    assert 'id="dom-sweep-qty"' in html


def test_studio_fetched_api_routes_exist_in_server() -> None:
    """Verify every literal ``/api/...`` URL fetched in JS matches ``server.py``."""
    html = render_studio_html()
    script = _extract_script(html)
    routes = _extract_server_routes()
    fetched = set(re.findall(r"fetch\('(/api/[^'?]+)", script)) | set(
        re.findall(r"cpAction\('(/api/[^'?]+)", script)
    )
    missing: list[str] = []
    for url in sorted(fetched):
        if url in routes:
            continue
        if any(url.startswith(prefix) for prefix in routes if prefix.endswith("/")):
            continue
        missing.append(url)
    assert missing == [], f"JS fetches unknown API routes: {missing}"


def test_studio_debug_telemetry_bridge_records_and_caps(tmp_path: Path) -> None:
    """Verify ``/api/debug/client-events`` and ``/api/debug/state`` enforce the 100-event cap."""
    state = StudioState(repo_root=tmp_path)
    server = serve_studio(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        for i in range(105):
            payload = json.dumps(
                {
                    "kind": "window_error",
                    "message": f"boom-{i}",
                    "source": "chart.js",
                    "stack": "x" * 600,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/debug/client-events",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 200
                assert body["recorded"] is True
                assert body["count"] == min(i + 1, 100)

        with urllib.request.urlopen(f"{base}/api/debug/state", timeout=5) as resp:
            debug = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert debug["active_candle_count"] == 0
            assert len(debug["client_events"]) == 50
            assert debug["client_events"][-1]["message"] == "Client error"
            assert "stack" not in debug["client_events"][-1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
