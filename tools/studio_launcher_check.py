"""Verify the platform launcher against an installed Studio in temporary state."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import psutil


def verify_studio_http(url: str, manifest: dict[str, Any], token: str) -> dict[str, int]:
    """Verify a local Studio listener and its installed assets using fixture credentials."""
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.port is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("The Studio probe requires an explicit loopback HTTP port")
    if not token:
        raise ValueError("The Studio probe requires QRL_STUDIO_API_TOKEN")
    base = url.rstrip("/") + "/"
    deadline = time.monotonic() + 120
    while True:
        try:
            with urllib.request.urlopen(base + "healthz", timeout=2) as response:
                if response.status != 200:
                    raise ValueError("Studio health check failed")
            break
        except (OSError, urllib.error.URLError, http.client.HTTPException):
            if time.monotonic() >= deadline:
                raise TimeoutError("Studio health check timed out") from None
            time.sleep(1)
    for name, expected in manifest["files"].items():
        with urllib.request.urlopen(
            base + ("" if name == "index.html" else name), timeout=5
        ) as response:
            if hashlib.sha256(response.read()).hexdigest() != expected:
                raise ValueError(f"Studio asset identity differs: {name}")
    try:
        urllib.request.urlopen(base + "api/config/schema", timeout=5).close()
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise
    else:
        raise ValueError("Studio API accepted a request without the fixture token")
    request = urllib.request.Request(
        base + "api/config/schema", headers={"Authorization": f"Bearer {token}"}
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        if response.status != 200 or not isinstance(json.load(response), dict):
            raise ValueError("Studio authenticated schema check failed")
    return {"health": 200, "assets": len(manifest["files"]), "authenticated_schema": 200}


def verify_cli(workspace: Path, env: dict[str, str]) -> None:
    """Check the installed command outside the source checkout and Studio process."""
    executable = shutil.which("qrl", path=env["PATH"])
    if executable is None:
        raise ValueError("Installed qrl command was not found on PATH")
    clean_env = {
        key: value
        for key, value in env.items()
        if not key.startswith("QRL_STUDIO_") and key != "PYTHONPATH"
    }
    result = subprocess.run(
        [executable, "--help"],
        cwd=workspace,
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    if "usage: qrl" not in result.stdout:
        raise ValueError("Installed qrl command did not return its help")


def main() -> None:
    """Run the native launcher and verify its health and bundled index."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", choices=("native", "powershell"), default="native")
    parser.add_argument(
        "--probe-url", help="Verify an already running local container using QRL_STUDIO_API_TOKEN"
    )
    parser.add_argument(
        "--manifest", type=Path, default=root / "qrl/studio/static/dist/bundle-manifest.json"
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.probe_url:
        result = verify_studio_http(
            args.probe_url, manifest, os.environ.get("QRL_STUDIO_API_TOKEN", "")
        )
        with TemporaryDirectory(prefix="qrl-studio-cli-") as directory:
            verify_cli(Path(directory), dict(os.environ))
        print(json.dumps({**result, "cli_help": True}))
        return
    powershell = sys.platform == "win32" or args.launcher == "powershell"
    launcher = "start_studio.ps1" if powershell else "start_studio.sh"
    with TemporaryDirectory(prefix="qrl-studio-launcher-") as directory:
        workspace = Path(directory)
        (workspace / "scripts").mkdir()
        shutil.copy2(root / "scripts" / launcher, workspace / "scripts" / launcher)
        (workspace / "config/base").mkdir(parents=True)
        shutil.copyfile(root / "config/base/default.yaml", workspace / "config/base/default.yaml")
        script = str(workspace / "scripts" / launcher)
        command = (
            [
                "pwsh",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script,
            ]
            if powershell
            else ["bash", script]
        )
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("QRL_STUDIO_") and key != "PYTHONPATH"
        }
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        token = "studio-launcher-fixture-token-0123456789"
        env.update(
            QRL_STUDIO_API_TOKEN=token,
            QRL_STUDIO_HOST="127.0.0.1",
            QRL_STUDIO_PORT="0",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        verify_cli(workspace, env)
        log_path = workspace / "startup.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    text = log_path.read_text(encoding="utf-8", errors="replace")
                    urls = [
                        line.split(" on ", 1)[1]
                        for line in text.splitlines()
                        if line.startswith("QRL Studio listening on ")
                    ]
                    if urls:
                        break
                    if process.poll() is not None:
                        raise RuntimeError("Studio launcher failed: " + text)
                    time.sleep(0.1)
                else:
                    raise TimeoutError("Studio launcher did not start")
                if not urls[-1].startswith("http://127.0.0.1:"):
                    raise ValueError("unexpected Studio listener")
                checks = verify_studio_http(urls[-1], manifest, token)
            finally:
                try:
                    parent = psutil.Process(process.pid)
                    owned = [*parent.children(recursive=True), parent]
                except psutil.NoSuchProcess:
                    owned = []
                for child in owned:
                    with suppress(psutil.NoSuchProcess):
                        child.terminate()
                _, alive = psutil.wait_procs(owned, timeout=5)
                for child in alive:
                    with suppress(psutil.NoSuchProcess):
                        child.kill()
                psutil.wait_procs(alive, timeout=5)
                process.wait(timeout=5)
    print(json.dumps({"platform": sys.platform, "launcher": launcher, **checks, "cli_help": True}))


if __name__ == "__main__":
    main()
