"""Local equivalents of the required Studio CI jobs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "qrl/studio/frontend"


def run(*args: str, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    """Run a CI command and propagate its exit status."""
    subprocess.run(args, cwd=cwd, env=env, check=True)


def frontend() -> None:
    """Check all frontend sources, tests, build and bundle integrity."""
    run("npm", "ci", cwd=FRONTEND)
    for script in ("lint", "lint:styles", "lint:html"):
        run("npm", "run", script, cwd=FRONTEND)
    tests = sorted(
        str(path.relative_to(FRONTEND))
        for pattern in ("*.test.ts", "*.test.mjs")
        for path in (FRONTEND / "tests").glob(pattern)
    )
    if not tests:
        raise RuntimeError("No Studio frontend tests found")
    run("node", "--experimental-strip-types", "--test", *tests, cwd=FRONTEND)
    run("npm", "run", "build", cwd=FRONTEND)
    from qrl.studio.bundle import verify_bundle

    dist = ROOT / "qrl/studio/static/dist"
    manifest = verify_bundle(dist)
    version = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))["version"]
    if manifest["version"] != version:
        raise RuntimeError("Studio bundle version differs from package.json")
    cdn = re.compile(rb"https?://(?:cdn\.|unpkg\.|fonts\.googleapis|cdnjs)")
    for path in dist.rglob("*"):
        if path.is_file() and cdn.search(path.read_bytes()):
            raise RuntimeError(f"External CDN URL in Studio asset: {path}")

    # Build with the declared backend in an isolated environment, as in CI.
    with tempfile.TemporaryDirectory(prefix="qrl-studio-wheel-") as directory:
        run(
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--outdir",
            directory,
            str(ROOT),
        )
        wheels = list(Path(directory).glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected one Studio wheel, found {len(wheels)}")
        prefix = "qrl/studio/static/dist/"
        with zipfile.ZipFile(wheels[0]) as archive:
            packaged = json.loads(archive.read(prefix + "bundle-manifest.json"))
            if packaged != manifest:
                raise RuntimeError("Studio wheel manifest differs from the verified bundle")
            for name, digest in manifest["files"].items():
                if hashlib.sha256(archive.read(prefix + name)).hexdigest() != digest:
                    raise RuntimeError(f"Studio wheel asset hash mismatch: {name}")


def models() -> None:
    """Check the supported CPU checkpoint and admission contracts."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    run(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/unit/qrl/test_studio_model_checkpoints.py",
        "tests/unit/qrl/test_studio_training_plan.py",
        "tests/unit/qrl/test_studio_admission.py",
        env=env,
    )


def browser() -> None:
    """Run the browser fixtures using a temporary Playwright installation."""
    run("npm", "ci", cwd=FRONTEND)
    run("npm", "run", "build", cwd=FRONTEND)
    if os.name != "nt":
        run("bash", "-n", "scripts/start_studio.sh")
    run(sys.executable, "tools/studio_launcher_check.py")
    with tempfile.TemporaryDirectory(prefix="qrl-studio-playwright-") as directory:
        prefix = Path(directory)
        run(
            "npm",
            "install",
            "--prefix",
            directory,
            "--no-save",
            "--ignore-scripts",
            "playwright@1.66.1",
        )
        module = prefix / "node_modules/playwright"
        run("node", str(module / "cli.js"), "install", "chromium")
        env = dict(os.environ, PLAYWRIGHT_MODULE=str(module))
        for tool, args in (
            ("tools.studio_browser_offline", ()),
            (
                "tools.studio_browser_soak",
                (
                    "--seconds",
                    "12",
                    "--interval",
                    "1",
                    "--tick-ms",
                    "500",
                    "--ticks-per-burst",
                    "1",
                ),
            ),
            ("tools.studio_browser_workflow", ("--output", str(prefix / "workflow"))),
            ("tools.studio_browser_accessibility", ()),
            ("tools.studio_browser_accessibility", ("--contrast-audit",)),
            ("tools.studio_browser_performance", ()),
        ):
            run(sys.executable, "-m", tool, *args, "--playwright-module", str(module), env=env)


def container() -> None:
    """Build and probe an isolated container using the installed Docker daemon."""
    tag = "qrl-studio-ci-" + uuid.uuid4().hex
    run("docker", "build", "--file", "deploy/studio/Dockerfile", "--tag", tag, ".")
    try:
        result = subprocess.run(
            [
                "docker",
                "run",
                "--detach",
                "--network",
                "none",
                "--env",
                "QRL_STUDIO_PORT=18080",
                "--env",
                "QRL_STUDIO_API_TOKEN=studio-ci-fixture-token-0123456789abcdef",
                "--env",
                "QRL_STUDIO_PUBLIC_ORIGIN=http://127.0.0.1:18080",
                tag,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        identifier = result.stdout.strip()
        try:
            run(
                "docker",
                "exec",
                identifier,
                "python",
                "tools/studio_launcher_check.py",
                "--probe-url",
                "http://127.0.0.1:18080",
            )
        finally:
            run("docker", "rm", "--force", identifier)
    finally:
        run("docker", "image", "rm", tag)


def rithmic() -> None:
    """Check installed broker bindings against offline protocol fixtures."""
    try:
        available = importlib.util.find_spec("async_rithmic") is not None
        available = available and importlib.util.find_spec("google.protobuf") is not None
        available = available and importlib.util.find_spec("ib_async") is not None
    except ModuleNotFoundError:
        available = False
    if not available:
        raise RuntimeError(
            "Broker checks require the broker-providers extra. "
            "Install it in the selected environment with "
            "uv sync --frozen --extra dev --extra broker-providers."
        )
    run(sys.executable, "-c", "import async_rithmic, google.protobuf")
    run(
        sys.executable,
        "-c",
        "import asyncio; loop=asyncio.new_event_loop(); "
        "asyncio.set_event_loop(loop); import ib_async; assert not ib_async.IB().isConnected(); "
        "loop.close(); asyncio.set_event_loop(None)",
    )
    run(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/unit/integrations/rithmic",
        "tests/unit/integrations/ibkr",
    )


def main() -> None:
    """Run one local Studio CI job."""
    jobs = {
        "frontend": frontend,
        "models": models,
        "browser": browser,
        "container": container,
        "rithmic": rithmic,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=jobs)
    jobs[parser.parse_args().job]()


if __name__ == "__main__":
    main()
