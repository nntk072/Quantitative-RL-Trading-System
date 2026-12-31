"""Run an isolated Studio browser soak with a locally installed Playwright."""

from __future__ import annotations

import argparse
import os
import subprocess
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from unittest.mock import patch

from tools.studio_browser_fixture import studio_browser_fixture


def main() -> None:
    """Start a synthetic Studio workspace and exercise the browser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--interval", type=int, default=60, help="Seconds between lifecycle cycles")
    parser.add_argument(
        "--tick-ms", type=int, default=50, help="Synthetic feed interval in milliseconds"
    )
    parser.add_argument("--ticks-per-burst", type=int, default=10)
    parser.add_argument("--bundle", type=Path, help="Verify and serve an isolated build directory")
    parser.add_argument("--node", default="node")
    parser.add_argument("--playwright-module", default="playwright")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 86400 or not 1 <= args.interval <= 3600:
        parser.error("seconds must be 1..86400 and interval 1..3600")
    if not 50 <= args.tick_ms <= 10000 or not 1 <= args.ticks_per_burst <= 100:
        parser.error("tick-ms must be 50..10000 and ticks-per-burst 1..100")

    root = Path(__file__).resolve().parents[1]
    bundle_context: AbstractContextManager[object] = nullcontext()
    if args.bundle:
        from qrl.studio import server
        from qrl.studio.bundle import verify_bundle

        bundle = args.bundle.resolve()
        verify_bundle(bundle)
        bundle_context = patch.object(server, "_STATIC_DIST_DIR", bundle)
    with bundle_context, studio_browser_fixture() as url:
        env = {
            **os.environ,
            "STUDIO_URL": url,
            "SOAK_SECONDS": str(args.seconds),
            "SOAK_INTERVAL": str(args.interval),
            "SOAK_TICK_MS": str(args.tick_ms),
            "SOAK_TICKS_PER_BURST": str(args.ticks_per_burst),
            "PLAYWRIGHT_MODULE": args.playwright_module,
        }
        subprocess.run(
            [args.node, str(root / "qrl/studio/frontend/tests/browser/soak.cjs")],
            env=env,
            check=True,
            timeout=args.seconds + 90,
        )


if __name__ == "__main__":
    main()
