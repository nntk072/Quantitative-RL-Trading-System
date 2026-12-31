"""Measure Studio interactions and streaming charts in a disposable browser fixture."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from tools.studio_browser_fixture import studio_browser_fixture


def main() -> None:
    """Run the local browser performance probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--playwright-module", default="playwright")
    args = parser.parse_args()
    script = (
        Path(__file__).resolve().parents[1] / "qrl/studio/frontend/tests/browser/performance.cjs"
    )
    with studio_browser_fixture(bundle=args.bundle) as url:
        subprocess.run(
            [args.node, str(script)],
            env={**os.environ, "STUDIO_URL": url, "PLAYWRIGHT_MODULE": args.playwright_module},
            check=True,
            timeout=180,
        )


if __name__ == "__main__":
    main()
