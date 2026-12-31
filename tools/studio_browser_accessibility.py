"""Run Studio keyboard and theme checks with a local Playwright installation."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from tools.studio_browser_fixture import studio_browser_fixture


def main() -> None:
    """Run the browser checks against disposable Studio state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node")
    parser.add_argument("--playwright-module", default="playwright")
    parser.add_argument(
        "--contrast-audit", action="store_true", help="inspect visible text across workspace tabs"
    )
    parser.add_argument("--bundle", type=Path, help="serve an isolated production bundle")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with studio_browser_fixture(bundle=args.bundle) as url:
        subprocess.run(
            [
                args.node,
                str(
                    root
                    / "qrl/studio/frontend/tests/browser"
                    / ("contrast-audit.cjs" if args.contrast_audit else "accessibility.cjs")
                ),
            ],
            env={**os.environ, "STUDIO_URL": url, "PLAYWRIGHT_MODULE": args.playwright_module},
            check=True,
            timeout=90,
        )


if __name__ == "__main__":
    main()
