"""Run the Studio browser workflow against a disposable workspace."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from tools.studio_browser_fixture import studio_browser_fixture


def configure(root: Path, _state: object) -> None:
    """Create the synthetic files used by the workspace workflow."""
    (root / "data").mkdir()
    (root / "data/bars.csv").write_text("time,close\n1,2\n2,3\n", encoding="utf-8")
    (root / "logs/studio/notes").mkdir(parents=True)
    (root / "logs/studio/notes/example.md").write_text("Example note\n", encoding="utf-8")
    (root / "qrl/studio").mkdir(parents=True)
    (root / "qrl/studio/example.py").write_text("def example():\n    return 1\n", encoding="utf-8")


def main() -> None:
    """Run the workflow and retain its browser artifacts in the requested directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--playwright-module", default="playwright")
    parser.add_argument(
        "--engine",
        choices=("chromium", "firefox", "webkit"),
        help="Run the portable browser compatibility checks for this engine",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    script_name = "compatibility.cjs" if args.engine else "workflow.cjs"
    script = Path(__file__).resolve().parents[1] / "qrl/studio/frontend/tests/browser" / script_name
    with studio_browser_fixture(configure, bundle=args.bundle) as url:
        subprocess.run(
            [args.node, str(script)],
            env={
                **os.environ,
                "STUDIO_URL": url,
                "STUDIO_OUTPUT": str(output),
                "PLAYWRIGHT_MODULE": args.playwright_module,
                "STUDIO_BROWSER_ENGINE": args.engine or "chromium",
            },
            check=True,
            timeout=300,
        )


if __name__ == "__main__":
    main()
