"""Check draft recovery after browser connectivity loss in an isolated Studio."""

from __future__ import annotations

import argparse
import os
import subprocess
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

from tools.studio_browser_fixture import studio_browser_fixture

if TYPE_CHECKING:
    from qrl.studio import StudioState


def configure(root: Path, state: StudioState) -> None:
    """Populate the isolated workspace with scrollable files and paper trade records.

    Args:
        root: Temporary workspace receiving fixture files and study definitions.
        state: Studio fixture whose paper session receives synthetic trades.
    """
    from qrl.studio.replay import TradeRecord

    state.paper_session.trades.extend(
        TradeRecord(
            trade_id=index + 1,
            mode="manual",
            side="long",
            entry_idx=index,
            exit_idx=index + 1,
            entry_time=index + 1,
            exit_time=index + 2,
            entry_price=100,
            exit_price=101,
            stop_price=99,
            target_price=102,
            qty=1,
            pnl_usd=1,
            r_multiple=1,
            exit_reason="fixture",
        )
        for index in range(180)
    )
    listing = root / "fixture-listing"
    listing.mkdir()
    other = root / "fixture-other"
    other.mkdir()
    (other / "other.txt").write_text("fixture")
    for index in range(180):
        (listing / f"item-{index:03d}.txt").write_text("fixture")
    studies = root / "config/studies"
    (studies / "profiles").mkdir(parents=True)
    (studies / "default.yaml").write_text(
        "profile_dir: profiles\nmodules:\n  fixture: {enabled: true}\n"
    )
    (studies / "profiles/fixture.yaml").write_text(
        "module_id: fixture\nstudies:\n  - id: fixture.study\n    type: empirical\n    question: Fixture\n"
    )


def main() -> None:
    """Run the offline browser contract without contacting external services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--playwright-module", default="playwright")
    args = parser.parse_args()
    bundle_context: AbstractContextManager[object] = nullcontext()
    if args.bundle:
        from qrl.studio import server
        from qrl.studio.bundle import verify_bundle

        bundle = args.bundle.resolve()
        verify_bundle(bundle)
        bundle_context = patch.object(server, "_STATIC_DIST_DIR", bundle)
    script = Path(__file__).resolve().parents[1] / "qrl/studio/frontend/tests/browser/offline.cjs"
    with bundle_context, studio_browser_fixture(configure) as url:
        subprocess.run(
            [args.node, str(script)],
            env={**os.environ, "STUDIO_URL": url, "PLAYWRIGHT_MODULE": args.playwright_module},
            check=True,
            timeout=90,
        )


if __name__ == "__main__":
    main()
