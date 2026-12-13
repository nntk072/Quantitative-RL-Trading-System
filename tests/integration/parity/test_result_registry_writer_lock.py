"""The registry writer lock is exclusive across real processes, as the DATA-QUERY read model's is."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from experiments.registry.records import RegistryLayout
from tests.integration.parity import result_registry_support as support

_HOLDER = (
    "import sys\n"
    "from pathlib import Path\n"
    "from market_data.dataset_sql import writer_lock\n"
    "with writer_lock(Path(sys.argv[1])):\n"
    "    print('ready', flush=True)\n"
    "    sys.stdin.readline()\n"
)

_CONTENDER = (
    "import sys\n"
    "from pathlib import Path\n"
    "from artifacts.blobs import BlobStore\n"
    "from experiments.registry.projection import rebuild_registry\n"
    "from experiments.registry.records import RegistryLayout\n"
    "from market_data.dataset_sql import ReadModelBusyError\n"
    "layout = RegistryLayout(Path(sys.argv[1]))\n"
    "try:\n"
    "    rebuild_registry(layout, BlobStore(layout.blobs))\n"
    "    print('acquired', flush=True)\n"
    "except ReadModelBusyError:\n"
    "    print('busy', flush=True)\n"
)


def _run_contender(root: Path) -> str:
    """Run one contending rebuild in a separate interpreter and return its verdict.

    Args:
        root: Registry root directory.

    Returns:
        ``busy`` or ``acquired``.
    """
    result = subprocess.run(
        [sys.executable, "-c", _CONTENDER, str(root)],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    return result.stdout.strip()


def test_a_rebuild_in_a_second_process_is_refused_until_the_holder_releases(
    tmp_path: Path,
) -> None:
    """Two real processes contend for the registry lock; the lock is released on exit."""
    layout = RegistryLayout(tmp_path / "registry")
    support.publish_study(layout, tmp_path / "work")
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(layout.database)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None and holder.stdin is not None
    try:
        assert holder.stdout.readline().strip() == "ready"
        assert _run_contender(layout.root) == "busy"
        holder.stdin.write("release\n")
        holder.stdin.close()
        assert holder.wait(timeout=60) == 0
        assert _run_contender(layout.root) == "acquired"
    finally:
        if holder.poll() is None:
            holder.stdin.close()
            holder.wait(timeout=60)
