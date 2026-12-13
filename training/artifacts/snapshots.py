"""Training compatibility export for shared resolved-config snapshots."""

from pathlib import Path
from typing import Any

from artifacts.config_snapshot import write_config_snapshot


def write_run_config_snapshot(run_dir: str | Path, config: Any) -> Path:
    """Write the run configuration snapshot through the shared snapshot writer.

    Args:
        run_dir: Run directory that receives the snapshot.
        config: Configuration to snapshot.

    Returns:
        Path of the written snapshot.
    """
    return write_config_snapshot(run_dir, config)


__all__ = ["write_run_config_snapshot"]
