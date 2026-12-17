"""Load declarative Slurm cluster and partition topology profiles."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CLUSTERS_CONFIG = (
    Path(__file__).resolve().parents[2] / "config" / "compute" / "clusters.yaml"
)


def load_cluster_registry(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the registered compute cluster topology YAML.

    Args:
        config_path: Optional path to a cluster registry YAML file; defaults to
            ``config/compute/clusters.yaml``.

    Returns:
        Normalized ``clusters`` mapping keyed by cluster name.

    Raises:
        ValueError: If the YAML root is not a mapping or omits a valid ``clusters`` mapping.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CLUSTERS_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"cluster registry root must be a mapping: {path}")
    clusters = raw.get("clusters")
    if not isinstance(clusters, Mapping) or not clusters:
        raise ValueError(f"cluster registry must declare non-empty clusters mapping: {path}")
    return {str(name): dict(spec) for name, spec in clusters.items() if isinstance(spec, Mapping)}


def partition_profile(
    partition: str,
    *,
    cluster: str = "triton",
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return the declared partition profile for a cluster and partition name.

    Args:
        partition: Slurm partition name to look up.
        cluster: Registered cluster name in ``config/compute/clusters.yaml``.
        config_path: Optional override path to the cluster registry YAML file.

    Returns:
        Partition metadata mapping (including ``arch``, ``venv``, and ``accelerator``).

    Raises:
        KeyError: If ``cluster`` or ``partition`` is missing from the registry.
        ValueError: If the partition entry is missing or malformed.
    """
    registry = load_cluster_registry(config_path)
    if cluster not in registry:
        raise KeyError(f"unknown cluster: {cluster}")
    partitions = registry[cluster].get("partitions")
    if not isinstance(partitions, Mapping) or partition not in partitions:
        raise KeyError(f"unknown partition {partition!r} for cluster {cluster!r}")
    entry = partitions[partition]
    if not isinstance(entry, Mapping):
        raise ValueError(f"partition {partition!r} must be a mapping")
    return dict(entry)


__all__ = ["DEFAULT_CLUSTERS_CONFIG", "load_cluster_registry", "partition_profile"]
