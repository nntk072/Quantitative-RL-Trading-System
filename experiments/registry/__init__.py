"""Result registry: a rebuildable DuckDB projection of canonical run publications."""

from .projection import RebuildReport, ensure_registry, open_registry, rebuild_registry
from .records import RegistryConflictError, RegistryIntegrityError, RegistryLayout

__all__ = [
    "RebuildReport",
    "RegistryConflictError",
    "RegistryIntegrityError",
    "RegistryLayout",
    "ensure_registry",
    "open_registry",
    "rebuild_registry",
]
