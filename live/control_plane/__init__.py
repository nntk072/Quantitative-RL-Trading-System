"""Central control store for live runs (PRODUCTION-CONTROL-PLANE).

PostgreSQL holds run, attempt, intent, fill and control state. Immutable artifacts stay with their
manifest identity; the database stores references. Writers take a fenced lease, external events go
through an idempotent outbox, and migrations are numbered SQL files with checksums.
"""

from __future__ import annotations

__all__: list[str] = []
