"""Coordinate DuckDB connection modes within the Studio process."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any

import duckdb

_CONNECTION_LOCK = RLock()


@contextmanager
def studio_connection(path: Path, *, read_only: bool = False) -> Iterator[Any]:
    """Avoid simultaneous DuckDB connections with incompatible access modes.

    Args:
        path: Path to the input or output artifact.
        read_only: Whether the database connection must be read-only.

    Yields:
        A connection held for the duration of the context.
    """
    with _CONNECTION_LOCK, duckdb.connect(str(path), read_only=read_only) as connection:
        yield connection
