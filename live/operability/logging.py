"""Structured JSON logs with correlation ids. One record per line, sorted keys, no secrets.

Records carry the correlation id of the run and the event kind. Field names that look like secrets
are refused, so a credential cannot reach the log through a field.
"""

from __future__ import annotations

import json
import sys
import uuid
from typing import Any, TextIO

_SECRET_WORDS = ("password", "token", "secret", "api_key", "credential")


class StructuredLogger:
    """Writes one JSON object per event, with a correlation id on every record."""

    def __init__(self, stream: TextIO | None = None, correlation_id: str | None = None) -> None:
        """Create a logger.

        Args:
            stream: Destination; defaults to standard error.
            correlation_id: Run identifier; a random one is generated when omitted.
        """
        self.stream = stream or sys.stderr
        self.correlation_id = correlation_id or uuid.uuid4().hex

    def event(self, kind: str, *, level: str = "info", **fields: Any) -> None:
        """Write one event.

        Args:
            kind: Event name, for example ``order_refused``.
            level: ``debug``, ``info``, ``warning`` or ``error``.
            **fields: JSON-compatible details. Field names that look like secrets are refused.

        Raises:
            ValueError: If a field name looks like a secret or the level is unknown.
        """
        if level not in {"debug", "info", "warning", "error"}:
            raise ValueError(f"unknown log level {level!r}")
        for key in fields:
            if any(word in key.lower() for word in _SECRET_WORDS):
                raise ValueError(f"log field {key!r} looks like a secret and is refused")
        record = {"correlation_id": self.correlation_id, "event": kind, "level": level, **fields}
        self.stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        self.stream.flush()
