"""Structured webhook alert dispatcher for live incidents (Slack, Telegram, generic JSON)."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal


class AlertSeverity(StrEnum):
    """Severity level attached to an operational alert."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class AlertEvent:
    """Structured alert message dispatched on risk, drift, or connectivity events."""

    title: str
    message: str
    severity: AlertSeverity
    source: str = "live_runtime"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )


def _format_payload(
    event: AlertEvent,
    provider: Literal["generic", "slack", "telegram"],
    *,
    chat_id: str | None = None,
) -> dict[str, Any]:
    """Render an alert event into a provider-specific JSON payload.

    Args:
        event: Alert event to format.
        provider: Target webhook format.
        chat_id: Telegram chat identifier (used only when ``provider == "telegram"``).

    Returns:
        JSON-serializable dictionary payload.
    """
    prefix = f"[{event.severity.value.upper()}] {event.title}"
    if provider == "slack":
        return {"text": f"*{prefix}*\n{event.message}\n(source: `{event.source}`)"}
    if provider == "telegram":
        return {
            "chat_id": chat_id or "",
            "text": f"{prefix}\n{event.message}\nsource={event.source}",
        }
    return {
        "severity": event.severity.value,
        "title": event.title,
        "message": event.message,
        "source": event.source,
        "metadata": dict(event.metadata),
        "created_at_utc": event.created_at_utc,
    }


def _default_post_json(url: str, body: bytes, timeout_seconds: float) -> int:
    """Send a JSON HTTP POST request using stdlib ``urllib.request``.

    Args:
        url: Destination webhook URL.
        body: UTF-8 encoded JSON bytes.
        timeout_seconds: Request timeout in seconds.

    Returns:
        HTTP status code returned by the endpoint.
    """
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return int(response.status)


class WebhookAlertDispatcher:
    """Dispatch structured alerts to a webhook endpoint with bounded retries and dry-run mode."""

    def __init__(
        self,
        webhook_url: str,
        *,
        provider: Literal["generic", "slack", "telegram"] = "generic",
        telegram_chat_id: str | None = None,
        max_retries: int = 2,
        timeout_seconds: float = 5.0,
        dry_run: bool = False,
        sender: Callable[[str, bytes, float], int] | None = None,
    ) -> None:
        """Initialize the dispatcher without logging or exposing ``webhook_url``.

        Args:
            webhook_url: Destination HTTP(S) webhook URL.
            provider: Payload format (``generic``, ``slack``, or ``telegram``).
            telegram_chat_id: Chat ID required when ``provider == "telegram"``.
            max_retries: Maximum retry attempts after a failed send.
            timeout_seconds: Per-attempt request timeout in seconds.
            dry_run: When ``True``, format payloads without sending over the network.
            sender: Optional injectable HTTP POST callable returning status code.

        Raises:
            ValueError: If arguments are malformed.
        """
        if not webhook_url.strip():
            raise ValueError("webhook_url must be non-empty")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if provider == "telegram" and not (telegram_chat_id or "").strip():
            raise ValueError("telegram_chat_id is required for telegram provider")

        self._webhook_url = webhook_url
        self._provider = provider
        self._telegram_chat_id = telegram_chat_id
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._dry_run = dry_run
        self._sender = sender or _default_post_json
        self.sent_payloads: list[dict[str, Any]] = []

    def send(self, event: AlertEvent) -> bool:
        """Format and deliver one alert event.

        Args:
            event: Structured alert event.

        Returns:
            ``True`` if delivered (or accepted in dry-run mode), else ``False``.
        """
        payload = _format_payload(event, self._provider, chat_id=self._telegram_chat_id)
        if self._dry_run:
            self.sent_payloads.append(payload)
            return True

        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        for _attempt in range(self._max_retries + 1):
            try:
                status = self._sender(self._webhook_url, encoded, self._timeout_seconds)
                if 200 <= status < 300:
                    self.sent_payloads.append(payload)
                    return True
            except Exception:
                continue
        return False
