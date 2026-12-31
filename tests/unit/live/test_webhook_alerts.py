"""Webhook alert formatting, retry and dry-run contracts."""

import json
from typing import Any, Literal

import pytest

from live.operability.alerts import AlertEvent, AlertSeverity, WebhookAlertDispatcher


@pytest.mark.parametrize("provider", ["generic", "slack", "telegram"])
def test_dry_run_formats_provider_without_sending(
    provider: Literal["generic", "slack", "telegram"],
) -> None:
    event = AlertEvent("Risk", "Limit reached", AlertSeverity.CRITICAL, metadata={"limit": 5})
    dispatcher = WebhookAlertDispatcher(
        "https://example.invalid", provider=provider, telegram_chat_id="123", dry_run=True
    )
    assert dispatcher.send(event)
    payload = dispatcher.sent_payloads[0]
    if provider == "generic":
        assert payload["metadata"] == {"limit": 5}
        assert payload["severity"] == "critical"
    else:
        assert "CRITICAL" in payload["text"]
        assert "Limit reached" in payload["text"]
    if provider == "telegram":
        assert payload["chat_id"] == "123"


def test_retries_failed_delivery_and_records_only_success() -> None:
    attempts: list[int | Exception] = [OSError("offline"), 503, 204]
    responses = iter(attempts)
    bodies = []

    def send(url: str, body: bytes, timeout: float) -> int:
        bodies.append(json.loads(body))
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    dispatcher = WebhookAlertDispatcher("https://example.invalid", sender=send, max_retries=2)
    assert dispatcher.send(AlertEvent("Risk", "Limit reached", AlertSeverity.WARNING))
    assert len(bodies) == 3
    assert dispatcher.sent_payloads == [bodies[-1]]


def test_exhausted_retries_do_not_record_delivery() -> None:
    dispatcher = WebhookAlertDispatcher(
        "https://example.invalid", sender=lambda *_: 500, max_retries=0
    )
    assert not dispatcher.send(AlertEvent("Risk", "Limit reached", AlertSeverity.INFO))
    assert dispatcher.sent_payloads == []


@pytest.mark.parametrize(
    "kwargs",
    [{"webhook_url": ""}, {"max_retries": -1}, {"timeout_seconds": 0}, {"provider": "telegram"}],
)
def test_invalid_dispatcher_configuration_is_rejected(kwargs: dict[str, Any]) -> None:
    config = {"webhook_url": "https://example.invalid", **kwargs}
    with pytest.raises(ValueError):
        WebhookAlertDispatcher(**config)


def test_default_sender_posts_json_with_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from live.operability.alerts import _default_post_json

    class Response:
        status = 202

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def open_request(request, *, timeout):
        assert request.get_method() == "POST"
        assert request.data == b'{"message":"risk"}'
        assert request.get_header("Content-type") == "application/json"
        assert timeout == 3
        return Response()

    monkeypatch.setattr("live.operability.alerts.urllib.request.urlopen", open_request)
    assert _default_post_json("https://example.invalid", b'{"message":"risk"}', 3) == 202


def test_drift_reference_validation_and_constant_distribution() -> None:
    from live.operability.drift import DriftMonitor, population_stability_index

    with pytest.raises(ValueError, match="bins"):
        population_stability_index([1], [1], bins=1)
    with pytest.raises(ValueError, match="non-empty"):
        population_stability_index([], [1])
    assert population_stability_index([1, 1], [2, 2]) == 0
    with pytest.raises(ValueError, match="baseline_returns"):
        DriftMonitor(baseline_returns=[])
    with pytest.raises(ValueError, match="window"):
        DriftMonitor(baseline_returns=[1], window=4)
    with pytest.raises(ValueError, match="baseline_slippage_std"):
        DriftMonitor(baseline_returns=[1], baseline_slippage_std=0)


def test_fill_validation_rejects_conflicting_broker_identity() -> None:
    from dataclasses import replace

    from live.contract.orders import OrderError, OrderRecord, OrderState
    from live.contract.value_objects import BrokerScope, Execution, OrderIntent, OrderKind, Side

    scope = BrokerScope("venue", "account")
    intent = OrderIntent("client", "MES", Side.BUY, OrderKind.LIMIT, 2, 100, 10, scope=scope)
    order = OrderRecord(intent, OrderState.ACKED, broker_order_id="broker")
    fill = Execution(
        "exec", "broker", "client", Side.BUY, 1, 100, 10, 11, 1, scope=scope, symbol="MES"
    )
    order.validate_execution(fill)
    for invalid, message in [
        (replace(fill, scope=BrokerScope("venue", "other")), "account or venue"),
        (replace(fill, symbol="OTHER"), "instrument"),
        (replace(fill, client_order_id="other"), "client order"),
        (replace(fill, broker_order_id="other"), "broker order"),
        (replace(fill, side=Side.SELL), "side"),
        (replace(fill, lots=0), "quantity"),
        (replace(fill, price_ticks=1.5), "integer"),  # type: ignore[arg-type]
        (replace(fill, sequence=-1), "timestamps"),
    ]:
        with pytest.raises(OrderError, match=message):
            order.validate_execution(invalid)
