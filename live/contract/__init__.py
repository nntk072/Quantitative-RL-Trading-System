"""Broker-neutral live execution contract (LIVE-CONTRACT).

The contract has four parts: the message types (``types``), the order state machine (``orders``),
the pre-send risk gate (``risk_gate``) and the runtime that owns account state (``runtime``).
Broker I/O is behind the ``BrokerAdapter`` protocol (``broker``); the mock adapter (``mock_broker``)
is for paper and mock operation only. ``reconcile`` treats the broker as the source of truth.
"""

from __future__ import annotations

__all__: list[str] = []
