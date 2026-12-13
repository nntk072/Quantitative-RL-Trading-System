"""Adapter output fed through the PyO3 ExecutionEngine equals the same events fed directly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from market_data.execution_sources import NativeBar, _TapeSource, feed_source_into_engine

qrl_native = pytest.importorskip("qrl_native")
FIXTURE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity" / "native" / "execution"
)


def _case() -> dict[str, Any]:
    doc = json.loads((FIXTURE / "execution_differential_v1.json").read_text(encoding="utf-8"))
    case: dict[str, Any] = doc["cases"][0]
    return case


def _bars() -> list[NativeBar]:
    return [
        NativeBar(
            time_ns=index * 60_000_000_000,
            seq=0,
            close_time_ns=(index + 1) * 60_000_000_000,
            open=1000 + index,
            high=1005 + index,
            low=995 + index,
            close=1001 + index,
        )
        for index in range(12)
    ]


def test_source_fed_engine_produces_the_ledger_of_a_direct_feed() -> None:
    case = _case()
    direct = qrl_native.ExecutionEngine(case["config"])
    for bar in _bars():
        direct.process_bar(
            bar.time_ns, bar.seq, bar.close_time_ns, bar.open, bar.high, bar.low, bar.close, None
        )
    direct.finish()

    fed = qrl_native.ExecutionEngine(case["config"])
    count = feed_source_into_engine(fed, _TapeSource(_bars()))
    fed.finish()

    assert count == len(_bars())
    assert fed.ledger() == direct.ledger()
    assert fed.cash_cents() == direct.cash_cents()
