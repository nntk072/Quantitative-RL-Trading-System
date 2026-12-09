"""Binding tests for the native execution engine (NATIVE-EXECUTION).

Every committed differential tape is replayed through ``qrl_native.ExecutionEngine`` and its ledger
must equal the fixture entry by entry. The fixture is the Python oracle's output, so this test ties
the binding to the same expected ledger the Rust differential test checks.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

qrl_native = pytest.importorskip("qrl_native")

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "execution"
    / "execution_differential_v1.json"
)


def _fixture_cases() -> list[dict[str, Any]]:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return list(document["cases"])


def _replay(case: dict[str, Any]) -> list[dict[str, Any]]:
    engine = qrl_native.ExecutionEngine(case["config"])
    for step in case["steps"]:
        kind = step["kind"]
        if kind == "bar":
            engine.process_bar(
                step["time_ns"],
                step["seq"],
                step["close_time_ns"],
                step["open"],
                step["high"],
                step["low"],
                step["close"],
                step["spread_ticks"],
            )
        elif kind == "quote":
            engine.process_quote(step["time_ns"], step["seq"], step["bid"], step["ask"])
        elif kind == "submit":
            protection = step["protection"]
            engine.submit(
                step["side"],
                step["lots"],
                step["time_ns"],
                step["seq"],
                step["expires_at_ns"],
                protection["stop_ticks"],
                [(target["ticks"], target["lots"]) for target in protection["targets"]],
                protection["forced_exit_at_ns"],
            )
        else:
            raise AssertionError(f"unknown step kind {kind!r}")
    engine.finish()
    return list(engine.ledger())


@pytest.mark.parametrize("case", _fixture_cases(), ids=lambda case: case["name"])
def test_binding_reproduces_every_fixture_ledger_entry(case: dict[str, Any]) -> None:
    assert _replay(case) == case["expected_ledger"]


def test_binding_reports_the_fixture_semantics_version() -> None:
    assert qrl_native.execution_semantics_version() == "native-execution.v1"
    assert _fixture_cases()[0]["config"]["mode"] in {
        "bar_reference",
        "quote_replay",
        "conservative_interval",
    }


def test_missing_config_key_is_refused_not_defaulted() -> None:
    config = copy.deepcopy(_fixture_cases()[0]["config"])
    del config["market_slippage_ticks"]
    with pytest.raises(ValueError, match="market_slippage_ticks"):
        qrl_native.ExecutionEngine(config)


def test_unknown_mode_and_terminal_policy_are_refused() -> None:
    config = copy.deepcopy(_fixture_cases()[0]["config"])
    config["mode"] = "tick_book"
    with pytest.raises(ValueError, match="unknown mode"):
        qrl_native.ExecutionEngine(config)
    config = copy.deepcopy(_fixture_cases()[0]["config"])
    config["terminal"] = "close_at_random"
    with pytest.raises(ValueError, match="terminal"):
        qrl_native.ExecutionEngine(config)


def test_clock_regression_is_refused_and_leaves_the_engine_usable() -> None:
    case = next(c for c in _fixture_cases() if c["config"]["mode"] == "bar_reference")
    engine = qrl_native.ExecutionEngine(case["config"])
    first = case["steps"][0]
    engine.process_bar(
        first["time_ns"],
        first["seq"],
        first["close_time_ns"],
        first["open"],
        first["high"],
        first["low"],
        first["close"],
        first["spread_ticks"],
    )
    with pytest.raises(ValueError, match="not after"):
        engine.process_bar(
            first["time_ns"],
            first["seq"],
            first["close_time_ns"],
            first["open"],
            first["high"],
            first["low"],
            first["close"],
            first["spread_ticks"],
        )
    engine.finish()
    assert engine.is_finished()


def test_quote_is_refused_by_a_bar_engine() -> None:
    bar_case = next(c for c in _fixture_cases() if c["config"]["mode"] == "bar_reference")
    engine = qrl_native.ExecutionEngine(bar_case["config"])
    with pytest.raises(ValueError, match="not accepted"):
        engine.process_quote(0, 1, 100, 102)


def test_manifest_json_is_canonical_and_names_the_semantics() -> None:
    case = _fixture_cases()[0]
    engine = qrl_native.ExecutionEngine(case["config"])
    text = engine.manifest_json()
    manifest = json.loads(text)
    assert list(manifest) == sorted(manifest)
    assert manifest["semantics_version"] == qrl_native.execution_semantics_version()
    assert manifest["market_slippage_ticks"] == case["config"]["market_slippage_ticks"]
    assert " " not in text


def test_decision_clock_binding_admits_close_decisions_and_refuses_early_ones() -> None:
    minute = 60_000_000_000
    open_ns, close_ns = 0, minute
    qrl_native.check_decision_clock(open_ns, close_ns, close_ns, close_ns, 2, close_ns, 3)
    with pytest.raises(ValueError, match="before the feature row is available"):
        qrl_native.check_decision_clock(open_ns, close_ns, close_ns, close_ns - 1, 2, close_ns, 3)
    with pytest.raises(ValueError, match="strictly after"):
        qrl_native.check_decision_clock(open_ns, close_ns, close_ns, close_ns, 3, close_ns, 3)
    with pytest.raises(ValueError, match="before its bar closes"):
        qrl_native.check_decision_clock(open_ns, close_ns, open_ns, close_ns, 2, close_ns, 3)
