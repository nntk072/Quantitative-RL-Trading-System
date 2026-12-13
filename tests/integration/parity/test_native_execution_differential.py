"""Differential tests for the native execution core (NATIVE-EXECUTION).

The committed fixture ``tests/fixtures/parity/native/execution/execution_differential_v1.json`` holds every
tape of ``differential_cases.py`` with the ledger the Python oracle produces for it. This module
requires the committed file to equal a fresh oracle run, and the Rust test
``native/execution/tests/differential.rs`` requires the native engine to reproduce the same
ledger. Set ``QRL_REGENERATE_NATIVE_EXECUTION_FIXTURE=1`` to rewrite the fixture after an
intentional change to the reference; the regeneration must be reviewed like any contract change.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.integration.parity.differential_cases import build_cases, build_document
from tests.unit.native_execution.reference_oracle import ReferenceExecution, _ticks, run_reference

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "execution"
    / "execution_differential_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_EXECUTION_FIXTURE"


def _case(name: str) -> dict[str, Any]:
    for case in build_cases():
        if case["name"] == name:
            return case
    raise KeyError(name)


def _render(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def test_committed_fixture_equals_reference_ledger() -> None:
    rendered = _render(build_document())
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(rendered, encoding="utf-8")
    assert FIXTURE.read_text(encoding="utf-8") == rendered


def test_stop_gap_through_matches_hand_calculation() -> None:
    # Entry: recorded spread 6 ticks, so the buy fills at ask 80100 + 6 = 80106 for 2 lots.
    # Stop 79800 gaps through: the bar opens at 79700, so the trigger is 79700 and the sell fills
    # at 79700 - 1 tick of protective slippage = 79699.
    # Gross: (79699 - 80106) * 2 lots * 2500 money units = -2035000 units. Fee on the stop fill: 2 lots * 5000 = 10000 units.
    ledger = run_reference(_case("bar_reference_long_stop_gap_and_recorded_spread"))
    stop = next(entry for entry in ledger if entry["reason"] == "stop_loss")
    assert stop["price_ticks"] == 79699
    assert stop["realized_gross_cents"] == -2_035_000
    assert stop["fee_cents"] == 10_000


def test_ambiguous_bound_matches_hand_calculation() -> None:
    # Entry buy 2 at ask 80002. The bar (low 79800, high 80400) touches stop 79900 and target 80300.
    # Stop-first: 2 lots at 79899 gives (79899 - 80002) * 2 * 2500 = -515000 units.
    # Target-first: 1 lot at 80299 gives 297 * 2500 = 742500, and 1 lot at 79899 gives -257500; sum 485000.
    # Bound = 485000 - (-515000) = 1000000.
    ledger = run_reference(_case("conservative_interval_ambiguous_bar_books_stop_with_bound"))
    stop = next(entry for entry in ledger if entry["reason"] == "stop_loss")
    assert stop["ambiguous"] is True
    assert stop["realized_gross_cents"] == -515_000
    assert stop["alt_realized_delta_cents"] == 1_000_000


def test_reference_mode_books_the_same_fill_without_flag() -> None:
    bar_ledger = run_reference(_case("bar_reference_ambiguous_bar_silent_stop_first"))
    interval_ledger = run_reference(
        _case("conservative_interval_ambiguous_bar_books_stop_with_bound")
    )
    assert len(bar_ledger) == len(interval_ledger)
    for silent, flagged in zip(bar_ledger, interval_ledger, strict=True):
        differing = {key for key in silent if silent[key] != flagged[key]}
        assert differing <= {"ambiguous", "alt_realized_delta_cents"}
    stop = next(entry for entry in bar_ledger if entry["reason"] == "stop_loss")
    assert stop["ambiguous"] is False
    assert stop["alt_realized_delta_cents"] is None


def test_off_grid_price_is_refused_not_rounded() -> None:
    with pytest.raises(ValueError):
        _ticks(80000.1)


def test_quote_mode_refuses_bars_and_bar_mode_refuses_quotes() -> None:
    quote_case = _case("quote_replay_observed_quotes_expiry_and_equal_timestamps")
    bar_step = _case("bar_reference_short_two_targets_then_terminal")["steps"][0]
    with pytest.raises(ValueError):
        ReferenceExecution(quote_case["config"]).process(bar_step)
    bar_case = _case("bar_reference_short_two_targets_then_terminal")
    with pytest.raises(ValueError):
        ReferenceExecution(bar_case["config"]).process(quote_case["steps"][0])


def test_every_case_ends_flat_with_no_pending_entry() -> None:
    for case in build_cases():
        oracle = ReferenceExecution(case["config"])
        for step in case["steps"]:
            if step["kind"] == "submit":
                oracle.submit(step)
            else:
                oracle.process(step)
        oracle.finish()
        assert oracle.lots == 0, case["name"]
        assert oracle.pending is None, case["name"]
