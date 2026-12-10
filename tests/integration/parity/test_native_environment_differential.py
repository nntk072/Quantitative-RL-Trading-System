"""Environment differential fixture (NATIVE-ENVIRONMENT).

The committed fixture holds, for every case, the inputs and the Python reference records and
ledger. The Rust test ``native/environment/tests/differential.rs`` replays the inputs natively and
must reproduce them. Set ``QRL_REGENERATE_NATIVE_ENVIRONMENT_FIXTURE=1`` to rewrite the fixture
after an intentional semantics change; regeneration must be reviewed like any other golden update.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.unit.native_environment.env_differential_cases import build_document

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "environment"
    / "environment_differential_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_ENVIRONMENT_FIXTURE"


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


def test_committed_fixture_equals_fresh_reference_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def _records(name: str) -> list[dict[str, Any]]:
    for case in build_document()["cases"]:
        if case["name"] == name:
            records: list[dict[str, Any]] = case["expected"]["records"]
            return records
    raise KeyError(name)


def _ledger_reasons() -> set[str]:
    reasons: set[str] = set()
    for case in build_document()["cases"]:
        reasons.update(entry["reason"] for entry in case["expected"]["expected_ledger"])
    return reasons


@pytest.mark.parametrize(
    "reason",
    [
        "entry_fill",
        "stop_loss",
        "take_profit",
        "terminal_close",
        "lot_constraint",
        "protection_side",
    ],
)
def test_fixture_covers_execution_paths(reason: str) -> None:
    assert reason in _ledger_reasons()


def test_fixture_holds_an_entry_decided_while_open() -> None:
    # Production submits and cancels such an entry with no fill; the kernel holds the bar, so nothing is refused.
    assert all(r["status"] != "refused" for r in _records("refused_entry_while_open"))


def test_fixture_covers_refusals_and_truncation() -> None:
    refused = [
        r["reason"] for r in _records("refused_after_truncation") if r["status"] == "refused"
    ]
    assert refused == ["episode truncated at the last bar; reset first"] * 2
    tail = [r for r in _records("refused_after_truncation")]
    assert [r["status"] for r in tail] == ["ok"] * 5 + ["refused", "refused"]
    assert tail[4]["truncated"] is True


def test_fixture_flags_the_ambiguous_bar() -> None:
    ledger = next(
        case["expected"]["expected_ledger"]
        for case in build_document()["cases"]
        if case["name"] == "conservative_interval_ambiguous"
    )
    assert any(entry["ambiguous"] for entry in ledger)


def test_hold_only_case_has_flat_account_and_zero_reward() -> None:
    records = _records("hold_only")
    assert all(r["reward"] == 0.0 for r in records if r["status"] == "ok")
    assert all(r["equity_cents"] == 1_000_000_000 for r in records if r["status"] == "ok")
    first = records[0]["observation"]["account"]
    assert first == [0.0] * 6


def _breach_reasons(name: str) -> set[str]:
    return {r["breach"] for r in _records(name) if r["status"] == "ok" and r["breach"]}


def test_fixture_covers_the_daily_loss_guardrail_and_the_daily_band() -> None:
    """Items 2 and 3: the daily-loss breach, and the DSR daily soft band charged on entry."""
    assert "daily_loss" in _breach_reasons("dsr_daily_band_session_equity")
    assert "daily_loss" in _breach_reasons("daily_loss_midnight_balance_basis")
    assert "daily_loss" in _breach_reasons("daily_loss_breach_terminates")
    soft = [
        dict(map(tuple, r["reward_parts"])).get("soft_daily")
        for r in _records("daily_loss_soft_defaults_to_80_percent")
        if r["status"] == "ok"
    ]
    assert any(value for value in soft), "the 80 per cent default soft band is reached"


def test_fixture_covers_the_inert_daily_band_without_a_hard_limit() -> None:
    for record in _records("day_accounting_without_daily_limit"):
        if record["status"] == "ok":
            assert "soft_daily" not in [part[0] for part in record["reward_parts"]]


def test_fixture_covers_the_ratcheting_floors_where_they_bind() -> None:
    """The ratchet, not the static floor, breaches these cases (see the case seeds)."""
    assert "max_drawdown" in _breach_reasons("eod_ratchet_floor")
    assert "max_drawdown" in _breach_reasons("intraday_ratchet_floor")
    equities = [r["equity_cents"] for r in _records("eod_ratchet_floor") if r["status"] == "ok"]
    # The ratchet binds above the static floor of 994_000 cents (99_400_000 money units): the breach equity is above it.
    breach = next(r for r in _records("eod_ratchet_floor") if r["breach"])
    assert breach["equity_cents"] > 99_400_000 and max(equities) > 100_000_000
