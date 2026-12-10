"""Fixture tapes for the native execution differential (NATIVE-EXECUTION).

Each case is an ordered tape of market events and submissions. Prices are integer ticks of
0.25 price units; times are integer nanoseconds. Keys are ``(time_ns, seq)``:

- a bar ``k`` opens at ``k`` minutes and carries ``seq = 10k + 1``;
- a submission made after bar ``k`` is keyed at its close, ``(t_{k+1}, 10k + 2)``, so it first
  executes on bar ``k + 1``. The equal-timestamp case is the quote replay, where a decision is
  keyed at the quote time with a higher sequence than the quote it follows.

The tapes are the input of both the Python oracle and the Rust engine, and the expected ledger in
``tests/fixtures/parity/native/execution/execution_differential_v1.json`` is produced from the oracle.
"""

from __future__ import annotations

from typing import Any

MINUTE_NS = 60_000_000_000
SCHEMA_VERSION = "native_execution_differential.v1"
SEMANTICS_VERSION = "native-execution.v1"

_BASE_CONFIG: dict[str, Any] = {
    "cents_per_tick_per_lot": 2_500,  # money units (1/100 cent)
    "commission_cents_per_lot": 5_000,
    "lot_rule": {"min_lots": 1, "max_lots": 10, "step_lots": 1},
    "default_spread_ticks": 2,
    "protective_slippage_ticks": 1,
    "market_slippage_ticks": 1,
    "liquidity_cap_lots": None,
    "terminal": "liquidate",
    "starting_cash_cents": 100_000_000_000,
}


def _config(mode: str, **overrides: Any) -> dict[str, Any]:
    config = {**_BASE_CONFIG, "mode": mode}
    config.update(overrides)
    return config


def _t(index: int) -> int:
    return index * MINUTE_NS


def bar(
    index: int,
    open_: int,
    high: int,
    low: int,
    close: int,
    spread_ticks: int | None = None,
) -> dict[str, Any]:
    return {
        "kind": "bar",
        "time_ns": _t(index),
        "seq": 10 * index + 1,
        "close_time_ns": _t(index + 1),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "spread_ticks": spread_ticks,
    }


def quote(index: int, bid: int, ask: int, seq_offset: int = 1) -> dict[str, Any]:
    return {
        "kind": "quote",
        "time_ns": _t(index),
        "seq": 10 * index + seq_offset,
        "bid": bid,
        "ask": ask,
    }


def submit(
    after_index: int,
    side: str,
    lots: int,
    *,
    stop: int | None = None,
    targets: list[tuple[int, int]] | None = None,
    expires_at_ns: int | None = None,
    forced_exit_at_ns: int | None = None,
    time_ns: int | None = None,
    seq: int | None = None,
) -> dict[str, Any]:
    return {
        "kind": "submit",
        "time_ns": _t(after_index + 1) if time_ns is None else time_ns,
        "seq": 10 * after_index + 2 if seq is None else seq,
        "side": side,
        "lots": lots,
        "expires_at_ns": expires_at_ns,
        "protection": {
            "stop_ticks": stop,
            "targets": [{"ticks": ticks, "lots": lots_} for ticks, lots_ in (targets or [])],
            "forced_exit_at_ns": forced_exit_at_ns,
        },
    }


def _long_stop_gap(mode: str) -> list[dict[str, Any]]:
    return [
        bar(0, 80000, 80100, 79950, 80050),
        submit(0, "buy", 2, stop=79800, targets=[(80400, 1)]),
        bar(1, 80100, 80200, 80050, 80150, spread_ticks=6),
        bar(2, 79700, 79750, 79600, 79650),
        bar(3, 79600, 79650, 79550, 79600),
    ]


def _short_two_targets() -> list[dict[str, Any]]:
    return [
        bar(0, 80000, 80040, 79960, 80010),
        submit(0, "sell", 3, stop=80400, targets=[(79600, 1), (79400, 1)]),
        bar(1, 80000, 80050, 79550, 79600),
        bar(2, 79500, 79520, 79300, 79350),
        bar(3, 79300, 79400, 79100, 79200),
    ]


def _ambiguous_bar() -> list[dict[str, Any]]:
    return [
        bar(0, 80000, 80050, 79950, 80000),
        submit(0, "buy", 2, stop=79900, targets=[(80300, 1)]),
        bar(1, 80000, 80400, 79800, 80100),
        bar(2, 80100, 80150, 80050, 80120),
    ]


def _quote_replay() -> list[dict[str, Any]]:
    return [
        quote(0, 80000, 80002),
        submit(0, "buy", 1, stop=79900, targets=[(80200, 1)], time_ns=_t(0), seq=2),
        quote(1, 80050, 80052),
        quote(2, 80210, 80212),
        submit(
            2, "sell", 2, stop=80400, expires_at_ns=_t(2) + 30_000_000_000, time_ns=_t(2), seq=22
        ),
        quote(3, 80100, 80102),
        submit(3, "sell", 2, stop=80400, targets=[(80000, 2)], time_ns=_t(3), seq=32),
        quote(4, 80050, 80052),
        quote(5, 79990, 79992),
    ]


def build_cases() -> list[dict[str, Any]]:
    """Return every fixture case in a fixed order."""
    cases: list[dict[str, Any]] = []
    cases.append(
        {
            "name": "bar_reference_long_stop_gap_and_recorded_spread",
            "config": _config("bar_reference"),
            "steps": _long_stop_gap("bar_reference"),
        }
    )
    cases.append(
        {
            "name": "bar_reference_short_two_targets_then_terminal",
            "config": _config("bar_reference"),
            "steps": _short_two_targets(),
        }
    )
    cases.append(
        {
            "name": "conservative_interval_short_two_targets_no_ambiguity",
            "config": _config("conservative_interval"),
            "steps": _short_two_targets(),
        }
    )
    cases.append(
        {
            "name": "bar_reference_ambiguous_bar_silent_stop_first",
            "config": _config("bar_reference"),
            "steps": _ambiguous_bar(),
        }
    )
    cases.append(
        {
            "name": "conservative_interval_ambiguous_bar_books_stop_with_bound",
            "config": _config("conservative_interval"),
            "steps": _ambiguous_bar(),
        }
    )
    cases.append(
        {
            "name": "quote_replay_observed_quotes_expiry_and_equal_timestamps",
            "config": _config("quote_replay"),
            "steps": _quote_replay(),
        }
    )
    cases.append(
        {
            "name": "bar_reference_forced_exit_at_bar_open",
            "config": _config("bar_reference"),
            "steps": [
                bar(0, 80000, 80050, 79950, 80000),
                submit(0, "buy", 1, stop=70000, forced_exit_at_ns=_t(2)),
                bar(1, 80000, 80060, 79990, 80040),
                bar(2, 80100, 80120, 80080, 80110),
                bar(3, 80110, 80130, 80090, 80100),
            ],
        }
    )
    cases.append(
        {
            "name": "bar_reference_pending_entry_expires_before_next_bar",
            "config": _config("bar_reference"),
            "steps": [
                bar(0, 80000, 80050, 79950, 80000),
                submit(0, "buy", 1, stop=79000, expires_at_ns=_t(1) - 1),
                bar(1, 80000, 80050, 79950, 80010),
                bar(2, 80010, 80050, 79950, 80020),
            ],
        }
    )
    cases.append(
        {
            "name": "bar_reference_pending_entry_open_at_data_end",
            "config": _config("bar_reference"),
            "steps": [
                bar(0, 80000, 80050, 79950, 80000),
                submit(0, "buy", 1, stop=79000),
            ],
        }
    )
    cases.append(
        {
            "name": "bar_reference_lot_constraint_rejection_then_accepted",
            "config": _config(
                "bar_reference", lot_rule={"min_lots": 2, "max_lots": 10, "step_lots": 2}
            ),
            "steps": [
                bar(0, 80000, 80050, 79950, 80000),
                submit(0, "buy", 3, stop=79000),
                bar(1, 80000, 80050, 79950, 80000),
                submit(1, "buy", 4, stop=79000, targets=[(80400, 4)]),
                bar(2, 80000, 80450, 79950, 80400),
            ],
        }
    )
    cases.append(
        {
            "name": "bar_reference_protective_level_on_wrong_side_cancels_entry",
            "config": _config("bar_reference"),
            "steps": [
                bar(0, 80000, 80050, 79950, 80000),
                submit(0, "buy", 1, stop=80500),
                bar(1, 80000, 80050, 79950, 80000),
            ],
        }
    )
    return cases


def build_document() -> dict[str, Any]:
    """The full fixture document: the tapes, with the expected ledger filled in by the oracle."""
    from tests.unit.native_execution.reference_oracle import run_reference

    document_cases = []
    for case in build_cases():
        document_cases.append({**case, "expected_ledger": run_reference(case)})
    return {
        "schema_version": SCHEMA_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "generator": "tests/unit/native_execution/reference_oracle.py",
        "cases": document_cases,
    }
