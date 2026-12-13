"""Differential traces of the native domain against the Python account and risk references.

The fixture ``tests/fixtures/parity/native/domain/daily_loss_differential_v1.json`` is generated here from the
Python reference and replayed by ``native/domain/tests/differential.rs``:

- daily-loss floor, remaining capacity and canonical loss come from ``trading.account.limits``
  and from ``trading.account.account_state.AccountState`` (session anchors);
- the daily-loss breach predicate is the body of ``FTMOGuardrails.check_daily`` evaluated on
  ``AccountState.to_risk_state``: a breach is ``daily_pnl < -limit``;
- closed-trade bookkeeping is ``AccountState.update_equity`` and ``AccountState.close_trade``
  driven by single-entry trades, with PnL ``sign * (exit - entry) * lots * tick_value``.

All inputs are integer cents with magnitude at most ``2**53 - 1``, so the float reference is exact.

The breach predicate is strict: equity below the floor. The native ``DailyLossGuard`` latches on
the same predicate (decided 2026-12, NATIVE-DOMAIN), so the fixture records no divergence. The
deep-breach capacity reproducer is decided too: capacity is zero at or below the floor, as the
Python float reference clamps it.

Set ``QRL_REGENERATE_NATIVE_DOMAIN_FIXTURE=1`` to rewrite the fixture after an intentional change to
the Python reference. Regeneration must be reviewed like any other contract change.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from trading.account import limits
from trading.account.account_state import AccountState

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "domain"
    / "daily_loss_differential_v1.json"
)
SCHEMA = "qrl.native-domain.differential.v1"
DOMAIN_SCHEMA_VERSION = 3
# Money in the fixture is in money units, 1/100 cent (native/domain/src/units.rs MONEY_UNITS_PER_CENT).
MONEY_UNITS_PER_CENT = 100
MONEY_KEYS = frozenset(
    {
        "start",
        "equity",
        "limit",
        "floor",
        "capacity",
        "canonical_loss",
        "start_equity",
        "tick_value",
        "expected_realized",
        "expected_unrealized",
        "expected_equity",
        "expected_balance",
    }
)
SEED = 0x4E44_0001
SAFE_INTEGER = 2**53 - 1
POINT_COUNT = 400
TRACE_COUNT = 120
ACCOUNT_TRACE_COUNT = 120
OWNER_REPRODUCER_SESSION_START = 9_223_372_036_854_775_799
OWNER_REPRODUCER_EQUITY = -9_223_372_036_854_775_801
OWNER_REPRODUCER_LIMIT = 1


def _exact(value: float) -> int:
    """Return a reference value as an integer, refusing anything the float reference cannot hold.

    Args:
        value: Float result of the Python reference.

    Returns:
        The same value as an exact integer.

    Raises:
        ValueError: If the value is not integral or exceeds the safe integer range.
    """
    number = float(value)
    if not number.is_integer() or abs(number) > SAFE_INTEGER:
        raise ValueError(f"reference value {value!r} is not an exact safe integer")
    return int(number)


def _session_account(start: int) -> AccountState:
    """Open a session whose equity anchor is ``start``.

    Args:
        start: Session-start equity in cents, at least one.

    Returns:
        An account state with the session anchor set to ``start``.
    """
    account = AccountState(initial_balance=float(start))
    account.reset_daily()
    return account


def _python_breach(account: AccountState, limit: int) -> bool:
    """Return the ``FTMOGuardrails.check_daily`` predicate for an explicit loss limit.

    Args:
        account: Account state whose session anchor and equity are set.
        limit: Daily loss limit in cents.

    Returns:
        ``True`` when the strict daily-loss predicate holds.
    """
    state = account.to_risk_state(daily_loss_limit=float(limit))
    return state.daily_pnl < -state.daily_loss_limit


def _point(start: int, equity: int, limit: int) -> dict[str, Any]:
    """Record the Python floor, capacity and canonical loss for one (start, equity, limit).

    Args:
        start: Session-start equity in cents.
        equity: Current equity in cents.
        limit: Daily loss limit in cents.

    Returns:
        A fixture entry with the inputs and the Python expectations.
    """
    account = _session_account(start)
    account.update_equity(float(equity - start))
    floor = _exact(limits.daily_floor(start, limit))
    capacity = _exact(limits.remaining_daily_capacity(start, equity, limit))
    loss = _exact(limits.canonical_daily_loss(start, equity))
    if _exact(account.daily_floor(limit)) != floor:
        raise AssertionError("AccountState floor disagrees with trading.account.limits")
    if _exact(account.remaining_daily_capacity(limit)) != capacity:
        raise AssertionError("AccountState capacity disagrees with trading.account.limits")
    if _exact(account.canonical_daily_loss()) != loss:
        raise AssertionError("AccountState canonical loss disagrees with trading.account.limits")
    return {
        "start": start,
        "equity": equity,
        "limit": limit,
        "floor": floor,
        "capacity": capacity,
        "canonical_loss": loss,
    }


def _equity_near(rng: random.Random, start: int, limit: int) -> int:
    """Draw an equity that often lands on, just below or just above the floor.

    Args:
        rng: Seeded generator.
        start: Session-start equity in cents.
        limit: Daily loss limit in cents.

    Returns:
        An equity in cents.
    """
    floor = start - limit
    choice = rng.random()
    if choice < 0.2:
        return floor
    if choice < 0.35:
        return floor - 1
    if choice < 0.5:
        return floor + 1
    return rng.randint(-(2**30), start + limit + 2**20)


def _guard_trace(rng: random.Random, index: int) -> dict[str, Any]:
    """Build one guard trace: observations with optional session restarts.

    Each observation records the Python capacity, floor, per-observation breach predicate and
    the cumulative latch of the Python reference, and the cumulative latch of the native guard,
    which latches at equality.

    Args:
        rng: Seeded generator.
        index: Trace number, for the identifier.

    Returns:
        A fixture entry with operations and their expectations.
    """
    session_id = 1
    start = rng.randint(1, 2**40)
    initial_start = start
    limit = rng.randint(1, 2**30)
    account = _session_account(start)
    python_latched = False
    native_latched = False
    steps: list[dict[str, Any]] = []
    for _ in range(rng.randint(3, 14)):
        if rng.random() < 0.15:
            session_id += rng.randint(1, 3)
            start = rng.randint(1, 2**40)
            steps.append({"op": "start_session", "session_id": session_id, "start_equity": start})
            account = _session_account(start)
            python_latched = False
            native_latched = False
            continue
        equity = _equity_near(rng, start, limit)
        account.update_equity(float(equity - start))
        floor = _exact(limits.daily_floor(start, limit))
        capacity = _exact(limits.remaining_daily_capacity(start, equity, limit))
        breach = _python_breach(account, limit)
        boundary = equity == floor
        python_latched = python_latched or breach
        native_latched = native_latched or equity < floor
        if native_latched != python_latched:
            raise AssertionError("native guard disagrees with the Python breach predicate")
        steps.append(
            {
                "op": "observe",
                "equity": equity,
                "floor": floor,
                "capacity": capacity,
                "python_breach": breach,
                "python_latched": python_latched,
                "native_latched": native_latched,
                "equality_boundary": boundary,
            }
        )
    return {
        "id": f"guard_{index:03d}",
        "session_id": 1,
        "start": initial_start,
        "limit": limit,
        "divergence_observations": 0,
        "steps": steps,
    }


def _account_trace(rng: random.Random, index: int) -> dict[str, Any]:
    """Build one single-entry trade with marks and exits, checked against AccountState.

    Args:
        rng: Seeded generator.
        index: Trace number, for the identifier.

    Returns:
        A fixture entry with fills, marks and their expected values.
    """
    start = rng.randint(1_000, 2**40)
    tick_value = rng.randint(1, 10_000)
    buy = rng.random() < 0.5
    sign = 1 if buy else -1
    entry = rng.randint(1, 2_000_000)
    lots = rng.randint(1, 50)
    account = AccountState(initial_balance=float(start))
    steps: list[dict[str, Any]] = [
        {
            "op": "fill",
            "buy": buy,
            "ticks": entry,
            "lots": lots,
            "tick_value": tick_value,
            "expected_lots": sign * lots,
            "expected_realized": 0,
        }
    ]
    remaining = lots
    realized = 0
    while remaining > 0:
        if rng.random() < 0.5:
            mark = rng.randint(1, 2_000_000)
            unrealized = sign * (mark - entry) * remaining * tick_value
            account.update_equity(float(unrealized))
            steps.append(
                {
                    "op": "mark",
                    "ticks": mark,
                    "expected_unrealized": unrealized,
                    "expected_equity": _exact(account.equity),
                }
            )
            continue
        quantity = remaining if rng.random() < 0.4 else rng.randint(1, remaining)
        exit_ticks = rng.randint(1, 2_000_000)
        pnl = sign * (exit_ticks - entry) * quantity * tick_value
        account.close_trade(float(pnl))
        remaining -= quantity
        realized += pnl
        step: dict[str, Any] = {
            "op": "fill",
            "buy": not buy,
            "ticks": exit_ticks,
            "lots": quantity,
            "tick_value": tick_value,
            "expected_lots": sign * remaining,
            "expected_realized": realized,
        }
        if remaining == 0:
            balance = _exact(account.balance)
            if balance != start + realized:
                raise AssertionError("AccountState balance disagrees with start plus realized PnL")
            step["expected_balance"] = balance
        steps.append(step)
    return {"id": f"account_{index:03d}", "start": start, "steps": steps}


def _hand_account_trace() -> dict[str, Any]:
    """Return the hand-calculated long loss of one lot: buy 1 at 1000, sell 1 at 990, tick 100.

    Returns:
        A fixture entry whose expectations were checked by hand: cash 99000, realized -1000.
    """
    return {
        "id": "hand_long_one_lot_loss",
        "start": 100_000,
        "steps": [
            {
                "op": "fill",
                "buy": True,
                "ticks": 1000,
                "lots": 1,
                "tick_value": 100,
                "expected_lots": 1,
                "expected_realized": 0,
            },
            {
                "op": "fill",
                "buy": False,
                "ticks": 990,
                "lots": 1,
                "tick_value": 100,
                "expected_lots": 0,
                "expected_realized": -1000,
                "expected_balance": 99_000,
            },
        ],
    }


def build_fixture() -> dict[str, Any]:
    """Generate the differential fixture from the Python reference.

    Returns:
        The fixture document, deterministic for the fixed seed.
    """
    rng = random.Random(SEED)
    points = [
        _point(1_000_000, 970_000, 50_000),
        _point(1_000_000, 940_000, 50_000),
        _point(1_000_000, 950_000, 50_000),
    ]
    for _ in range(POINT_COUNT):
        start = rng.randint(1, 2**40)
        limit = rng.randint(0, 2**30)
        points.append(_point(start, _equity_near(rng, start, limit), limit))
    guards = [_guard_trace(rng, index) for index in range(TRACE_COUNT)]
    accounts = [_hand_account_trace()] + [
        _account_trace(rng, index) for index in range(ACCOUNT_TRACE_COUNT)
    ]
    document = {
        "schema": SCHEMA,
        "domain_schema_version": DOMAIN_SCHEMA_VERSION,
        "seed": SEED,
        "safe_integer_limit": SAFE_INTEGER,
        "reference": {
            "limits": "trading/account/limits.py",
            "account_state": "trading/account/account_state.py AccountState",
            "breach_predicate": "trading/risk/guardrails.py FTMOGuardrails.check_daily (daily_pnl < -limit)",
            "closed_trade_bookkeeping": "AccountState.update_equity and AccountState.close_trade",
            "exactness": "integer money units (1/100 cent) with magnitude at most 2**53 - 1",
        },
        "points": points,
        "guard_traces": guards,
        "account_traces": accounts,
        "owner_reproducers": [
            {
                "id": "remaining_daily_capacity_overflow_on_deep_breach",
                "session_start": OWNER_REPRODUCER_SESSION_START,
                "equity": OWNER_REPRODUCER_EQUITY,
                "limit": OWNER_REPRODUCER_LIMIT,
                "native_expected": "0",
                "contract": "DECIDED: capacity is zero at or below the floor, matching trading/account/limits.py (0.0)",
            }
        ],
    }
    # Scaled after generation so the Python reference runs on whole cents; the owner reproducers stay in raw
    # units because scaling them would overflow the native i64.
    _scale_money(document)
    return document


def _scale_money(node: Any) -> None:
    """Multiply every money field of the fixture in place by ``MONEY_UNITS_PER_CENT``."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "owner_reproducers":
                continue
            if key in MONEY_KEYS and isinstance(value, int) and not isinstance(value, bool):
                node[key] = value * MONEY_UNITS_PER_CENT
            else:
                _scale_money(value)
    elif isinstance(node, list):
        for item in node:
            _scale_money(item)


def _rendered(fixture: dict[str, Any]) -> str:
    """Render the fixture exactly as it is committed.

    Args:
        fixture: Fixture document.

    Returns:
        JSON text with sorted keys and a trailing newline.
    """
    return json.dumps(fixture, indent=2, sort_keys=True) + "\n"


def test_fixture_is_the_python_reference_output() -> None:
    """The committed fixture equals the Python reference output for the fixed seed."""
    fixture = build_fixture()
    if os.environ.get("QRL_REGENERATE_NATIVE_DOMAIN_FIXTURE") == "1":
        FIXTURE_PATH.write_text(_rendered(fixture), encoding="utf-8")
    assert FIXTURE_PATH.read_text(encoding="utf-8") == _rendered(fixture)


def test_hand_calculated_daily_loss_values() -> None:
    """Hand calculations in cents: start 1_000_000, limit 50_000, so the floor is 950_000."""
    account = _session_account(1_000_000)
    account.update_equity(-30_000.0)
    assert limits.daily_floor(1_000_000, 50_000) == 950_000.0
    assert limits.remaining_daily_capacity(1_000_000, 970_000, 50_000) == 20_000.0
    assert limits.remaining_daily_capacity(1_000_000, 940_000, 50_000) == 0.0
    assert limits.canonical_daily_loss(1_000_000, 970_000) == 30_000.0
    assert _python_breach(account, 50_000) is False
    account.update_equity(-60_000.0)
    assert _python_breach(account, 50_000) is True


def test_hand_calculated_round_trip_through_account_state() -> None:
    """Buy 1 at 1000, sell 1 at 990, tick value 100: realized -1000 and balance 99000."""
    account = AccountState(initial_balance=100_000.0)
    account.close_trade(-1000.0)
    assert account.balance == 99_000.0
    assert account.equity == 99_000.0


def test_guard_latch_matches_the_python_breach_predicate_everywhere() -> None:
    """The native latch is the Python predicate on every observation: no divergence remains."""
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for trace in fixture["guard_traces"]:
        assert trace["divergence_observations"] == 0, trace["id"]
        for step in trace["steps"]:
            if step["op"] == "observe":
                assert step["native_latched"] == step["python_latched"], trace["id"]
                if step["equity"] < step["floor"]:
                    assert step["native_latched"], trace["id"]
                assert not (step["equity"] == step["floor"] and step["python_breach"]), trace["id"]


def test_owner_reproducer_records_the_python_reference_value() -> None:
    """The overflow reproducer is recorded; the float reference returns zero for it."""
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    reproducer = fixture["owner_reproducers"][0]
    assert reproducer["native_expected"] == "0"
    value = limits.remaining_daily_capacity(
        reproducer["session_start"], reproducer["equity"], reproducer["limit"]
    )
    assert value == 0.0
