"""Generator and reader of the f64 broker fixture (D-8, `native/broker_f64`).

Drives the real Python ``Broker`` and ``AccountState`` through seeded operation sequences and records
every result as exact floats. The Rust test replays the same operations and compares bit for bit.
Regenerate with ``QRL_REGENERATE_BROKER_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from trading.account.account_state import AccountState
from trading.execution.broker import Broker, Position
from trading.execution.costs import CostModel

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "broker_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_BROKER_F64_FIXTURE"
CASES = 8
OPS_PER_CASE = 40


def _quote(rng: random.Random) -> dict[str, float]:
    mid = 20000.0 + rng.uniform(-50.0, 50.0)
    spread = rng.choice([0.6, 0.25, 1.0, 0.01])
    if rng.random() < 0.04:
        # Impossible quote: the broker refuses it before any account mutation.
        return {"bid": mid, "ask": mid - spread}
    return {"bid": mid - spread / 2.0, "ask": mid + spread / 2.0}


def _account_snapshot(account: AccountState) -> dict[str, float]:
    return {"balance": account.balance, "equity": account.equity, "open_pnl": account.open_pnl}


def _position_snapshot(position: Position | None) -> dict[str, Any] | None:
    if position is None:
        return None
    return {
        "direction": position.direction,
        "size": position.size,
        "entry_price": position.entry_price,
        "margin_used": position.margin_used,
        "mark_price": position.mark_price,
    }


def _run_case(rng: random.Random, index: int) -> dict[str, Any]:
    broker = Broker(
        margin_pct=rng.choice([0.02, 0.01, 0.05]),
        contract_size=rng.choice([1.0, 2.0, 10.0]),
        cost_model=CostModel(
            commission_per_lot=rng.choice([0.0, 0.5, 2.5]),
            point_value=rng.choice([1.0, 0.5]),
        ),
    )
    initial = rng.choice([100_000.0, 5_000.0, 250.0])
    account = AccountState(initial_balance=initial)
    position: Position | None = None
    ops: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for _ in range(OPS_PER_CASE):
        choice = rng.random()
        quote = _quote(rng)
        if position is None or choice < 0.3:
            direction = rng.choice([1, -1, 0]) if rng.random() < 0.05 else rng.choice([1, -1])
            lots = (
                rng.choice([1.0, 2.5, 5.91, 0.0, -1.0])
                if rng.random() < 0.1
                else rng.uniform(0.01, 12.0)
            )
            op = {"op": "open", "direction": direction, "lots": lots, **quote}
            ops.append(op)
            try:
                opened = broker.open_position(account, _as_quote(quote), lots, direction)
            except ValueError as exc:
                results.append({"status": "error", "message": str(exc)})
                continue
            if opened is None:
                results.append({"status": "refused", "account": _account_snapshot(account)})
            else:
                position = opened
                results.append(
                    {
                        "status": "opened",
                        "position": _position_snapshot(position),
                        "account": _account_snapshot(account),
                    }
                )
        elif choice < 0.6:
            op = {"op": "mark", **quote}
            ops.append(op)
            try:
                unrealised = broker.mark_to_market(account, position, _as_quote(quote))
            except ValueError as exc:
                results.append({"status": "error", "message": str(exc)})
                continue
            results.append(
                {
                    "status": "marked",
                    "unrealised": unrealised,
                    "position": _position_snapshot(position),
                    "account": _account_snapshot(account),
                }
            )
        else:
            partial = rng.random() < 0.4 and position.size > 0.5
            size = round(rng.uniform(0.1, position.size), 2) if partial else None
            op = {"op": "close", "size": size, **quote}
            ops.append(op)
            try:
                pnl, fill = broker.close_position(account, position, _as_quote(quote), size)
            except ValueError as exc:
                results.append({"status": "error", "message": str(exc)})
                continue
            results.append(
                {
                    "status": "closed",
                    "pnl": pnl,
                    "fill": fill,
                    "position": _position_snapshot(position),
                    "account": _account_snapshot(account),
                }
            )
            if position.size <= 1e-9:
                position = None
    return {
        "name": f"broker_case_{index}",
        "broker": {
            "margin_pct": broker.margin_pct,
            "contract_size": broker.contract_size,
            "commission_per_lot": broker.cost_model.commission_per_lot,
            "point_value": broker.cost_model.point_value,
        },
        "initial_balance": initial,
        "ops": ops,
        "results": results,
    }


def _as_quote(quote: dict[str, float]) -> tuple[float, float]:
    return (quote["bid"], quote["ask"])


def build_document() -> dict[str, Any]:
    rng = random.Random(20261204)
    return {
        "version": 1,
        "source": "trading.execution.broker.Broker and trading.account.account_state.AccountState",
        "cases": [_run_case(rng, index) for index in range(CASES)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


def write_fixture() -> None:
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")


if __name__ == "__main__":
    write_fixture()
    print(f"wrote {FIXTURE}")
