"""Schema v1 tables: a fixture episode reconciles, and each inconsistency is refused."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from evaluation.ledger.v1_tables import (
    DecisionRow,
    EpisodeTables,
    ExitRow,
    FillRow,
    OrderRow,
    ReconciliationError,
    RiskRow,
    reconcile,
)


def _fixture() -> EpisodeTables:
    return EpisodeTables(
        decisions=(DecisionRow("d1", "ep1", 0, "enter_long"), DecisionRow("d2", "ep1", 3, "hold")),
        orders=(OrderRow("o1", "d1", "BUY", 2.0),),
        fills=(FillRow("f1", "o1", 1.0, 100.0), FillRow("f2", "o1", 1.0, 101.0)),
        risk=(
            RiskRow("r1", "ep1", 1, "drawdown", 0.02, 0.05, False),
            RiskRow("r2", "ep1", 4, "drawdown", 0.06, 0.05, True),
        ),
        exits=(ExitRow("e1", "f2", "take_profit"),),
    )


def test_the_fixture_episode_reconciles_and_counts_every_table() -> None:
    assert reconcile(_fixture()) == {"decisions": 2, "orders": 1, "fills": 2, "risk": 2, "exits": 1}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda t: replace(t, orders=(OrderRow("o1", "missing", "BUY", 2.0),)), "unknown decision"),
        (lambda t: replace(t, fills=(FillRow("f1", "nope", 1.0, 100.0),)), "unknown order"),
        (lambda t: replace(t, fills=(FillRow("f1", "o1", 3.0, 100.0),)), "exceed ordered"),
        (lambda t: replace(t, exits=(ExitRow("e1", "missing", "stop_loss"),)), "unknown fill"),
        (lambda t: replace(t, exits=(ExitRow("e1", "f1", "luck"),)), "unknown reason"),
        (
            lambda t: replace(t, risk=(RiskRow("r1", "ep1", 1, "drawdown", 0.02, 0.05, True),)),
            "breached flag",
        ),
        (
            lambda t: replace(
                t, decisions=(DecisionRow("d1", "ep1", 0, "a"), DecisionRow("d1", "ep1", 1, "b"))
            ),
            "duplicate",
        ),
        (lambda t: replace(t, orders=(OrderRow("o1", "d1", "HOLD", 2.0),)), "invalid side"),
        (
            lambda t: replace(t, fills=(FillRow("f1", "o1", 1.0, float("nan")),)),
            "non-positive or non-finite",
        ),
    ],
)
def test_each_inconsistency_is_refused(
    mutate: Callable[[EpisodeTables], EpisodeTables], message: str
) -> None:
    with pytest.raises(ReconciliationError, match=message):
        reconcile(mutate(_fixture()))
