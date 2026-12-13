"""``ftmo.max_room_risk_frac``: risk shrinks with the room left, so losses cannot breach."""

from __future__ import annotations

import pytest

from trading import AccountState
from trading.risk import FTMOGuardrails


def _account() -> AccountState:
    return AccountState(initial_balance=100_000.0)


def test_cap_is_off_by_default() -> None:
    assert FTMOGuardrails().risk_per_trade_limit_for(_account()) == 1_000.0


def test_endless_full_losses_never_reach_a_floor() -> None:
    guardrails = FTMOGuardrails(max_room_risk_frac=0.05)
    account = _account()
    assert guardrails.risk_per_trade_limit_for(account) == 250.0
    for _ in range(2_000):
        loss = guardrails.risk_per_trade_limit_for(account)
        account.balance -= loss
        account.equity -= loss
    assert not guardrails.check_daily(account)
    assert account.equity > guardrails.max_loss_floor_for(account)


def test_room_risk_fraction_must_be_a_fraction() -> None:
    with pytest.raises(ValueError, match="max_room_risk_frac"):
        FTMOGuardrails(max_room_risk_frac=1.5)
