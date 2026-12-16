from __future__ import annotations

import pytest

from artifacts.promotion import BaselineValidation, StatisticalGate


def test_statistical_gate_rejects_below_dsr_above_pbo_and_insufficient_seeds() -> None:
    with pytest.raises(ValueError, match="deflated_sharpe_prob"):
        StatisticalGate(deflated_sharpe_prob=1.5).validate()
    with pytest.raises(ValueError, match="pbo must be within"):
        StatisticalGate(deflated_sharpe_prob=0.98, pbo=-0.1).validate()
    with pytest.raises(ValueError, match="DSR"):
        BaselineValidation(
            command="check",
            checks=("parity",),
            statistical_gate=StatisticalGate(deflated_sharpe_prob=0.80, min_dsr=0.95),
        )
    with pytest.raises(ValueError, match="PBO"):
        BaselineValidation(
            command="check",
            checks=("parity",),
            statistical_gate=StatisticalGate(deflated_sharpe_prob=0.97, pbo=0.65, max_pbo=0.50),
        )
    with pytest.raises(ValueError, match="seed_count"):
        BaselineValidation(
            command="check",
            checks=("parity",),
            statistical_gate=StatisticalGate(
                deflated_sharpe_prob=0.97, pbo=0.20, seed_count=2, min_seeds=5
            ),
        )


def test_statistical_gate_serializes_when_all_thresholds_pass() -> None:
    validation = BaselineValidation(
        command="check",
        checks=("parity",),
        statistical_gate=StatisticalGate(
            deflated_sharpe_prob=0.98, pbo=0.15, seed_count=5, min_seeds=5
        ),
    )
    payload = validation.to_dict()
    assert payload["accepted"] is True
    gate = payload["statistical_gate"]
    assert isinstance(gate, dict)
    assert gate["deflated_sharpe_prob"] == 0.98
