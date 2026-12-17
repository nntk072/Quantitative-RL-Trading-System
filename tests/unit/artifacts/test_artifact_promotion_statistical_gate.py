from __future__ import annotations

from pathlib import Path

import pytest

from artifacts import ArtifactManifest, BaselineValidation, RetentionClass, promote_to_baseline
from artifacts.promotion import StatisticalGate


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


def test_promote_to_baseline_enforces_require_statistical_gate(tmp_path: Path) -> None:
    source = tmp_path / "candidate.json"
    source.write_text("{}\n", encoding="utf-8")
    manifest = ArtifactManifest(
        kind="evaluation",
        artifact_id="evaluation:stat-gate-test",
        retention=RetentionClass.BASELINE_PROMOTABLE,
        parents=("run:seed42",),
        provenance={"source_revision": "abc123"},
    )
    with pytest.raises(ValueError, match="requires validated statistical_gate evidence"):
        promote_to_baseline(
            source,
            tmp_path / "out_missing",
            manifest,
            validate=lambda _p: BaselineValidation("check", ("parity",)),
            require_statistical_gate=True,
        )

    out_ok = promote_to_baseline(
        source,
        tmp_path / "out_ok",
        manifest,
        validate=lambda _p: BaselineValidation(
            "check",
            ("parity",),
            statistical_gate=StatisticalGate(deflated_sharpe_prob=0.98, pbo=0.1, seed_count=5),
        ),
        require_statistical_gate=True,
    )
    assert (out_ok / "manifest.json").is_file()
