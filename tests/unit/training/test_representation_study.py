from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from training.configuration.representation_study import (
    load_representation_study,
    parse_local_row_timestamp,
    validate_representation_study,
)

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "config/research/representation_study.yaml"


def test_representation_study_registers_c_minus_b_and_separate_q0() -> None:
    study = load_representation_study(STUDY)

    assert study["primary"]["contrast"] == "C_minus_B"
    assert study["primary"]["selection_exposure"] == "development"
    assert study["q0"]["payload_schema"] == "aalto.paired_seed_metrics.v2"
    assert study["arms"]["B"]["history_availability"] == "masked"
    assert study["arms"]["C"]["history_availability"] == "completed_htf"
    assert study["periods"]["exposed_report_only"]["selectable"] is False


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schema_version",), "representation-study-v3", "schema version"),
        (("primary", "contrast"), "B_minus_C", "C−B"),
        (("q0", "payload_schema"), "aalto.representation_paired_seed_metrics.v1", "Q0"),
        (("periods", "timezone"), "UTC", "Europe/Helsinki"),
        (("periods", "exposed_report_only", "selectable"), True, "not be selectable"),
        (
            ("outcomes", "hard_risk_gate_consistency", "completed_after_liquidation"),
            "must_fail",
            "consistency",
        ),
    ],
)
def test_representation_study_rejects_protocol_drift(
    path: tuple[str, ...], value: object, message: str
) -> None:
    study = load_representation_study(STUDY)
    changed = deepcopy(study)
    node = changed
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value

    with pytest.raises(ValueError, match=message):
        validate_representation_study(changed)


def test_representation_study_periods_use_helsinki_dst_offsets() -> None:
    study = load_representation_study(STUDY)

    assert study["periods"]["timezone"] == "Europe/Helsinki"
    assert study["periods"]["development"]["start"].endswith("+02:00")
    assert study["periods"]["development"]["end_inclusive"].endswith("+02:00")
    assert study["periods"]["exposed_report_only"]["start"].endswith("+02:00")
    assert study["periods"]["exposed_report_only"]["end_inclusive"].endswith("+03:00")


def test_default_data_clock_and_parser_are_helsinki_dst_aware() -> None:
    default_config = OmegaConf.load(ROOT / "config/base/default.yaml")

    assert default_config.data.tz == "Europe/Helsinki"
    winter_offset = parse_local_row_timestamp("2025-01-15T12:00:00+02:00", "winter").utcoffset()
    summer_offset = parse_local_row_timestamp("2025-07-15T12:00:00+03:00", "summer").utcoffset()
    assert winter_offset is not None and winter_offset.total_seconds() == 7200
    assert summer_offset is not None and summer_offset.total_seconds() == 10800
    with pytest.raises(ValueError, match="Europe/Helsinki"):
        parse_local_row_timestamp("2025-01-15T12:00:00+03:00", "wrong winter offset")


def test_helsinki_parser_accepts_both_autumn_folds_and_rejects_spring_gap() -> None:
    first_fold = parse_local_row_timestamp("2025-10-26T03:30:00+03:00", "first autumn fold")
    second_fold = parse_local_row_timestamp("2025-10-26T03:30:00+02:00", "second autumn fold")

    first_offset = first_fold.utcoffset()
    second_offset = second_fold.utcoffset()
    assert first_offset is not None and first_offset.total_seconds() == 10800
    assert second_offset is not None and second_offset.total_seconds() == 7200
    with pytest.raises(ValueError, match="Europe/Helsinki"):
        parse_local_row_timestamp("2025-03-30T03:30:00+02:00", "nonexistent spring time")
