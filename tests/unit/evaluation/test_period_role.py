from __future__ import annotations

from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from evaluation.period_role import (
    evaluation_input_end,
    evaluation_period_role,
    evaluation_period_start,
)


def test_development_validation_caps_loaded_data_at_its_end() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {
                "development_only": False,
                "period_role": "development_validation",
                "development_start": "2025-10-27",
                "development_end": "2025-12-23",
            },
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    assert evaluation_period_role(cfg) == "development_validation"
    assert evaluation_period_start(cfg) == "2025-10-27"
    assert evaluation_input_end(cfg) == "2025-12-23"


def test_development_validation_rejects_source_window_starting_after_decisions() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {
                "development_only": False,
                "period_role": "development_validation",
                "development_start": "2025-10-27",
                "development_end": "2025-12-23",
            },
            "data": {
                "datasets": {"testing": {"start_date": "2026-01-01"}},
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                },
            },
        }
    )

    with pytest.raises(ValueError, match="testing.start_date must not follow"):
        evaluation_input_end(cfg)


def test_development_validation_requires_its_own_horizon() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {"development_only": False, "period_role": "development_validation"},
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="evaluation.development_end"):
        evaluation_input_end(cfg)


def test_development_horizon_must_precede_exposed_report_start() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {
                "development_only": False,
                "period_role": "development_validation",
                "development_end": "2026-06-01",
            },
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="must precede data.split.test_start"):
        evaluation_input_end(cfg)


def test_development_horizon_must_follow_training_end() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {
                "development_only": False,
                "period_role": "development_validation",
                "development_end": "2025-10-17",
            },
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="must follow data.split.train_end"):
        evaluation_input_end(cfg)


def test_final_report_role_uses_configured_dataset_horizon() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {"development_only": False, "period_role": "final_report_only"},
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    assert evaluation_period_role(cfg) == "final_report_only"
    assert evaluation_period_start(cfg) == "2026-01-01"
    assert evaluation_input_end(cfg) is None


def test_final_report_role_requires_training_to_precede_report_period() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {"development_only": False, "period_role": "final_report_only"},
            "data": {
                "split": {
                    "train_end": "2026-01-01",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="data.split.train_end must precede data.split.test_start"):
        evaluation_input_end(cfg)


def test_development_only_keeps_its_train_end_horizon() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {"development_only": True, "period_role": "final_report_only"},
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    assert evaluation_input_end(cfg) == "2025-10-17"


def test_development_only_train_end_must_precede_exposed_report_start() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {"development_only": True, "period_role": "final_report_only"},
            "data": {
                "split": {
                    "train_end": "2026-01-01",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="data.split.train_end must precede data.split.test_start"):
        evaluation_input_end(cfg)


def test_unknown_evaluation_period_role_is_rejected() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {"period_role": "locked_test_tuning"},
            "data": {"split": {"train_end": "2025-10-17", "test_end": "2025-12-23"}},
        }
    )

    with pytest.raises(ValueError, match="evaluation.period_role"):
        evaluation_period_role(cfg)


def test_input_horizon_rejects_unknown_role_even_when_development_only() -> None:
    cfg = OmegaConf.create(
        {
            "evaluation": {"period_role": "unknown", "development_only": True},
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="evaluation.period_role"):
        evaluation_input_end(cfg)


def test_missing_evaluation_section_defaults_to_report_only_role() -> None:
    cfg = OmegaConf.create(
        {
            "data": {
                "split": {
                    "train_end": "2025-10-17",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            }
        }
    )

    assert evaluation_period_role(cfg) == "final_report_only"
    assert evaluation_input_end(cfg) is None


def _stages_cfg(stages: object, *, test_start: str = "2026-04-01") -> object:
    return OmegaConf.create(
        {
            "evaluation": {"stages": stages},
            "data": {"split": {"train_end": "2025-12-31", "test_start": test_start}},
        }
    )


def test_evaluation_stages_unset_returns_no_stages() -> None:
    from evaluation.period_role import evaluation_stages

    assert evaluation_stages(_stages_cfg(None)) == ()


def test_evaluation_stages_accepts_validation_then_test() -> None:
    from evaluation.period_role import evaluation_stages

    stages = evaluation_stages(
        _stages_cfg(
            [
                {
                    "name": "validation",
                    "role": "development_validation",
                    "start": "2026-01-01",
                    "end": "2026-03-31",
                },
                {
                    "name": "test",
                    "role": "final_report_only",
                    "start": "2026-04-01",
                    "end": "2026-10-16",
                },
            ]
        )
    )

    assert [stage.name for stage in stages] == ["validation", "test"]
    assert stages[1].role == "final_report_only"


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        (
            [
                {
                    "name": "a",
                    "role": "development_validation",
                    "start": "2026-01-01",
                    "end": "2026-03-31",
                },
                {
                    "name": "a",
                    "role": "final_report_only",
                    "start": "2026-04-01",
                    "end": "2026-10-16",
                },
            ],
            "name must be non-empty and unique",
        ),
        (
            [
                {
                    "name": "v",
                    "role": "development_validation",
                    "start": "2025-06-01",
                    "end": "2025-08-31",
                }
            ],
            "must start after data.split.train_end",
        ),
        (
            [
                {
                    "name": "v",
                    "role": "development_validation",
                    "start": "2026-01-01",
                    "end": "2026-04-05",
                },
                {
                    "name": "t",
                    "role": "final_report_only",
                    "start": "2026-04-01",
                    "end": "2026-10-16",
                },
            ],
            "overlaps or precedes",
        ),
        (
            [
                {
                    "name": "t",
                    "role": "final_report_only",
                    "start": "2026-05-01",
                    "end": "2026-10-16",
                }
            ],
            "must start at data.split.test_start",
        ),
        (
            [
                {
                    "name": "t",
                    "role": "final_report_only",
                    "start": "2026-04-01",
                    "end": "2026-10-16",
                },
                {
                    "name": "v",
                    "role": "development_validation",
                    "start": "2026-01-01",
                    "end": "2026-03-31",
                },
            ],
            "must be the last stage",
        ),
        (
            [
                {
                    "name": "v",
                    "role": "development_validation",
                    "start": "2026-1-01",
                    "end": "2026-03-31",
                }
            ],
            "must use YYYY-MM-DD",
        ),
        (
            [{"name": "v", "role": "development_validation", "start": "2026-01-01"}],
            "needs name, role, start and end",
        ),
        (
            [
                {
                    "name": "v1",
                    "role": "development_validation",
                    "start": "2026-01-02",
                    "end": "2026-01-30",
                },
                {
                    "name": "v2",
                    "role": "development_validation",
                    "start": "2026-02-02",
                    "end": "2026-03-31",
                },
            ],
            "at most one development_validation stage",
        ),
    ],
)
def test_evaluation_stages_rejects_invalid_windows(
    stages: list[dict[str, str]], message: str
) -> None:
    from evaluation.period_role import evaluation_stages

    with pytest.raises(ValueError, match=message):
        evaluation_stages(_stages_cfg(stages))


def _staged_cfg() -> object:
    return OmegaConf.create(
        {
            "evaluation": {
                "development_only": False,
                "period_role": "final_report_only",
                "stages": [
                    {
                        "name": "validation",
                        "role": "development_validation",
                        "start": "2026-01-01",
                        "end": "2026-03-31",
                    },
                    {
                        "name": "test",
                        "role": "final_report_only",
                        "start": "2026-04-01",
                        "end": "2026-10-16",
                    },
                ],
            },
            "data": {
                "split": {
                    "train_end": "2025-12-31",
                    "test_start": "2026-04-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )


def test_stages_set_the_loaded_window_from_first_start_to_last_end() -> None:
    cfg = _staged_cfg()

    assert evaluation_period_start(cfg) == "2026-01-01"
    assert evaluation_input_end(cfg) == "2026-10-16"


def test_train_only_screen_loads_only_the_development_stages() -> None:
    cfg = _staged_cfg()

    assert evaluation_input_end(cfg, testing_dataset_requested=False) == "2026-03-31"


def test_evaluation_stages_derive_from_split_validation_section() -> None:
    from evaluation.period_role import evaluation_stages

    cfg = OmegaConf.create(
        {
            "evaluation": {"stages": None},
            "data": {
                "split": {
                    "train_end": "2025-12-19",
                    "validation_start": "2026-01-02",
                    "validation_end": "2026-03-31",
                    "test_start": "2026-04-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )

    stages = evaluation_stages(cfg)

    assert [(s.name, s.role, s.start, s.end) for s in stages] == [
        ("validation", "development_validation", "2026-01-02", "2026-03-31"),
        ("testing", "final_report_only", "2026-04-01", "2026-10-16"),
    ]


def test_evaluation_stages_without_validation_section_stay_unset() -> None:
    from evaluation.period_role import evaluation_stages

    cfg = OmegaConf.create(
        {
            "evaluation": {"stages": None},
            "data": {
                "split": {
                    "train_end": "2025-12-31",
                    "validation_start": None,
                    "test_start": "2026-01-01",
                }
            },
        }
    )

    assert evaluation_stages(cfg) == ()


def _stage_switch_cfg(run_stages: dict[str, Any] | None = None) -> DictConfig:
    evaluation: dict[str, Any] = {
        "period_role": "final_report_only",
        "stages": [
            {
                "name": "validation",
                "role": "development_validation",
                "start": "2026-01-02",
                "end": "2026-03-31",
            },
            {
                "name": "testing",
                "role": "final_report_only",
                "start": "2026-04-01",
                "end": "2026-10-16",
            },
        ],
    }
    if run_stages is not None:
        evaluation["run_stages"] = run_stages
    return OmegaConf.create(
        {
            "evaluation": evaluation,
            "data": {
                "split": {
                    "train_end": "2025-12-19",
                    "validation_start": "2026-01-02",
                    "validation_end": "2026-03-31",
                    "test_start": "2026-04-01",
                    "test_end": "2026-10-16",
                }
            },
        }
    )


def test_run_stage_switches_drop_only_the_stages_of_their_role() -> None:
    from evaluation.period_role import evaluation_stages, stage_switch_enabled

    names = [stage.name for stage in evaluation_stages(_stage_switch_cfg())]
    assert names == ["validation", "testing"]
    assert [s.name for s in evaluation_stages(_stage_switch_cfg({"validation": False}))] == [
        "testing"
    ]
    assert [s.name for s in evaluation_stages(_stage_switch_cfg({"testing": False}))] == [
        "validation"
    ]
    assert evaluation_stages(_stage_switch_cfg({"validation": False, "testing": False})) == ()
    assert stage_switch_enabled(_stage_switch_cfg(), "training") is True
    assert stage_switch_enabled(_stage_switch_cfg({"training": False}), "training") is False


def test_unknown_run_stage_switch_is_rejected() -> None:
    from evaluation.period_role import stage_switch_enabled

    with pytest.raises(ValueError, match="unknown evaluation.run_stages switch"):
        stage_switch_enabled(_stage_switch_cfg(), "fitting")
