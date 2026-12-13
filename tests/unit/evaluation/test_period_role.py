from __future__ import annotations

import pytest
from omegaconf import OmegaConf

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
