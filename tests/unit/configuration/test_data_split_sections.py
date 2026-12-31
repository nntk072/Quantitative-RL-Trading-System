from __future__ import annotations

from configuration.configuration_loader import load_config
from evaluation.period_role import evaluation_stages


def test_default_config_declares_training_validation_and_testing_datasets() -> None:
    cfg = load_config()

    assert {"training", "validation", "testing"} <= set(cfg.data.datasets)
    assert cfg.data.datasets.training.end_date == cfg.data.split.train_end
    assert cfg.data.datasets.validation.start_date == cfg.data.split.validation_start
    assert cfg.data.datasets.validation.end_date == cfg.data.split.validation_end
    assert cfg.data.datasets.testing.start_date == cfg.data.split.test_start


def test_validation_and_testing_stages_come_from_their_split_sections() -> None:
    cfg = load_config(
        overrides=[
            "data.split.validation_start=2026-01-02",
            "data.split.validation_end=2026-03-31",
            "data.split.test_start=2026-04-01",
            "data.split.test_end=2026-10-16",
        ]
    )

    assert cfg.data.datasets.validation.start_date == "2026-01-02"
    assert cfg.data.datasets.validation.end_date == "2026-03-31"
    stages = evaluation_stages(cfg)
    assert [(s.name, s.role, s.start, s.end) for s in stages] == [
        ("validation", "development_validation", "2026-01-02", "2026-03-31"),
        ("testing", "final_report_only", "2026-04-01", "2026-10-16"),
    ]
