from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import experiments.runs.execution as execution
from experiments.runs.execution import (
    experiment_run_config_override_lines,
    load_experiment_run_data_profile,
    normalize_experiment_run_config_overrides,
    normalize_experiment_run_split,
)
from market_data.splits.definitions import make_train_mask


def test_experiment_run_policy_overrides_are_sorted_and_shell_safe() -> None:
    values = normalize_experiment_run_config_overrides(
        {
            "ftmo.trailing_dd_limit": 0.0,
            "ftmo.daily_loss_limit": 5000.0,
            "env.peak_trailing_dd_limit": 0.0,
            "env.data_source": "frames",
            "data.feature_cache_mode": "memory_only",
            "enabled": False,
        }
    )

    assert list(values) == [
        "data.feature_cache_mode",
        "enabled",
        "env.data_source",
        "env.peak_trailing_dd_limit",
        "ftmo.daily_loss_limit",
        "ftmo.trailing_dd_limit",
    ]
    assert experiment_run_config_override_lines(values).splitlines() == [
        "data.feature_cache_mode=memory_only",
        "enabled=false",
        "env.data_source=frames",
        "env.peak_trailing_dd_limit=0.0",
        "ftmo.daily_loss_limit=5000.0",
        "ftmo.trailing_dd_limit=0.0",
    ]


def test_experiment_run_accepts_registered_reward_and_vector_backend_overrides() -> None:
    values = normalize_experiment_run_config_overrides(
        {
            "env.reward_mode": "equity_log_growth",
            "env.vector_backend": "serial",
        }
    )

    assert values == {
        "env.reward_mode": "equity_log_growth",
        "env.vector_backend": "serial",
    }
    assert experiment_run_config_override_lines(values).splitlines() == [
        "env.reward_mode=equity_log_growth",
        "env.vector_backend=serial",
    ]
    from configuration import load_config

    cfg = load_config(experiment_run_config_override_lines(values).splitlines())
    assert cfg.env.reward_mode == "equity_log_growth"
    assert cfg.env.vector_backend == "serial"


def test_experiment_run_accepts_registered_quote_gap_anchors() -> None:
    anchors = {"US100.cash": ["2025-02-07T15:00:00+00:00"]}
    values = normalize_experiment_run_config_overrides(
        {"execution.approved_no_fill_quote_anchors": anchors}
    )

    assert values == {"execution.approved_no_fill_quote_anchors": anchors}
    lines = experiment_run_config_override_lines(values)
    from configuration import load_config

    cfg = load_config(lines.splitlines())
    assert cfg.execution.approved_no_fill_quote_anchors["US100.cash"] == anchors["US100.cash"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("env.reward_mode", "unknown"),
        ("env.vector_backend", "remote"),
    ],
)
def test_experiment_run_rejects_unknown_reward_and_vector_backend_values(
    key: str, value: str
) -> None:
    with pytest.raises(ValueError):
        normalize_experiment_run_config_overrides({key: value})


def test_missing_config_override_mapping_means_no_overrides() -> None:
    assert normalize_experiment_run_config_overrides(None) == {}


def test_experiment_run_accepts_a_repository_relative_prebuilt_feature_cache() -> None:
    values = normalize_experiment_run_config_overrides(
        {"data.prebuilt_feature_cache": "cache/normal/US100_features.parquet"}
    )
    assert values == {"data.prebuilt_feature_cache": "cache/normal/US100_features.parquet"}
    assert experiment_run_config_override_lines(values) == (
        "data.prebuilt_feature_cache=cache/normal/US100_features.parquet"
    )


def test_experiment_run_accepts_pinned_read_only_feature_cache() -> None:
    parquet_sha256 = "a" * 64
    normalization_sha256 = "b" * 64
    values = normalize_experiment_run_config_overrides(
        {
            "data.feature_cache_mode": "read_only",
            "data.prebuilt_feature_cache": "cache/v49/features.parquet",
            "data.prebuilt_feature_cache_sha256": parquet_sha256,
            "data.prebuilt_feature_normalization_sha256": normalization_sha256,
        }
    )

    assert values["data.feature_cache_mode"] == "read_only"
    assert values["data.prebuilt_feature_cache_sha256"] == parquet_sha256
    assert values["data.prebuilt_feature_normalization_sha256"] == normalization_sha256
    lines = experiment_run_config_override_lines(values)
    from configuration import load_config

    cfg = load_config(lines.splitlines())
    assert cfg.data.feature_cache_mode == "read_only"
    assert cfg.data.prebuilt_feature_cache_sha256 == parquet_sha256
    assert cfg.data.prebuilt_feature_normalization_sha256 == normalization_sha256


def test_experiment_run_can_keep_causal_context_outside_fit_dates() -> None:
    values = normalize_experiment_run_config_overrides(
        {
            "data.split.train_start": "2025-01-02",
            "data.datasets.training.start_date": "2024-12-30",
        }
    )

    assert values == {
        "data.datasets.training.start_date": "2024-12-30",
        "data.split.train_start": "2025-01-02",
    }
    from configuration import load_config

    cfg = load_config(experiment_run_config_override_lines(values).splitlines())
    assert str(cfg.data.datasets.training.start_date) == "2024-12-30"
    assert str(cfg.data.split.train_start) == "2025-01-02"
    context_index = pd.DatetimeIndex(
        ["2024-12-30 00:00", "2025-01-01 00:00", "2025-01-02 00:00"],
        tz="Europe/Helsinki",
    )
    fit_mask = make_train_mask(
        context_index,
        train_end=str(cfg.data.split.train_end),
        train_start=str(cfg.data.split.train_start),
    )
    assert fit_mask.tolist() == [False, False, True]


def test_experiment_run_can_give_validation_its_own_source_start() -> None:
    values = normalize_experiment_run_config_overrides(
        {
            "data.datasets.validation.start_date": "2025-12-20",
            "data.datasets.testing.start_date": "2026-04-01",
        }
    )

    assert values["data.datasets.validation.start_date"] == "2025-12-20"
    assert values["data.datasets.testing.start_date"] == "2026-04-01"


def test_experiment_run_can_start_validation_source_before_decisions() -> None:
    values = normalize_experiment_run_config_overrides(
        {
            "data.datasets.testing.start_date": "2025-10-18",
            "data.split.test_start": "2026-01-01",
            "data.split.test_end": "2026-10-16",
            "evaluation.period_role": "development_validation",
            "evaluation.development_start": "2025-10-27",
            "evaluation.development_end": "2025-12-23",
        }
    )

    assert values["data.datasets.testing.start_date"] == "2025-10-18"
    assert values["data.split.test_start"] == "2026-01-01"
    assert values["data.split.test_end"] == "2026-10-16"
    assert values["evaluation.period_role"] == "development_validation"
    assert values["evaluation.development_start"] == "2025-10-27"
    assert values["evaluation.development_end"] == "2025-12-23"


def test_experiment_run_serializes_flat_list_overrides_for_config_loader() -> None:
    values = normalize_experiment_run_config_overrides({"features.ema_periods": [9, 21, 50, 200]})

    assert experiment_run_config_override_lines(values) == ("features.ema_periods=[9,21,50,200]")
    from configuration import load_config

    cfg = load_config(experiment_run_config_override_lines(values).splitlines())
    assert cfg.features.ema_periods == [9, 21, 50, 200]


def test_list_override_round_trips_through_the_canonical_config_loader() -> None:
    from configuration import load_config

    values = normalize_experiment_run_config_overrides({"features.ema_periods": [9, 21, 50, 200]})
    config_override_lines = experiment_run_config_override_lines(values).splitlines()
    cfg = load_config(config_override_lines)

    assert values["features.ema_periods"] == [9, 21, 50, 200]
    assert cfg.features.ema_periods == [9, 21, 50, 200]


@pytest.mark.parametrize(
    "value",
    [
        ["ftmo.trailing_dd_limit=0"],
        {"bad key": 0},
        {"ftmo.trailing_dd_limit": float("nan")},
        {"ftmo.trailing_dd_limit": "0"},
        {"data.prebuilt_feature_cache": "/tmp/features.parquet"},
        {"data.prebuilt_feature_cache": "cache/../outside.parquet"},
        {"data.price_discretization.rounding": "  "},
        {"data.feature_cache_mode": "cache"},
        {"data.prebuilt_feature_cache_sha256": "not-a-sha256"},
        {"data.datasets.training.start_date": "2025-13-40"},
        {"data.datasets.testing.start_date": "2025/10/18"},
        {"env.data_source": "bundle-cache"},
        {"features.ema_periods": [[9, 21], 50]},
        {"features.ema_periods": [9, float("inf")]},
    ],
)
def test_experiment_run_policy_override_validation_rejects_unsupported_values(
    value: object,
) -> None:
    with pytest.raises(ValueError):
        normalize_experiment_run_config_overrides(value)


def test_missing_data_profile_means_no_profile_overrides() -> None:
    assert load_experiment_run_data_profile(None) == {}


def test_memory_only_data_mode_is_available_to_reusable_run_profiles() -> None:
    assert load_experiment_run_data_profile("config/data_modes/memory_only.yaml") == {
        "data.feature_cache_mode": "memory_only"
    }


def test_experiment_run_split_accepts_the_complete_base_date_schema() -> None:
    base_split = {
        "train_start": "2024-12-30",
        "train_end": "2025-12-31",
        "test_start": "2026-01-01",
        "test_end": "2026-10-16",
    }
    run_split = {
        "train_start": "2025-01-02",
        "train_end": "2025-10-17",
        "test_start": "2025-10-27",
        "test_end": "2025-12-23",
    }

    assert normalize_experiment_run_split(run_split, base_split) == run_split


def test_experiment_run_split_accepts_validation_window_or_null() -> None:
    base_split = {
        "train_start": "2024-12-30",
        "train_end": "2025-12-31",
        "validation_start": None,
        "validation_end": None,
        "test_start": "2026-01-01",
        "test_end": "2026-10-16",
    }
    run_split = {
        "train_start": "2025-01-02",
        "train_end": "2025-12-19",
        "validation_start": "2026-01-02",
        "validation_end": "2026-03-31",
        "test_start": "2026-04-01",
        "test_end": "2026-10-16",
    }

    assert normalize_experiment_run_split(run_split, base_split) == run_split
    assert normalize_experiment_run_split(
        {**run_split, "validation_start": None, "validation_end": None}, base_split
    ) == {**run_split, "validation_start": None, "validation_end": None}


def test_data_profile_flattens_allowed_nested_data_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    profile_path = repository / "config" / "data_modes" / "normal.yaml"
    profile_path.parent.mkdir(parents=True)
    profile_path.write_text(
        "profile: normal\n"
        "data:\n"
        "  cache_dir: cache/normal\n"
        "  datasets:\n"
        "    training:\n"
        "      raw_dir: data/training\n"
        "    testing:\n"
        "      raw_dir: data/testing\n"
        "  price_discretization:\n"
        "    enabled: true\n"
        "    increment: 0.25\n"
        "    rounding: nearest\n"
        "  feature_cache_mode: memory_only\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "ROOT", repository)

    overrides = load_experiment_run_data_profile("config/data_modes/normal.yaml")

    assert overrides == {
        "data.cache_dir": "cache/normal",
        "data.datasets.testing.raw_dir": "data/testing",
        "data.datasets.training.raw_dir": "data/training",
        "data.feature_cache_mode": "memory_only",
        "data.price_discretization.enabled": True,
        "data.price_discretization.increment": 0.25,
        "data.price_discretization.rounding": "nearest",
    }


@pytest.mark.parametrize("profile", [0, "", "  "])
def test_data_profile_requires_a_nonempty_relative_path(profile: object) -> None:
    with pytest.raises(ValueError, match="data_profile must be a relative YAML path"):
        load_experiment_run_data_profile(profile)


@pytest.mark.parametrize(
    ("profile", "message"),
    [
        ("../../outside.yaml", "must stay inside the repository"),
        ("config/research/profile.yaml", "must be a YAML file under config/data_modes"),
        ("config/data_modes/profile.json", "must be a YAML file under config/data_modes"),
    ],
)
def test_data_profile_rejects_escape_and_non_profile_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str, message: str
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    monkeypatch.setattr(execution, "ROOT", repository)

    with pytest.raises(ValueError, match=message):
        load_experiment_run_data_profile(profile)


@pytest.mark.parametrize(
    "contents",
    [
        "profile: other\ndata: {}\n",
        "profile: valid\ndata: []\n",
    ],
)
def test_data_profile_rejects_mismatched_identity_or_nonmapping_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contents: str
) -> None:
    repository = tmp_path / "repo"
    profile_path = repository / "config" / "data_modes" / "valid.yaml"
    profile_path.parent.mkdir(parents=True)
    profile_path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(execution, "ROOT", repository)

    with pytest.raises(ValueError, match="must contain a data mapping"):
        load_experiment_run_data_profile("config/data_modes/valid.yaml")


def test_data_profile_rejects_unapproved_flattened_data_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    profile_path = repository / "config" / "data_modes" / "normal.yaml"
    profile_path.parent.mkdir(parents=True)
    profile_path.write_text(
        "profile: normal\ndata:\n  execution:\n    block_overnight: false\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "ROOT", repository)

    with pytest.raises(ValueError, match="contains unsupported data settings"):
        load_experiment_run_data_profile("config/data_modes/normal.yaml")


@pytest.mark.parametrize(
    ("filename", "contents"),
    [("missing.yaml", None), ("broken.yaml", "profile: [unterminated\n")],
)
def test_data_profile_reports_missing_or_malformed_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    contents: str | None,
) -> None:
    repository = tmp_path / "repo"
    profile_dir = repository / "config" / "data_modes"
    profile_dir.mkdir(parents=True)
    if contents is not None:
        (profile_dir / filename).write_text(contents, encoding="utf-8")
    monkeypatch.setattr(execution, "ROOT", repository)

    with pytest.raises(ValueError, match="cannot load experiment run data profile"):
        load_experiment_run_data_profile(f"config/data_modes/{filename}")


@pytest.mark.parametrize(
    ("anchors", "message"),
    [
        ({"": []}, "map symbols to timestamp lists"),
        ({"US100": [42]}, "timestamps must be strings"),
        ({"US100": ["not-a-timestamp"]}, "timestamps must be ISO datetimes"),
        ({"US100": ["2025-02-07T15:00:00"]}, "timestamps must include a timezone"),
    ],
)
def test_quote_gap_anchors_require_symbol_and_timezone_aware_timestamps(
    anchors: dict[str, list[object]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        normalize_experiment_run_config_overrides(
            {"execution.approved_no_fill_quote_anchors": anchors}
        )


def test_registered_dates_must_use_canonical_dashes() -> None:
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        normalize_experiment_run_config_overrides({"data.datasets.training.start_date": "20260105"})
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        normalize_experiment_run_split({"train_start": "20260105"}, {"train_start": "2025-01-05"})
