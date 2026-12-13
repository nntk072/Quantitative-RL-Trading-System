from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from features.pipeline.observation_audit import (
    ObservationGates,
    evaluate_observation_gates,
    observation_scale_table,
)


def _masks(rows: int = 20) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    train = np.arange(rows) < rows // 2
    return train, ~train


def test_statistics_use_training_rows_for_the_median_and_dev_rows_for_the_rest() -> None:
    train, dev = _masks()
    obs = pd.DataFrame({"x": np.where(train, 1.0, 9.0)})
    table = observation_scale_table(obs, train, dev)
    row = table.iloc[0]
    assert row["train_median_abs"] == pytest.approx(1.0)
    assert row["dev_max_abs"] == pytest.approx(9.0)


def test_forbidden_column_fails_the_forbidden_gate() -> None:
    train, dev = _masks()
    obs = pd.DataFrame({"tod_cos": np.full(20, 0.5), "vwap_20": np.full(20, 0.5)})
    verdict = evaluate_observation_gates(observation_scale_table(obs, train, dev))
    assert verdict["forbidden_columns"] == ["vwap_20"]
    assert verdict["gates"]["no_forbidden_column"] is False
    assert verdict["all_gates_pass"] is False


def test_raw_price_level_fails_the_raw_scale_gate() -> None:
    train, dev = _masks()
    obs = pd.DataFrame({"close_level": np.full(20, 25000.0), "tod_cos": np.full(20, 0.5)})
    verdict = evaluate_observation_gates(observation_scale_table(obs, train, dev))
    assert verdict["raw_scale_columns"] == ["close_level"]
    assert verdict["gates"]["no_raw_scale_column"] is False


def test_one_column_holding_most_of_the_norm_fails_the_dominance_gate() -> None:
    train, dev = _masks()
    obs = pd.DataFrame({"big": np.full(20, 10.0), "small": np.full(20, 0.1)})
    verdict = evaluate_observation_gates(observation_scale_table(obs, train, dev))
    assert verdict["top_dev_sq_share_column"] == "big"
    assert verdict["gates"]["no_dominant_column"] is False


def test_evenly_scaled_observation_passes_all_gates() -> None:
    train, dev = _masks()
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({f"f{i}": rng.normal(size=20) for i in range(40)})
    verdict = evaluate_observation_gates(observation_scale_table(obs, train, dev))
    assert verdict["all_gates_pass"] is True
    assert verdict["forbidden_columns"] == []


def test_overlapping_masks_are_refused() -> None:
    train, _ = _masks()
    obs = pd.DataFrame({"x": np.zeros(20)})
    with pytest.raises(ValueError, match="must not overlap"):
        observation_scale_table(obs, train, train)


def test_custom_forbidden_fragment_is_honoured() -> None:
    train, dev = _masks()
    obs = pd.DataFrame({"legacy_flag": np.full(20, 0.5)})
    table = observation_scale_table(obs, train, dev)
    verdict = evaluate_observation_gates(table, ObservationGates(forbidden_substrings=("legacy",)))
    assert verdict["forbidden_columns"] == ["legacy_flag"]
