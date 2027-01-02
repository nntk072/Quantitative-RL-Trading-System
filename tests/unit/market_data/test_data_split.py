"""Tests for date-based train/test split."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from market_data.splits import ChronologicalRole, RoleSplitCounts, split_chronological_intervals
from market_data.splits.definitions import (
    get_exposed_window_config,
    get_split_config,
    get_train_start_config,
    get_training_window_config,
    inclusive_date_exclusive_end,
    make_train_mask,
    split_bars,
    split_train_test,
)


def _make_bars(start: str, end: str, freq: str = "1D", tz: str = "Etc/GMT-3") -> pd.DataFrame:
    idx = pd.date_range(start, end, freq=freq, tz=tz)
    return pd.DataFrame({"close": np.random.rand(len(idx)), "session_id": 0}, index=idx)


def _make_feats(bars: pd.DataFrame, n_col: int = 5) -> pd.DataFrame:
    return pd.DataFrame(np.random.rand(len(bars), n_col).astype(np.float32), index=bars.index)


class TestSplitBoundaries:
    def setup_method(self):
        self.bars = pd.concat(
            [
                _make_bars("2025-01-02", "2025-12-31"),
                _make_bars("2026-01-01", "2026-06-30"),
            ]
        )
        self.feat = _make_feats(self.bars)

    def test_train_max_date(self):
        tr_b, _, _, _ = split_train_test(self.bars, self.feat, "2025-12-31", "2026-01-01")
        assert tr_b.index.max() <= pd.Timestamp("2025-12-31", tz="Etc/GMT-3") + pd.Timedelta(days=1)

    def test_test_min_date(self):
        _, te_b, _, _ = split_train_test(self.bars, self.feat, "2025-12-31", "2026-01-01")
        assert te_b.index.min() >= pd.Timestamp("2026-01-01", tz="Etc/GMT-3")

    def test_no_overlap(self):
        tr_b, te_b, _, _ = split_train_test(self.bars, self.feat, "2025-12-31", "2026-01-01")
        assert len(tr_b.index.intersection(te_b.index)) == 0

    def test_full_coverage(self):
        tr_b, te_b, _, _ = split_train_test(self.bars, self.feat, "2025-12-31", "2026-01-01")
        assert len(tr_b) + len(te_b) == len(self.bars)

    def test_feature_rows_match_bar_rows(self):
        tr_b, te_b, tr_f, te_f = split_train_test(self.bars, self.feat, "2025-12-31", "2026-01-01")
        assert len(tr_b) == len(tr_f)
        assert len(te_b) == len(te_f)
        assert tr_b.index.equals(tr_f.index)
        assert te_b.index.equals(te_f.index)


def test_empty_test_split():
    """If all data is before test_start, test split should be empty."""
    bars = _make_bars("2024-01-01", "2025-06-30")
    feat = _make_feats(bars)
    tr_b, te_b, _, _ = split_train_test(bars, feat, "2025-12-31", "2026-01-01")
    assert len(te_b) == 0
    assert len(tr_b) == len(bars)


def test_empty_train_split():
    """If all data is after train_end, train split should be empty."""
    bars = _make_bars("2026-02-01", "2026-06-30")
    feat = _make_feats(bars)
    tr_b, te_b, _, _ = split_train_test(bars, feat, "2025-12-31", "2026-01-01")
    assert len(tr_b) == 0
    assert len(te_b) == len(bars)


def test_train_start_excludes_warmup_rows_from_training():
    bars = _make_bars("2024-12-30", "2025-01-03")
    feat = _make_feats(bars)
    tr_b, te_b, tr_f, _ = split_train_test(bars, feat, "2025-12-31", "2026-01-01", "2025-01-01")
    assert tr_b.index.min() == pd.Timestamp("2025-01-01", tz="Etc/GMT-3")
    assert tr_b.index.equals(tr_f.index)
    assert te_b.empty


def test_get_split_config_reads_configured_dates_without_defaults():
    """Split dates come from data.split; a missing section raises instead of falling back."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "data": {
                "split": {
                    "train_end": "2024-06-30",
                    "test_start": "2024-07-01",
                    "test_end": "2024-08-31",
                }
            }
        }
    )
    assert get_split_config(cfg) == ("2024-06-30", "2024-07-01")
    assert get_exposed_window_config(cfg) == ("2024-07-01", "2024-08-31")
    with pytest.raises(AttributeError):
        get_split_config(None)


def test_training_window_comes_from_configured_train_start_and_end():
    """The training window is read from data.split; an unset train_start is refused."""
    cfg = OmegaConf.create(
        {
            "data": {
                "split": {
                    "train_start": "2024-12-30",
                    "train_end": "2025-12-31",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            }
        }
    )

    assert get_training_window_config(cfg) == ("2024-12-30", "2025-12-31")
    assert inclusive_date_exclusive_end("2025-12-31", None) == pd.Timestamp("2026-01-01")

    cfg.data.split.train_start = None
    with pytest.raises(ValueError, match="train_start"):
        get_training_window_config(cfg)


def test_base_config_training_window_matches_the_frozen_design():
    """The shipped configuration defines the frozen training window used by the exporters."""
    from configuration import load_config

    assert get_training_window_config(load_config()) == ("2024-12-30", "2025-12-31")


def test_m1_frequency():
    """Split should work correctly on M1 bars (not just daily)."""
    bars = pd.concat(
        [
            _make_bars("2025-12-30", "2025-12-31", freq="1min"),
            _make_bars("2026-01-01", "2026-01-02", freq="1min"),
        ]
    )
    feat = _make_feats(bars)
    tr_b, te_b, _, _ = split_train_test(bars, feat, "2025-12-31", "2026-01-01")
    assert not tr_b.empty
    assert not te_b.empty
    assert len(tr_b.index.intersection(te_b.index)) == 0


def test_split_bars_matches_split_train_test() -> None:
    bars = pd.concat(
        [
            _make_bars("2025-12-30", "2025-12-31"),
            _make_bars("2026-01-01", "2026-01-02"),
        ]
    )
    tr, te = split_bars(bars, "2025-12-31", "2026-01-01")
    tr_b, te_b, _, _ = split_train_test(bars, bars, "2025-12-31", "2026-01-01")
    assert tr.index.equals(tr_b.index)
    assert te.index.equals(te_b.index)


def test_inclusive_date_exclusive_end_uses_local_calendar_midnight() -> None:
    end = inclusive_date_exclusive_end("2025-03-09", "America/New_York")

    assert end == pd.Timestamp("2025-03-10 00:00:00", tz="America/New_York")
    assert end - pd.Timestamp("2025-03-09 00:00:00", tz="America/New_York") == pd.Timedelta(
        hours=23
    )


def test_inclusive_date_end_interprets_ftmo_source_clock() -> None:
    end = inclusive_date_exclusive_end(
        "2025-07-01", "Etc/GMT-3", source_clock_model="ftmo_mt5_us_dst"
    )

    assert end == pd.Timestamp("2025-07-01 21:00:00", tz="UTC")


def test_optional_train_start_config_treats_missing_and_blank_as_unset() -> None:
    assert get_train_start_config(None) is None
    assert (
        get_train_start_config(OmegaConf.create({"data": {"split": {"train_start": "   "}}}))
        is None
    )
    assert (
        get_train_start_config(OmegaConf.create({"data": {"split": {"train_start": "2025-01-01"}}}))
        == "2025-01-01"
    )


def test_inclusive_train_end_keeps_subsecond_rows_and_excludes_next_midnight() -> None:
    index = pd.DatetimeIndex(
        [
            "2025-12-31 23:59:59.999999999+00:00",
            "2026-01-01 00:00:00+00:00",
        ]
    )
    bars = pd.DataFrame({"close": [1.0, 2.0]}, index=index)

    train, test, _, _ = split_train_test(bars, bars, "2025-12-31", "2026-01-01")
    mask = make_train_mask(index, "2025-12-31")

    assert train.index.equals(index[:1])
    assert test.index.equals(index[1:])
    assert mask.tolist() == [True, False]


def test_inclusive_train_end_uses_local_calendar_day_across_dst() -> None:
    index = pd.DatetimeIndex(
        [
            "2025-03-08 23:59:59.999999999-05:00",
            "2025-03-09 00:00:00-05:00",
        ]
    ).tz_convert("America/New_York")
    bars = pd.DataFrame({"close": [1.0, 2.0]}, index=index)

    train, test, _, _ = split_train_test(bars, bars, "2025-03-08", "2025-03-09")
    mask = make_train_mask(index, "2025-03-08")

    assert train.index.equals(index[:1])
    assert test.index.equals(index[1:])
    assert mask.tolist() == [True, False]


def test_split_converts_aware_boundaries_to_index_timezone() -> None:
    index = pd.DatetimeIndex(
        [
            "2025-01-01 00:00:00-05:00",
            "2025-01-01 23:59:59.999999999-05:00",
            "2025-01-02 00:00:00-05:00",
        ]
    ).tz_convert("America/New_York")
    bars = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=index)

    train, test, _, _ = split_train_test(
        bars,
        bars,
        train_end="2025-01-01T19:00:00-05:00",
        test_start="2025-01-02T00:00:00-05:00",
    )

    assert train.index.equals(index[:2])
    assert test.index.equals(index[2:])
    assert inclusive_date_exclusive_end("2025-01-01T23:00:00-05:00", "UTC") == pd.Timestamp(
        "2025-01-03 00:00:00", tz="UTC"
    )


def test_chronological_interval_split_reports_all_dispositions_and_counts() -> None:
    roles = (
        ChronologicalRole("fit", "2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z"),
        ChronologicalRole("validation", "2025-02-10T00:00:00Z", "2025-03-01T00:00:00Z"),
    )
    decisions = (
        "2024-12-31T23:00:00Z",  # causal context
        "2025-01-01T00:00:00Z",  # included at role start
        "2025-01-31T23:00:00Z",  # crosses fit boundary
        "2025-01-15T00:00:00Z",  # unknown outcome end
        "2025-02-01T00:00:00Z",  # gap is outside every role
        "2025-02-10T00:00:00Z",  # included at validation start
        "2025-02-28T23:00:00Z",  # crosses validation boundary
        "2025-03-01T00:00:00Z",  # half-open end
    )
    ends = (
        None,
        "2025-01-31T23:59:00Z",
        "2025-02-02T00:00:00Z",
        None,
        None,
        "2025-02-28T23:59:00Z",
        "2025-03-02T00:00:00Z",
        None,
    )

    result = split_chronological_intervals(decisions, ends, roles)

    assert [item.status for item in result.assignments] == [
        "pre_context",
        "included",
        "purged",
        "censored_unknown_end",
        "outside_window",
        "included",
        "purged",
        "outside_window",
    ]
    assert result.assignments[1].role == "fit"
    assert result.assignments[5].role == "validation"
    assert result.pre_context == 1
    assert result.outside_window == 2
    assert result.role_counts == (
        RoleSplitCounts("fit", included=1, purged=1, censored_unknown_end=1),
        RoleSplitCounts("validation", included=1, purged=1, censored_unknown_end=0),
    )
    manifest: Any = result.to_manifest()
    assert manifest["roles"][0]["start_utc"] == "2025-01-01T00:00:00+00:00"
    assert manifest["counts"]["purged"] == 2


def test_interval_split_manifest_fingerprints_stable_sample_id_assignments() -> None:
    result = split_chronological_intervals(
        ["2025-01-02T00:00:00Z", "2025-02-02T00:00:00Z"],
        ["2025-01-03T00:00:00Z", "2025-02-03T00:00:00Z"],
        [ChronologicalRole("fit", "2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z")],
    )

    first: Any = result.to_manifest(sample_ids=["candidate-a", "candidate-b"])
    repeated = result.to_manifest(sample_ids=["candidate-a", "candidate-b"])
    reordered_ids = result.to_manifest(sample_ids=["candidate-b", "candidate-a"])

    assert first["assignments"][0]["sample_id"] == "candidate-a"
    assert first["assignments"][1]["sample_id"] == "candidate-b"
    assert first["content_sha256"] == repeated["content_sha256"]
    assert first["content_sha256"] != reordered_ids["content_sha256"]


def test_interval_split_rejects_empty_roles_duplicate_names_and_invalid_timestamps() -> None:
    with pytest.raises(ValueError, match="at least one chronological role is required"):
        split_chronological_intervals(["2025-01-02T00:00:00Z"], [None], [])
    with pytest.raises(ValueError, match="role names must be non-empty and unique"):
        split_chronological_intervals(
            ["2025-01-02T00:00:00Z"],
            [None],
            [
                ChronologicalRole("fit", "2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z"),
                ChronologicalRole("fit", "2025-02-01T00:00:00Z", "2025-03-01T00:00:00Z"),
            ],
        )
    with pytest.raises(ValueError, match="valid timezone-aware timestamp"):
        split_chronological_intervals(
            ["not-a-timestamp"],
            [None],
            [ChronologicalRole("fit", "2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z")],
        )


def test_interval_split_manifest_rejects_missing_or_duplicate_sample_ids() -> None:
    result = split_chronological_intervals(
        ["2025-01-02T00:00:00Z"],
        ["2025-01-03T00:00:00Z"],
        [ChronologicalRole("fit", "2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z")],
    )

    with pytest.raises(ValueError, match="one unique non-empty sample ID"):
        result.to_manifest(sample_ids=[])
    with pytest.raises(ValueError, match="one unique non-empty sample ID"):
        result.to_manifest(sample_ids=[""])
    with pytest.raises(ValueError, match="one unique non-empty sample ID"):
        result.to_manifest(sample_ids=["candidate-a", "candidate-a"])


def test_chronological_interval_split_purges_outcome_at_exclusive_boundary() -> None:
    roles = (
        ChronologicalRole("fit", "2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z"),
        ChronologicalRole("report", "2025-02-01T00:00:00Z", "2025-03-01T00:00:00Z"),
    )
    result = split_chronological_intervals(
        ["2025-02-01T02:00:00+02:00"],
        ["2025-03-01T00:00:00Z"],
        roles,
    )

    assert result.assignments[0].role == "report"
    assert result.assignments[0].status == "purged"


def test_chronological_interval_split_rejects_invalid_timestamp_contracts() -> None:
    role = ChronologicalRole("fit", "2025-01-01T00:00:00Z", "2025-02-01T00:00:00Z")
    with pytest.raises(ValueError, match="equal lengths"):
        split_chronological_intervals(["2025-01-02T00:00:00Z"], [], [role])
    with pytest.raises(ValueError, match="timezone-aware"):
        split_chronological_intervals(["2025-01-02"], [None], [role])
    with pytest.raises(ValueError, match="must not precede"):
        split_chronological_intervals(["2025-01-02T00:00:00Z"], ["2025-01-01T00:00:00Z"], [role])
    with pytest.raises(ValueError, match="timezone-aware"):
        split_chronological_intervals(
            ["2025-01-02T00:00:00Z"],
            [None],
            [ChronologicalRole("fit", "2025-01-01", "2025-02-01")],
        )
    with pytest.raises(ValueError, match="chronologically non-overlapping"):
        split_chronological_intervals(
            [],
            [],
            [
                role,
                ChronologicalRole("overlap", "2025-01-31T00:00:00Z", "2025-02-02T00:00:00Z"),
            ],
        )


def test_slice_window_keeps_local_calendar_dates_inclusive() -> None:
    import pandas as pd

    from market_data.splits.definitions import slice_window

    index = pd.date_range("2026-03-31 22:00", "2026-04-02 02:00", freq="1h", tz="Europe/Helsinki")
    frame = pd.DataFrame({"x": range(len(index))}, index=index)

    window = slice_window(frame, "2026-04-01", "2026-04-01")

    assert window.index.min() == pd.Timestamp("2026-04-01 00:00", tz="Europe/Helsinki")
    assert window.index.max() == pd.Timestamp("2026-04-01 23:00", tz="Europe/Helsinki")
    assert len(window) == 24
