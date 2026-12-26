from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest
from omegaconf import OmegaConf

from features import (
    FuturesFeatureIdentity,
    InputSchema,
    InputView,
    build_features,
    input_view_from_frame,
)
from features.pipeline.feature_cache_identity import feature_cache_content_hash, feature_cache_path
from market_data.futures.calendar import VenueCalendar, VenueCalendarRevision, VenueSession
from market_data.futures.rollover import CalendarRollRule


def _identity() -> FuturesFeatureIdentity:
    return FuturesFeatureIdentity(
        contract_mapping_sha256="a" * 64,
        calendar_revision_sha256="b" * 64,
        roll_rule_id="fixture:calendar-roll.v1",
        roll_rule_sha256="c" * 64,
        roll_ledger_sha256="d" * 64,
    )


def _bars() -> pd.DataFrame:
    return pd.DataFrame(
        {"close": [100.0, 101.0]},
        index=pd.DatetimeIndex(["2026-01-05 10:00", "2026-01-05 10:01"], tz="UTC"),
    )


def test_futures_mapping_calendar_rule_and_ledger_invalidate_feature_cache() -> None:
    bars = _bars()
    identity = _identity()
    changed = replace(identity, roll_ledger_sha256="e" * 64)

    original_hash = feature_cache_content_hash(
        None, bars, futures_identity=identity, asset_class="futures"
    )
    changed_hash = feature_cache_content_hash(
        None, bars, futures_identity=changed, asset_class="futures"
    )
    original_path = feature_cache_path(
        Path("cache"), "TEST", None, bars, futures_identity=identity, asset_class="futures"
    )
    changed_path = feature_cache_path(
        Path("cache"), "TEST", None, bars, futures_identity=changed, asset_class="futures"
    )

    assert original_hash != changed_hash
    assert original_path != changed_path
    assert (
        feature_cache_content_hash(None, bars, futures_identity=identity, asset_class="futures")
        == original_hash
    )
    for changed_identity in (
        replace(identity, contract_mapping_sha256="e" * 64),
        replace(identity, calendar_revision_sha256="e" * 64),
        replace(identity, roll_rule_id="fixture:calendar-roll.v2"),
        replace(identity, roll_rule_sha256="e" * 64),
        replace(identity, roll_ledger_sha256="e" * 64),
    ):
        assert (
            feature_cache_content_hash(
                None,
                bars,
                futures_identity=changed_identity,
                asset_class="futures",
            )
            != original_hash
        )


def test_futures_source_availability_and_completeness_invalidate_feature_cache() -> None:
    bars = _bars()
    identity = _identity()
    available_at = pd.Series(bars.index + pd.Timedelta(minutes=1), index=bars.index)
    complete = pd.Series([True, True], index=bars.index)
    original_hash = feature_cache_content_hash(
        None,
        bars,
        futures_identity=identity,
        asset_class="futures",
        timeframe_available_at={"M5": available_at},
        timeframe_source_complete={"M5": complete},
    )
    delayed_hash = feature_cache_content_hash(
        None,
        bars,
        futures_identity=identity,
        asset_class="futures",
        timeframe_available_at={"M5": available_at + pd.Timedelta(minutes=1)},
        timeframe_source_complete={"M5": complete},
    )
    incomplete_hash = feature_cache_content_hash(
        None,
        bars,
        futures_identity=identity,
        asset_class="futures",
        timeframe_available_at={"M5": available_at},
        timeframe_source_complete={"M5": pd.Series([True, False], index=bars.index)},
    )
    original_path = feature_cache_path(
        Path("cache"),
        "TEST",
        None,
        bars,
        futures_identity=identity,
        asset_class="futures",
        timeframe_available_at={"M5": available_at},
        timeframe_source_complete={"M5": complete},
    )

    assert len({original_hash, delayed_hash, incomplete_hash}) == 3
    assert original_path.name.endswith(f"_{original_hash}.parquet")


def test_input_view_dataset_identity_includes_futures_transformation_identity() -> None:
    identity = _identity()
    schema = InputSchema("fixture-close", "v1", "raw_market", ("close",), asset_class="futures")
    view = input_view_from_frame(
        _bars(),
        dataset_id="fixture-dataset",
        schema=schema,
        futures_identity=identity,
    )

    assert view.dataset_id == f"fixture-dataset:futures:{identity.content_sha256}"
    assert view.values == ((100.0,), (101.0,))


def test_futures_feature_inputs_fail_closed_without_identity() -> None:
    bars = _bars()
    schema = InputSchema("fixture-close", "v1", "raw_market", ("close",), asset_class="futures")

    with pytest.raises(ValueError, match="requires futures_identity"):
        feature_cache_content_hash(None, bars, asset_class="futures")
    with pytest.raises(ValueError, match="requires futures_identity"):
        feature_cache_path(Path("cache"), "TEST", None, bars, asset_class="futures")
    with pytest.raises(ValueError, match="require a valid futures_identity"):
        build_features(bars, asset_class="futures")
    with pytest.raises(ValueError, match="futures input views require"):
        input_view_from_frame(bars, dataset_id="fixture-dataset", schema=schema)
    with pytest.raises(ValueError, match="futures input views require"):
        InputView(schema=schema, dataset_id="fixture-dataset", values=((100.0,),))

    assert feature_cache_content_hash(None, bars)
    futures_cfg = OmegaConf.create({"data": {"asset_class": "futures"}})
    with pytest.raises(ValueError, match="requires futures_identity"):
        feature_cache_content_hash(futures_cfg, bars, asset_class="futures")
    with pytest.raises(ValueError, match="require a valid futures_identity"):
        build_features(bars, cfg=futures_cfg)
    with pytest.raises(ValueError, match="asset_class must match"):
        feature_cache_content_hash(futures_cfg, bars, asset_class="non_futures")
    legacy_schema = InputSchema("legacy-close", "v1", "raw_market", ("close",))
    legacy_view = input_view_from_frame(bars, dataset_id="legacy-dataset", schema=legacy_schema)
    assert legacy_view.dataset_id == "legacy-dataset"
    with pytest.raises(ValueError, match="requires a futures input schema"):
        input_view_from_frame(
            bars,
            dataset_id="legacy-dataset",
            schema=legacy_schema,
            futures_identity=_identity(),
        )
    with pytest.raises(ValueError, match="requires asset_class='futures'"):
        feature_cache_content_hash(None, bars, futures_identity=_identity())


@pytest.mark.parametrize(
    ("configured_asset_class", "requested_asset_class"),
    [("futures", "non_futures"), ("non_futures", "futures")],
)
def test_build_features_refuses_asset_class_that_conflicts_with_config(
    configured_asset_class: str, requested_asset_class: Literal["futures", "non_futures"]
) -> None:
    cfg = OmegaConf.create({"data": {"asset_class": configured_asset_class}})
    futures_identity = _identity() if requested_asset_class == "futures" else None

    with pytest.raises(ValueError, match="asset_class must match configured data.asset_class"):
        build_features(
            _bars(),
            cfg=cfg,
            asset_class=requested_asset_class,
            futures_identity=futures_identity,
        )


def test_future_unpublished_calendar_revision_does_not_change_as_of_identity() -> None:
    old_revision = _calendar_revision("r1", published_at_ns=1_000, close_ns=21_000)
    later_revision = _calendar_revision("r2", published_at_ns=15_000, close_ns=18_000)
    original_calendar = VenueCalendar((old_revision,))
    appended_calendar = VenueCalendar((old_revision, later_revision))
    rule = CalendarRollRule(
        rule_id="fixture:calendar-roll.v1",
        decision_lead_ns=10_000,
        delivery_buffer_ns=1_000,
    )

    original_identity = FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256="a" * 64,
        resolved_session=original_calendar.resolve_session("1970-01-01", as_of_ns=10_000),
        roll_rule=rule,
        roll_ledger_sha256="d" * 64,
    )
    appended_identity = FuturesFeatureIdentity.from_resolved_session(
        contract_mapping_sha256="a" * 64,
        resolved_session=appended_calendar.resolve_session("1970-01-01", as_of_ns=10_000),
        roll_rule=rule,
        roll_ledger_sha256="d" * 64,
    )

    assert original_calendar.content_sha256 != appended_calendar.content_sha256
    assert original_identity.calendar_revision_sha256 == old_revision.content_sha256
    assert appended_identity.calendar_revision_sha256 != appended_calendar.content_sha256
    assert appended_identity == original_identity


def test_identity_metadata_preserves_exact_components() -> None:
    identity = _identity()

    assert identity.to_metadata() == {
        "contract_mapping_sha256": "a" * 64,
        "calendar_revision_sha256": "b" * 64,
        "roll_rule_id": "fixture:calendar-roll.v1",
        "roll_rule_sha256": "c" * 64,
        "roll_ledger_sha256": "d" * 64,
        "content_sha256": identity.content_sha256,
    }


def _calendar_revision(
    revision_id: str,
    *,
    published_at_ns: int,
    close_ns: int,
) -> VenueCalendarRevision:
    return VenueCalendarRevision(
        calendar_id="FIXTURE.venue.v1",
        timezone_id="UTC",
        revision_id=revision_id,
        source_ref=f"fixture:{revision_id}",
        source_sha256="e" * 64,
        published_at_ns=published_at_ns,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-02",
        sessions=(VenueSession("1970-01-01", 10_000, close_ns),),
    )
