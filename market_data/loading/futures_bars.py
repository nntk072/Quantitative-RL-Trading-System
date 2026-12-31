"""Verified reader for immutable, exact-tick futures minute-bar datasets."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from market_data.futures.rollover import (
    FuturesFeatureIdentity,
    RollOpportunityCompletenessWitness,
)
from market_data.futures.specs import InstrumentMaster
from market_data.partitioned_bars import ResolvedDataset, resolve_dataset, verify_dataset


@dataclass(frozen=True, slots=True)
class VerifiedFuturesMinuteBars:
    """Manifest-verified futures bars and the identities used to read them.

    Attributes:
        dataset: Resolved manifest whose listed partitions passed content verification.
        manifest_sha256: Digest naming the exact immutable manifest bytes.
        futures_feature_identity: Calendar, contract mapping, roll rule, and roll ledger identity
            recorded by the dataset manifest.
        available_at: Manifest-verified source availability for each M1 row, indexed by event time.
        bars: M1 bars indexed by UTC event time, with float OHLC prices converted using each
            row's effective instrument specification and the original integer OHLC tick columns.
    """

    dataset: ResolvedDataset
    manifest_sha256: str
    futures_feature_identity: FuturesFeatureIdentity
    roll_opportunity_witnesses: tuple[RollOpportunityCompletenessWitness, ...]
    available_at: pd.Series
    bars: pd.DataFrame


def load_verified_futures_minute_bars(
    root: Path,
    *,
    instrument_master: InstrumentMaster,
    expected_manifest_sha256: str,
    expected_futures_feature_identity: FuturesFeatureIdentity | None = None,
) -> VerifiedFuturesMinuteBars:
    """Read exact-tick futures bars after verifying their manifest and all listed bytes.

    OHLC ticks are converted using the effective instrument definition at each
    UTC event time. The returned frame is indexed by UTC event time and carries
    float ``open``, ``high``, ``low``, and ``close`` columns, source-preserved
    int64 ``open_ticks``, ``high_ticks``, ``low_ticks``, and ``close_ticks``
    columns, and the ``volume`` column.

    Args:
        root: Published dataset directory named by its manifest SHA-256.
        instrument_master: Effective-dated specifications used to convert price ticks; its
            semantic content hash must equal the manifest's instrument-master hash.
        expected_manifest_sha256: Required lowercase SHA-256 digest for the exact manifest the
            caller intends to consume.
        expected_futures_feature_identity: Optional identity that must match the manifest before
            its partitions are read.

    Returns:
        VerifiedFuturesMinuteBars containing the resolved dataset, exact manifest identity,
        feature identity, UTC-indexed source availability, and M1 OHLCV data with exact ticks.

    Raises:
        TypeError: If ``instrument_master`` is not an InstrumentMaster.
        ValueError: If the expected digest is malformed, dataset or instrument identities differ,
            the dataset is not a feature-identified futures-bar dataset, or its bars have mixed or
            invalid identity/order.
        DatasetResolutionError: If the manifest or any listed partition fails resolution or
            content verification.
    """
    if not isinstance(instrument_master, InstrumentMaster):
        raise TypeError("instrument_master must be an InstrumentMaster")
    if (
        not isinstance(expected_manifest_sha256, str)
        or len(expected_manifest_sha256) != 64
        or any(c not in "0123456789abcdef" for c in expected_manifest_sha256)
    ):
        raise ValueError("expected_manifest_sha256 must be a lowercase SHA-256 digest")
    dataset = resolve_dataset(
        Path(root), expected_futures_feature_identity=expected_futures_feature_identity
    )
    if dataset.identity != expected_manifest_sha256:
        raise ValueError("dataset manifest identity differs from expected_manifest_sha256")
    if dataset.event_kind != "futures_bar":
        raise ValueError(f"expected event_kind='futures_bar', got {dataset.event_kind!r}")
    if dataset.futures_feature_identity is None:
        raise ValueError("futures-bar manifest lacks FuturesFeatureIdentity")
    if dataset.roll_opportunity_witnesses is None:
        raise ValueError("futures-bar manifest lacks roll-opportunity completeness witness")
    if dataset.instrument_master_sha256 != instrument_master.content_sha256:
        raise ValueError("instrument master hash differs from dataset manifest")

    verify_dataset(dataset)
    frames = [pq.read_table(dataset.root / entry.path).to_pandas() for entry in dataset.partitions]
    if not frames:
        raise ValueError("futures-bar dataset has no manifest-listed partitions")
    rows = pd.concat(frames, ignore_index=True)
    rows["event_time"] = pd.to_datetime(rows["event_time"], utc=True)
    rows = rows.sort_values(["event_time", "event_index"], kind="stable")
    if rows["instrument_id"].nunique(dropna=False) != 1 or set(rows["instrument_id"]) != {
        dataset.instrument_id
    }:
        raise ValueError("futures bars contain mixed instrument identity")
    if rows["venue"].nunique(dropna=False) != 1 or set(rows["venue"]) != {dataset.venue}:
        raise ValueError("futures bars contain mixed venue identity")

    values: dict[str, list[float]] = {name: [] for name in ("open", "high", "low", "close")}
    exact_ticks: dict[str, list[int]] = {
        f"{name}_ticks": [] for name in ("open", "high", "low", "close")
    }
    tick_columns = {name: f"{name}_ticks" for name in values}
    for row in rows.itertuples(index=False):
        timestamp_ns = int(row.event_time.value)
        spec = instrument_master.resolve(str(row.instrument_id), timestamp_ns)
        if spec.venue != dataset.venue or spec.contract_code != dataset.contract_code:
            raise ValueError("effective instrument spec differs from dataset contract identity")
        tick_size = Fraction(spec.tick_size_num, spec.tick_size_den)
        for name, column in tick_columns.items():
            ticks = int(getattr(row, column))
            values[name].append(float(ticks * tick_size))
            exact_ticks[column].append(ticks)

    frame = pd.DataFrame(values)
    for column, tick_values in exact_ticks.items():
        frame[column] = pd.Series(tick_values, dtype="int64")
    frame["volume"] = rows["volume"].astype("int64").to_numpy()
    frame.index = pd.DatetimeIndex(rows["event_time"], name="event_time")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("futures minute bars require unique increasing event times")
    available_at = pd.Series(
        pd.to_datetime(rows["available_at"], utc=True).array,
        index=frame.index,
        name="available_at",
    )
    return VerifiedFuturesMinuteBars(
        dataset=dataset,
        manifest_sha256=dataset.identity,
        futures_feature_identity=dataset.futures_feature_identity,
        roll_opportunity_witnesses=dataset.roll_opportunity_witnesses,
        available_at=available_at,
        bars=frame,
    )
