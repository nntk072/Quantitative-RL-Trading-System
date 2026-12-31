"""Bounded, explicit dataset coverage inspection for Studio."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pandas as pd

from artifacts.invariants import require
from market_data.splits.walkforward import purged_walk_forward

_MAX_BYTES = 8 * 1024 * 1024
_MAX_ROWS = 100_000
_SECONDS = {
    "M1": 60,
    "M3": 180,
    "M5": 300,
    "M10": 600,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}


def _coverage_timestamps(raw: pd.Series, timezone: str) -> pd.Series:
    """Resolve explicit offsets and broker wall times to UTC without guessing DST folds.

    Args:
        raw: Unparsed input bytes or timestamp values.
        timezone: Timezone used to interpret timestamps without an offset.

    Returns:
        UTC timestamps without inferred ambiguous DST folds.
    """
    if pd.api.types.is_numeric_dtype(raw):
        return cast(pd.Series, pd.to_datetime(raw, unit="s", utc=True, errors="coerce"))
    if isinstance(raw.dtype, pd.DatetimeTZDtype):
        return cast(pd.Series, raw.dt.tz_convert("UTC"))
    explicit = raw.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, na=False)
    result = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
    if explicit.any():
        result.loc[explicit] = pd.to_datetime(
            raw.loc[explicit], format="mixed", utc=True, errors="coerce"
        )
    if (~explicit).any():
        local = pd.to_datetime(raw.loc[~explicit], format="mixed", errors="coerce")
        result.loc[~explicit] = local.dt.tz_localize(
            timezone, ambiguous="NaT", nonexistent="NaT"
        ).dt.tz_convert("UTC")
    return result


def inspect_coverage(
    root: Path,
    relative_path: str,
    *,
    timeframe: str,
    data: dict[str, Any],
    fold_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure a small configured file on demand, leaving large files unmeasured.

    Args:
        root: Repository root containing the registered artifacts.
        relative_path: Path of the configured dataset relative to the repository.
        timeframe: Bar interval used for the source observations.
        data: Source data or data settings used by the operation.
        fold_contract: Registered fold boundaries and eligibility rules.

    Returns:
        Measured coverage and any limitations of the inspection.
    """
    root = root.resolve()
    path = (root / relative_path).resolve()
    require(path.is_relative_to(root / "data") and path.is_file(), "coverage requires a data file")
    require(path.suffix.lower() in {".csv", ".parquet"}, "coverage requires CSV or Parquet")
    if path.stat().st_size > _MAX_BYTES:
        return {
            "status": "unmeasured",
            "reason": "file exceeds interactive size limit",
            "path": relative_path,
        }
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if timeframe.lower() == "ticks":
        from market_data.loading.bars import load_ticks

        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            if parquet.metadata.num_rows > _MAX_ROWS:
                return {
                    "status": "unmeasured",
                    "reason": "file exceeds interactive row limit",
                    "sha256": digest,
                }
            frame = parquet.read().to_pandas()
        else:
            with path.open(encoding="utf-8-sig") as stream:
                header = stream.readline()
            frame = (
                load_ticks(path)
                if "\t" in header and "<DATE>" in header.upper()
                else pd.read_csv(path, nrows=_MAX_ROWS + 1)
            )
        if len(frame) > _MAX_ROWS:
            return {
                "status": "unmeasured",
                "reason": "file exceeds interactive row limit",
                "sha256": digest,
            }
        frame.columns = [str(c).lower() for c in frame.columns]
        require({"bid", "ask"} <= set(frame), "tick file requires bid and ask")
        bid, ask = (
            pd.to_numeric(frame.bid, errors="coerce"),
            pd.to_numeric(frame.ask, errors="coerce"),
        )
        valid = bid.notna() & ask.notna() & (bid > 0) & (ask >= bid)
        spread = (ask - bid)[valid]
        return {
            "status": "measured",
            "path": relative_path,
            "sha256": digest,
            "rows": len(frame),
            "source_kind": "unverified",
            "kind": "ticks",
            "invalid_quotes": int((~valid).sum()),
            "spread_mean": float(spread.mean()) if len(spread) else None,
            "spread_max": float(spread.max()) if len(spread) else None,
        }
    source_diagnostics = None
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig") as stream:
            header = stream.readline()
        if "\t" in header and "<DATE>" in header.upper():
            from market_data.loading.bars import load_bars

            frame = load_bars(path)
            source_diagnostics = frame.attrs.get("source_diagnostics")
        else:
            frame = pd.read_csv(path, nrows=_MAX_ROWS + 1)
    else:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows > _MAX_ROWS:
            return {
                "status": "unmeasured",
                "reason": "file exceeds interactive row limit",
                "sha256": digest,
            }
        frame = parquet.read().to_pandas()
    if len(frame) > _MAX_ROWS:
        return {
            "status": "unmeasured",
            "reason": "file exceeds interactive row limit",
            "sha256": digest,
        }
    frame.columns = [str(c).lower() for c in frame.columns]
    time_col = next((c for c in ("timestamp", "datetime", "time", "date") if c in frame), None)
    if time_col:
        raw = frame[time_col]
    elif isinstance(frame.index, pd.DatetimeIndex):
        raw = pd.Series(frame.index)
    else:
        raise ValueError("dataset has no timestamp column")
    stamp = _coverage_timestamps(raw, str(data.get("tz", "UTC")))
    invalid = int(stamp.isna().sum())
    valid = stamp.dropna()
    if valid.empty:
        return {
            "status": "empty" if frame.empty else "invalid_timestamps",
            "sha256": digest,
            "invalid_timestamps": invalid,
        }
    duplicates = int(valid.duplicated().sum())
    interval = _SECONDS.get(timeframe.upper())
    deltas = valid.diff().dt.total_seconds().dropna()
    gaps = int((deltas > interval).sum()) if interval else None
    split = data.get("split") or {}
    train_start, train_end = split.get("train_start"), split.get("train_end")
    dates = valid.dt.tz_convert(str(data.get("tz", "UTC"))).dt.date.astype(str)
    dev = (
        valid[(dates >= str(train_start)) & (dates <= str(train_end))]
        if train_start and train_end
        else valid.iloc[:0]
    )
    folds = []
    if fold_contract is not None:
        require(fold_contract.get("data_sha256") == digest, "fold input identity differs")
        purge, embargo, horizon = (
            int(fold_contract[k]) for k in ("purge_bars", "embargo_bars", "label_horizon")
        )
        count = int(fold_contract["n_splits"])
        require(min(purge, embargo, horizon) >= 0 and 1 <= count <= 20, "invalid fold contract")
        for fold in purged_walk_forward(
            len(dev),
            n_splits=count,
            test_size=0.2,
            purge_bars=purge,
            embargo_bars=embargo,
            label_horizon=horizon,
        ):
            folds.append(
                {
                    "fold": fold.fold,
                    "train_end": str(dev.iloc[fold.train_idx[-1]]),
                    "test_start": str(dev.iloc[fold.test_idx[0]]),
                    "test_end": str(dev.iloc[fold.test_idx[-1]]),
                    "status": "registered_purged",
                }
            )
    source_kind = "unverified"
    sidecar = path.with_name(path.name + ".manifest.json")
    if sidecar.is_file() and sidecar.stat().st_size <= 1024 * 1024:
        try:
            declaration = json.loads(sidecar.read_text())
            if declaration.get("sha256") == digest:
                kind = declaration.get("source_kind")
                if kind == "native" and declaration.get("provider"):
                    source_kind = "declared_native"
                elif (
                    kind == "derived"
                    and declaration.get("source_sha256")
                    and declaration.get("transform")
                ):
                    source_kind = "declared_derived"
        except (ValueError, OSError, AttributeError):
            pass
    return {
        "status": "measured",
        "path": relative_path,
        "sha256": digest,
        "rows": len(frame),
        "start": str(valid.min()),
        "end": str(valid.max()),
        "invalid_timestamps": invalid,
        "duplicate_timestamps": duplicates,
        "monotonic": bool(valid.is_monotonic_increasing),
        "raw_interval_gaps": gaps,
        "gap_note": "Includes scheduled market closures.",
        "zero_volume": int((frame["volume"] == 0).sum()) if "volume" in frame else None,
        "missing_ohlc": int(
            frame[[c for c in ("open", "high", "low", "close") if c in frame]].isna().sum().sum()
        ),
        "timestamp_convention": data.get("bar_timestamp_convention"),
        "timezone": data.get("tz"),
        "folds": folds,
        "fold_status": "registered" if fold_contract else "contract_unavailable",
        "source_diagnostics": source_diagnostics,
        "source_kind": source_kind,
        "fit_state": "unverified",
        "tick_quality": "unmeasured",
    }


def verified_coverage_fit(root: Path, path: str) -> dict[str, Any]:
    """Resolve a registered dataset-to-run binding and its manifest-pinned fit.

    Args:
        root: Repository root containing the registered artifacts.
        path: Path to the input or output artifact.

    Returns:
        Registered fit and the verified dataset binding.
    """
    from artifacts.identity import file_sha256

    from .admission import _registry
    from .ledger_results import output_directory

    root = root.resolve()
    registry = _registry(root)
    records = [r for r in registry.get("coverage_sources", []) if r.get("path") == path]
    if not records:
        return {"status": "unverified"}
    require(len(records) == 1, "coverage source binding is ambiguous")
    record = records[0]
    source = (root / path).resolve()
    require(
        source.is_relative_to(root / "data")
        and source.is_file()
        and file_sha256(source) == record.get("sha256"),
        "coverage source identity differs",
    )
    run = output_directory(root, str(record.get("run", "")))
    results = [r for r in registry.get("result_runs", []) if r.get("run") == record["run"]]
    manifest_path = run / "run_manifest.json"
    require(
        len(results) == 1
        and manifest_path.is_file()
        and file_sha256(manifest_path)
        == results[0].get("run_manifest_sha256")
        == record.get("run_manifest_sha256"),
        "coverage run identity differs",
    )
    manifest = json.loads(manifest_path.read_text())
    dataset_key = record.get("dataset_key")
    require(
        dataset_key in {"train_bars", "test_bars"}
        and manifest.get("datasets", {}).get(dataset_key, {}).get("sha256")
        == record.get("dataset_sha256")
        and bool(record.get("dataset_sha256")),
        "coverage dataset identity differs",
    )
    fit_record = manifest.get("feature_normalization", {})
    fit = (run / str(fit_record.get("path", ""))).resolve()
    require(
        fit.is_relative_to(run) and fit.is_file() and file_sha256(fit) == fit_record.get("sha256"),
        "coverage fit identity differs",
    )
    state = json.loads(fit.read_text())
    require(
        state.get("schema") == "feature-normalization-v1"
        and isinstance(state.get("stages"), dict)
        and bool(state.get("feature_cache_hash")),
        "coverage fit state is invalid",
    )
    if "state_sha256" in state:
        payload = {k: v for k, v in state.items() if k != "state_sha256"}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        require(digest == state["state_sha256"], "coverage fit checksum differs")
    return {
        "status": "manifest_pinned",
        "sha256": fit_record["sha256"],
        "feature_cache_hash": state["feature_cache_hash"],
        "mode": state.get("mode"),
        "stages": {name: {"as_of": stage.get("as_of")} for name, stage in state["stages"].items()},
    }
