"""Read-only historical views over independently bound run artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, cast

import pandas as pd

from artifacts.atomic import exclusive_file_lock, write_json_atomic, write_text_atomic
from artifacts.identity import file_sha256
from artifacts.invariants import InvariantViolationError, require

from .admission import _registry
from .ledger_results import output_directory


class _ClosableFrames(Protocol):
    def __iter__(self) -> Iterator[pd.DataFrame]:
        """Iterate through batches of historical frames.

        Returns:
            Iterator over batches of historical frames.
        """
        ...

    def close(self) -> None:
        """Release the underlying frame reader."""
        ...


class TradeReviews:
    """Keep local, revisioned annotations separate from historical evidence."""

    def __init__(self, root: Path) -> None:
        """Store local review revisions beneath the workspace logs.

        Args:
            root: Workspace containing the Studio review directory.
        """
        self.directory = root.resolve() / "logs/studio/trade-reviews"

    @staticmethod
    def _digest(document: dict[str, Any]) -> str:
        """Hash the canonical review document for its immutable revision ID.

        Args:
            document: JSON-compatible review content without non-finite numbers.

        Returns:
            Hexadecimal SHA-256 digest.
        """
        raw = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _key(self, identity: dict[str, str]) -> Path:
        """Locate the review history for one verified decision identity.

        Args:
            identity: Account, run, position and decision identifiers.

        Returns:
            Directory keyed by the identity digest.
        """
        require(
            set(identity) == {"account", "run", "position_id", "decision_id"}
            and all(isinstance(v, str) and 0 < len(v) <= 512 for v in identity.values()),
            "invalid trade review identity",
        )
        return self.directory / self._digest(identity)

    def read(self, identity: dict[str, str]) -> dict[str, Any] | None:
        """Read the latest review for this account and recorded decision.

        Args:
            identity: Account, run, position and decision identifiers.

        Returns:
            Verified review and revision, or ``None`` if no review exists.
        """
        folder = self._key(identity)
        head = folder / "head"
        if not head.exists():
            return None
        revision = head.read_text().strip()
        require(bool(re.fullmatch(r"[a-f0-9]{64}", revision)), "invalid review revision")
        document = json.loads((folder / f"{revision}.json").read_text())
        require(
            document.get("identity") == identity and self._digest(document) == revision,
            "trade review revision differs",
        )
        return {"revision": revision, **document}

    def save(
        self,
        identity: dict[str, str],
        *,
        note: str,
        tags: list[str],
        playbook: str,
        expected: str | None,
    ) -> dict[str, Any]:
        """Append a review if the editor still holds the current revision.

        Args:
            identity: Account, run, position and decision identifiers.
            note: Review text, limited to 10,000 characters.
            tags: Up to 20 labels, each at most 80 characters.
            playbook: Optional playbook text, limited to 2,000 characters.
            expected: Current revision digest, or ``None`` for the first review.

        Returns:
            Saved review document and its revision digest.
        """
        require(
            isinstance(note, str)
            and len(note) <= 10000
            and isinstance(playbook, str)
            and len(playbook) <= 2000,
            "review text exceeds limit",
        )
        require(
            isinstance(tags, list)
            and len(tags) <= 20
            and all(isinstance(t, str) and 0 < len(t.strip()) <= 80 for t in tags),
            "invalid review tags",
        )
        folder = self._key(identity)
        folder.mkdir(parents=True, exist_ok=True)
        with exclusive_file_lock(folder / "review.lock"):
            current = self.read(identity)
            require((current["revision"] if current else None) == expected, "trade review changed")
            document = {
                "schema": 1,
                "identity": identity,
                "parent": expected,
                "saved_at": datetime.now(UTC).isoformat(),
                "note": note,
                "tags": list(dict.fromkeys(t.strip() for t in tags)),
                "playbook": playbook,
            }
            revision = self._digest(document)
            write_json_atomic(folder / f"{revision}.json", document)
            write_text_atomic(folder / "head", revision)
        return {"revision": revision, **document}


def trade_review_identity(account: str, evidence: dict[str, Any]) -> dict[str, str]:
    """Bind annotations to the verified historical decision returned by replay.

    Args:
        account: Workspace account owning the annotation.
        evidence: Historical decision returned by the verified replay view.

    Returns:
        Account, run, position and decision identifiers for review storage.
    """
    return {
        "account": account,
        "run": str(evidence["run"]),
        "position_id": str(evidence["position_id"]),
        "decision_id": str(evidence["decision_id"]),
    }


def save_trade_review(root: Path, account: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Verify the historical decision before saving an annotation.

    Args:
        root: Workspace containing registered history and local reviews.
        account: Workspace account owning the annotation.
        payload: Decision identifiers, review text and expected revision.

    Returns:
        Saved review document and its revision digest.
    """
    evidence = historical_decision(root, str(payload["run"]), str(payload["position_id"]))
    require(evidence["decision_id"] == payload.get("decision_id"), "decision identity changed")
    return TradeReviews(root).save(
        trade_review_identity(account, evidence),
        note=payload.get("note", ""),
        tags=payload.get("tags", []),
        playbook=payload.get("playbook", ""),
        expected=payload.get("revision"),
    )


def _checked(base: Path, name: str, digest: str) -> Path:
    """Resolve a bounded historical artifact and verify its recorded digest.

    Args:
        base: Resolved run directory containing the artifact.
        name: Artifact path relative to the run directory.
        digest: Expected SHA-256 digest from the registered manifest.

    Returns:
        Absolute path to the matching artifact.
    """
    path = (base / name).resolve()
    require(
        path.is_relative_to(base)
        and path.is_file()
        and path.stat().st_size <= 8 * 1024 * 1024
        and file_sha256(path) == digest,
        "historical artifact identity differs",
    )
    return path


def _historical_tables(
    root: Path, run_path: str
) -> tuple[dict[str, Any], set[str], pd.DataFrame, pd.DataFrame]:
    """Load decision links from the registered, verified historical run.

    Args:
        root: Workspace containing the admission registry and run outputs.
        run_path: Registered workspace-relative run path.

    Returns:
        Source record, ledger position IDs, position rows and decision rows.
    """
    root = root.resolve()
    run = output_directory(root, run_path)
    records = [r for r in _registry(root).get("history_sources", []) if r.get("run") == run_path]
    require(len(records) == 1, "historical source is not independently registered")
    record = records[0]
    from evaluation.ledger.reader import open_episode_ledger

    result_records = [r for r in _registry(root).get("result_runs", []) if r.get("run") == run_path]
    ledger = open_episode_ledger(run)
    require(
        len(result_records) == 1
        and ledger.identity
        == result_records[0].get("ledger_sha256")
        == record.get("ledger_sha256"),
        "historical ledger binding differs",
    )
    require(ledger.table_rows["trades"] <= 1_000_000, "historical ledger exceeds row limit")
    position_ids = {
        str(row["position_id"])
        for batch in ledger.iter_batches("trades")
        for row in batch.to_pylist()
    }
    run_manifest = _checked(run, "run_manifest.json", str(record.get("run_manifest_sha256")))
    require(
        file_sha256(run_manifest) == result_records[0].get("run_manifest_sha256"),
        "run binding differs",
    )
    run_document = json.loads(run_manifest.read_text())
    dataset_key = record.get("bars_dataset_key")
    require(
        dataset_key in {"train_bars", "test_bars"}
        and run_document.get("datasets", {}).get(dataset_key, {}).get("sha256")
        == record.get("bars_dataset_sha256")
        and bool(record.get("bars_dataset_sha256")),
        "historical dataset binding differs",
    )
    evaluation = _checked(
        run, "evaluation_manifest.json", str(record.get("evaluation_manifest_sha256"))
    )
    document = json.loads(evaluation.read_text())
    require(
        document.get("schema_version") == "evaluation-artifacts-v1"
        and document.get("parent_manifests", {}).get("run_manifest", {}).get("sha256")
        == file_sha256(run_manifest),
        "evaluation lineage differs",
    )
    artifacts = {a["path"]: a["sha256"] for a in document.get("numerical_artifacts", [])}
    partition = str(record.get("partition", ""))
    require(partition in {"training", "validation", "testing"}, "invalid history partition")
    positions_path, decisions_path = (
        f"{partition}/positions.csv",
        f"{partition}/policy_decisions.csv",
    )
    positions = pd.read_csv(
        _checked(run, positions_path, str(artifacts.get(positions_path))),
        dtype={"position_id": str, "decision_id": str},
    )
    decisions = pd.read_csv(
        _checked(run, decisions_path, str(artifacts.get(decisions_path))),
        dtype={"decision_id": str},
    )
    require(
        {"position_id", "decision_id"} <= set(positions)
        and {
            "decision_id",
            "decision_time",
            "action",
            "features_json",
            "mask_json",
            "feature_as_of",
        }
        <= set(decisions),
        "decision linkage or recorded snapshot is unavailable",
    )
    return (
        {**record, "dataset_record": run_document["datasets"][dataset_key]},
        position_ids,
        positions,
        decisions,
    )


def _file_signature(path: Path) -> tuple[int, int, int, int, int]:
    """Capture file metadata used to invalidate verified-window caches.

    Args:
        path: Existing historical source file.

    Returns:
        Device, inode, byte size, modification time and change time in nanoseconds.
    """
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _historical_bar_window(
    root: Path, record: dict[str, Any], stamp: pd.Timestamp, exit_time: pd.Timestamp | None
) -> pd.DataFrame:
    """Reuse a verified window while the registered file and its metadata remain unchanged.

    Args:
        root: Workspace containing the registered bar file.
        record: Registered source path, digest and dataset identity.
        stamp: Decision time defining the initial visible window.
        exit_time: Optional position exit time bounding subsequent replay bars.

    Returns:
        Copy of the verified, bounded bar window.
    """
    path = (root / str(record.get("bars_path", ""))).resolve()
    require(path.is_relative_to(root / "data") and path.is_file(), "invalid historical bars path")
    signature = _file_signature(path)
    window = _read_historical_bar_window(
        root, json.dumps(record, sort_keys=True), stamp, exit_time, signature
    )
    require(_file_signature(path) == signature, "historical artifact changed during verification")
    return window.copy()


@lru_cache(maxsize=16)
def _read_historical_bar_window(
    root: Path,
    record_json: str,
    stamp: pd.Timestamp,
    exit_time: pd.Timestamp | None,
    signature: tuple[int, int, int, int, int],
) -> pd.DataFrame:
    """Verify a bar split in batches and retain only the requested replay window.

    Args:
        root: Workspace containing the registered bar file.
        record_json: Serialized source record used as part of the cache key.
        stamp: Decision time defining the initial visible window.
        exit_time: Optional upper bound for subsequent replay bars.
        signature: File metadata captured before verification.

    Returns:
        Up to 100 preceding bars and 1,000 subsequent bars through the exit.
    """
    record = json.loads(record_json)
    path = (root / str(record.get("bars_path", ""))).resolve()
    require(path.is_relative_to(root / "data") and path.is_file(), "invalid historical bars path")
    require(_file_signature(path) == signature, "historical artifact changed during verification")
    require(file_sha256(path) == record.get("bars_sha256"), "historical artifact identity differs")
    expected = record["dataset_record"]
    columns = expected.get("columns")
    require(
        isinstance(columns, list)
        and len(columns) <= 64
        and all(isinstance(c, str) for c in columns)
        and len(set(columns)) == len(columns)
        and {"open", "high", "low", "close", "volume"} <= set(columns),
        "invalid historical bar columns",
    )
    require(
        isinstance(expected.get("start"), str) and isinstance(expected.get("end"), str),
        "historical split clock is unknown",
    )
    start, end = pd.Timestamp(expected["start"]), pd.Timestamp(expected["end"])
    require(
        start.tzinfo is not None and end.tzinfo is not None and start <= end,
        "historical split clock is unknown",
    )
    duration = int(record.get("bar_seconds", 0))
    require(duration > 0, "invalid historical clock")
    digest = hashlib.sha256(json.dumps(columns).encode())
    rows = 0
    previous = None
    first = last = None
    prior = following = None
    frames: Iterator[pd.DataFrame]
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        frames = (batch.to_pandas() for batch in pq.ParquetFile(path).iter_batches(batch_size=8192))
    else:
        from market_data.loading.bars import iter_bar_file_chunks

        frames = iter_bar_file_chunks(path)
    with closing(cast(_ClosableFrames, frames)):
        for frame in frames:
            if not isinstance(frame.index, pd.DatetimeIndex) or not set(columns) <= set(frame):
                raise InvariantViolationError(
                    "historical bars require a time index and recorded columns"
                )
            if frame.index.tz is None:
                frame.index = frame.index.tz_localize(
                    str(record.get("timezone", "UTC")), ambiguous="raise", nonexistent="raise"
                )
            require(
                frame.index.is_monotonic_increasing
                and not frame.index.has_duplicates
                and (previous is None or not len(frame) or frame.index[0] > previous),
                "invalid historical bar split",
            )
            if len(frame):
                previous = frame.index[-1]
            split = frame.loc[(frame.index >= start) & (frame.index <= end), columns]
            if split.empty:
                continue
            first = split.index[0] if first is None else first
            last = split.index[-1]
            rows += len(split)
            hashes = pd.util.hash_pandas_object(split, index=True, categorize=True).to_numpy(
                dtype="uint64"
            )
            digest.update(hashes.tobytes())
            closed = split.index + pd.Timedelta(seconds=duration)
            prices = split[["open", "high", "low", "close", "volume"]]
            old = prices.loc[closed <= stamp]
            if len(old):
                prior = pd.concat([prior, old] if prior is not None else [old]).tail(100)
            if exit_time is not None and (following is None or len(following) < 1000):
                new = prices.loc[(closed > stamp) & (closed <= exit_time)]
                if len(new):
                    following = pd.concat(
                        [following, new] if following is not None else [new]
                    ).head(1000)
    require(_file_signature(path) == signature, "historical artifact changed during verification")
    actual = {
        "rows": rows,
        "columns": columns,
        "start": str(first) if first is not None else None,
        "end": str(last) if last is not None else None,
        "sha256": digest.hexdigest(),
    }
    require(actual == expected, "historical bars differ from the recorded dataset")
    parts = [part for part in (prior, following) if part is not None]
    if not parts:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], tz=start.tzinfo),
        )
    return cast(pd.DataFrame, pd.concat(parts))


def _historical_ticks(
    root: Path, record: dict[str, Any], cutoff: pd.Timestamp
) -> list[dict[str, Any]]:
    """Return only archived quotes at or before the replay clock.

    Args:
        root: Workspace containing the registered quote file.
        record: Source path, digest and timezone for archived quotes.
        cutoff: Latest quote timestamp visible in the replay.

    Returns:
        Copies of up to 100 verified quote records.
    """
    path = (root / str(record.get("ticks_path", ""))).resolve()
    require(path.is_relative_to(root / "data") and path.is_file(), "invalid historical ticks path")
    signature = _file_signature(path)
    rows = _read_historical_ticks(
        path, str(record.get("ticks_sha256")), str(record.get("timezone", "UTC")), cutoff, signature
    )
    require(_file_signature(path) == signature, "historical ticks changed during verification")
    return [dict(row) for row in rows]


@lru_cache(maxsize=16)
def _read_historical_ticks(
    path: Path,
    digest: str,
    timezone: str,
    cutoff: pd.Timestamp,
    signature: tuple[int, int, int, int, int],
) -> list[dict[str, Any]]:
    """Verify and stream a quote file without retaining its future rows.

    Args:
        path: Registered quote file.
        digest: Expected SHA-256 digest of the file.
        timezone: Source timezone for MT5 timestamps without an offset.
        cutoff: Latest timestamp visible in the replay.
        signature: File metadata captured before verification.

    Returns:
        Up to 100 quote records at or before the cutoff.
    """
    require(
        _file_signature(path) == signature and file_sha256(path) == digest,
        "historical tick identity differs",
    )
    with path.open(encoding="utf-8-sig") as stream:
        header = stream.readline()
    mt5 = "\t" in header and "<DATE>" in header.upper()
    if mt5:
        from market_data.loading.bars import iter_ticks_chunks

        chunks = iter_ticks_chunks(path, chunksize=8192)
    else:
        chunks = pd.read_csv(path, chunksize=8192)
    previous = None
    visible = pd.DataFrame(columns=["time", "bid", "ask"])
    with closing(cast(_ClosableFrames, chunks)):
        for frame in chunks:
            require({"bid", "ask"} <= set(frame), "invalid historical ticks")
            if mt5:
                stamp = pd.to_datetime(
                    frame["date"] + " " + frame["time"], format="%Y.%m.%d %H:%M:%S.%f"
                )
                stamp = stamp.dt.tz_localize(
                    timezone, ambiguous="raise", nonexistent="raise"
                ).dt.tz_convert("UTC")
            else:
                require("time" in frame, "invalid historical ticks")
                raw = frame["time"]
                stamp = (
                    pd.to_datetime(raw, unit="s", utc=True)
                    if pd.api.types.is_numeric_dtype(raw)
                    else pd.to_datetime(raw, utc=True)
                )
            require(
                not stamp.isna().any()
                and stamp.is_monotonic_increasing
                and (previous is None or not len(stamp) or stamp.iloc[0] >= previous),
                "historical tick clock is not chronological",
            )
            if len(stamp):
                previous = stamp.iloc[-1]
            quotes = frame[["bid", "ask"]].apply(pd.to_numeric, errors="raise")
            require(
                not quotes.isna().any().any()
                and not quotes.isin([float("inf"), float("-inf")]).any().any(),
                "invalid historical quotes",
            )
            quotes = quotes.assign(time=stamp.astype(str))[["time", "bid", "ask"]]
            selected = quotes.loc[stamp <= cutoff].tail(100)
            if len(selected):
                visible = pd.concat([visible, selected]).tail(100) if len(visible) else selected
    require(_file_signature(path) == signature, "historical ticks changed during verification")
    return cast(list[dict[str, Any]], visible.to_dict("records"))


def historical_calendar(
    root: Path, run_path: str, day: str = "", offset: int = 0
) -> dict[str, Any]:
    """Page recorded positions by UTC decision date without reading future bars.

    Args:
        root: Workspace containing registered historical runs.
        run_path: Registered workspace-relative run path.
        day: Optional UTC date in YYYY-MM-DD form.
        offset: Number of linked positions to skip.

    Returns:
        Per-day counts and up to 100 position and decision references.
    """
    require(not day or bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", day)), "invalid calendar date")
    require(type(offset) is int and 0 <= offset <= 1_000_000, "invalid calendar offset")
    _, position_ids, positions, decisions = _historical_tables(root, run_path)
    require(
        not positions.position_id.duplicated().any()
        and not decisions.decision_id.duplicated().any(),
        "historical decision linkage is ambiguous",
    )
    linked = positions[positions.position_id.isin(position_ids)].merge(
        decisions[["decision_id", "decision_time"]],
        on="decision_id",
        how="inner",
        validate="many_to_one",
    )
    stamps = pd.to_datetime(linked["decision_time"], utc=True, errors="raise")
    linked["day"] = stamps.dt.strftime("%Y-%m-%d")
    counts = linked.groupby("day").size().to_dict()
    if day:
        linked = linked[linked.day == day]
    linked = linked.sort_values(["day", "position_id"])
    return {
        "run": run_path,
        "days": counts,
        "total": len(linked),
        "offset": offset,
        "positions": linked[["position_id", "decision_id", "day"]]
        .iloc[offset : offset + 100]
        .to_dict("records"),
    }


def historical_decision(
    root: Path, run_path: str, position_id: str, *, replay_step: int = 0
) -> dict[str, Any]:
    """Resolve a recorded position to its decision and bounded historical evidence.

    Args:
        root: Workspace containing registered historical runs and data.
        run_path: Registered workspace-relative run path.
        position_id: Position identifier in the verified ledger.
        replay_step: Number of completed bars after the decision to reveal.

    Returns:
        Decision context, visible bars and quotes, and position fields available
        at the selected replay time.
    """
    root = root.resolve()
    record, position_ids, positions, decisions = _historical_tables(root, run_path)
    require(position_id in position_ids, "position is absent from the verified ledger")
    matches = positions[positions.position_id.astype(str) == position_id]
    require(len(matches) == 1, "position identity is ambiguous")
    decision_id = str(matches.iloc[0].decision_id)
    matching = decisions[decisions.decision_id.astype(str) == decision_id]
    require(len(matching) == 1, "decision identity is ambiguous")
    decision = matching.iloc[0]
    stamp = pd.to_datetime(decision["decision_time"], utc=True)
    require(type(replay_step) is int and 0 <= replay_step <= 1000, "invalid replay step")
    require(
        pd.to_datetime(decision["feature_as_of"], utc=True) <= stamp,
        "feature snapshot time differs",
    )
    exit_time = None
    if "exit_time" in matches and pd.notna(matches.iloc[0]["exit_time"]):
        exit_time = pd.Timestamp(matches.iloc[0]["exit_time"])
        require(exit_time.tzinfo is not None and exit_time >= stamp, "invalid position exit clock")
    bars = _historical_bar_window(root, record, stamp, exit_time)
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError("historical bars require a datetime index")
    times = pd.Series(bars.index.tz_convert("UTC"), index=bars.index)
    bars = bars.rename_axis("source_time").reset_index(drop=True)
    times = times.reset_index(drop=True)
    duration = int(record.get("bar_seconds", 0))
    require(
        duration > 0 and times.is_monotonic_increasing and not times.duplicated().any(),
        "invalid historical clock",
    )
    closed_at = times + pd.Timedelta(seconds=duration)
    following = (
        closed_at[(closed_at > stamp) & (closed_at <= exit_time)]
        if exit_time is not None
        else closed_at.iloc[:0]
    )
    require(replay_step <= len(following), "replay step exceeds recorded position")
    cutoff = following.iloc[replay_step - 1] if replay_step else stamp
    visible = bars.loc[closed_at <= cutoff].tail(100).copy()
    visible["time"] = times.loc[visible.index].astype("int64") // 1_000_000_000
    ticks = _historical_ticks(root, record, cutoff) if record.get("ticks_path") else None
    position = matches.iloc[0]

    def recorded_value(row: pd.Series, key: str) -> Any:
        """Convert a recorded scalar to a finite JSON-compatible value.

        Args:
            row: Position or decision row from the recorded tables.
            key: Column name to read.

        Returns:
            Stored scalar, or ``None`` for missing and non-finite values.
        """
        value = row.get(key)
        if value is None or pd.isna(value):
            return None
        value = value.item() if hasattr(value, "item") else value
        return None if isinstance(value, float) and not math.isfinite(value) else value

    raw_entry_time = position.get("entry_time")
    entry_time = None
    if pd.notna(raw_entry_time):
        entry_time = pd.Timestamp(raw_entry_time)
        require(entry_time.tzinfo is not None, "invalid position entry clock")
    entry_visible = entry_time is not None and entry_time <= cutoff
    exit_visible = exit_time is not None and exit_time <= cutoff
    position_view = {
        "entry_time": entry_time.isoformat() if entry_time is not None and entry_visible else None,
        **{
            key: recorded_value(position, key) if entry_visible else None
            for key in ("direction", "entry_price", "sl_price", "tp_price")
        },
        "exit_time": exit_time.isoformat() if exit_time is not None and exit_visible else None,
        **{
            key: recorded_value(position, key) if exit_visible else None
            for key in ("exit_price", "exit_reason", "position_net_pnl")
        },
    }
    return {
        "run": run_path,
        "position_id": position_id,
        "decision_id": decision_id,
        "as_of": stamp.isoformat(),
        "replay_as_of": cutoff.isoformat(),
        "replay_step": replay_step,
        "can_step": replay_step < min(len(following), 1000),
        "symbol": record.get("symbol"),
        "timeframe": record.get("timeframe"),
        "resolution": "archived ticks and closed bars" if ticks else "closed bars",
        "candles": visible.to_dict("records"),
        "ticks": ticks,
        "position": position_view,
        "decision_context": {
            key: recorded_value(decision, key)
            for key in (
                "selected_risk_frac",
                "eligibility_status",
                "selected_geometry_action",
                "risk_gate",
                "reward_contribution",
            )
        },
        "features": json.loads(decision["features_json"]),
        "mask": json.loads(decision["mask_json"]),
        "action": str(decision["action"]),
        "reason": (
            None if pd.isna(decision.get("rejection_reason")) else str(decision["rejection_reason"])
        ),
    }
