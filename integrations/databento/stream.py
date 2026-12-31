"""Capture scoped Databento live DBN streams through the SDK live client."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from artifacts.atomic import fsync_directory, write_json_atomic
from artifacts.identity import artifact_id, file_sha256
from market_data.sequence_continuity import reconcile_sequence_continuity

from .normalize import DATASET, DatabentoSchema

_I64_MAX = (1 << 63) - 1
_RAW_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9 -]{0,61}[A-Z0-9]|[A-Z0-9]")


class _LiveClient(Protocol):
    """SDK live-client operations used by the local capture boundary."""

    def add_stream(
        self,
        stream: BinaryIO,
        exception_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        """Write received DBN metadata and records to a byte stream.

        Args:
            stream: Binary writer that accepts DBN bytes from the live session.
            exception_callback: Optional callback receiving SDK streaming errors.
        """
        ...

    def add_reconnect_callback(
        self,
        reconnect_callback: Callable[[object, object], None],
        exception_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        """Register a callback invoked after a successful reconnect.

        Args:
            reconnect_callback: Callback receiving the last and resumed timestamps.
            exception_callback: Optional callback receiving reconnect callback errors.
        """
        ...

    def subscribe(
        self,
        *,
        dataset: str,
        schema: str,
        symbols: tuple[str, ...],
        stype_in: str,
        start: int | None,
        snapshot: bool,
    ) -> int:
        """Subscribe to one explicit dataset, schema, symbol set, and start.

        Args:
            dataset: Provider dataset identifier.
            schema: Provider schema identifier.
            symbols: Explicit symbols to subscribe to.
            stype_in: Symbol type used to interpret ``symbols``.
            start: Optional UTC nanosecond start timestamp.
            snapshot: Whether the subscription requests a snapshot.

        Returns:
            SDK subscription identifier.
        """
        ...

    def start(self) -> None:
        """Start receiving a previously configured subscription."""
        ...

    def block_for_close(self, timeout: float | None = None) -> None:
        """Wait until the live session closes.

        Args:
            timeout: Optional maximum wait duration in seconds.
        """
        ...

    def terminate(self) -> None:
        """Stop a session whose durable write has failed."""
        ...


@dataclass(frozen=True, slots=True)
class EntitlementGrant:
    """Verified rights returned by an approved entitlement verifier.

    Args:
        entitlement_id: Provider rights reference that was verified.
        dataset: Dataset covered by the grant.
        schemas: Feed schemas covered by the grant.
        raw_symbols: Raw symbols covered by the grant.
        valid_from_ns: Inclusive UTC nanosecond start of grant validity.
        valid_until_ns: Exclusive UTC nanosecond end of grant validity.
        order_ids_allowed: Whether the grant permits retaining MBO order identifiers.
        evidence_sha256: SHA-256 digest identifying the verifier's rights evidence.

    Attributes:
        entitlement_id: Provider rights reference that was verified.
        dataset: Dataset covered by the grant.
        schemas: Feed schemas covered by the grant.
        raw_symbols: Raw symbols covered by the grant.
        valid_from_ns: Inclusive UTC nanosecond start of grant validity.
        valid_until_ns: Exclusive UTC nanosecond end of grant validity.
        order_ids_allowed: Whether the grant permits retaining MBO order identifiers.
        evidence_sha256: SHA-256 digest identifying the verifier's rights evidence.

    Returns:
        A grant value containing the verified rights scope and evidence digest.
    """

    entitlement_id: str
    dataset: str
    schemas: tuple[str, ...]
    raw_symbols: tuple[str, ...]
    valid_from_ns: int
    valid_until_ns: int
    order_ids_allowed: bool
    evidence_sha256: str


class EntitlementVerifier(Protocol):
    """Resolve an entitlement ID against the approved rights source.

    Implementations must read a trusted current entitlement record, not infer rights
    from caller-provided request fields.
    """

    def verify(self, entitlement_id: str, now_ns: int) -> EntitlementGrant:
        """Return current provider-backed rights or fail closed.

        Args:
            entitlement_id: Provider rights reference supplied with the request.
            now_ns: Current UTC time in nanoseconds used for expiry validation.

        Returns:
            The verified dataset, schema, symbol and order-ID scope with evidence hash.

        Raises:
            PermissionError: If the provider record is missing, stale, or unverified.
        """
        ...


@dataclass(frozen=True, slots=True)
class LiveStreamRequest:
    """Bound one live subscription to explicit symbols, rights reference, and storage/time caps.

    Args:
        schema: Requested Databento feed schema.
        raw_symbols: One to 2000 distinct explicit raw symbols, stored sorted.
        entitlement_id: Non-empty identifier for the declared data rights.
        max_bytes: Positive total byte ceiling shared by DBN and reconnect evidence.
        start_ns: Optional positive UTC nanosecond subscription start.
        allow_order_ids: Whether the request seeks MBO order-ID rights; true exactly for MBO.
        max_duration_seconds: Positive finite session duration in seconds, at most one day.

    Returns:
        A validated request with a normalized schema and sorted raw symbols.

    Raises:
        ValueError: If symbols, rights fields, timestamps, byte limits, or duration are invalid.

    Attributes:
        schema: Requested Databento feed schema.
        raw_symbols: Distinct explicit raw symbols, stored sorted.
        entitlement_id: Identifier for the declared data rights.
        max_bytes: Shared DBN and reconnect evidence byte ceiling.
        start_ns: Optional UTC nanosecond subscription start.
        allow_order_ids: Whether the request seeks MBO order-ID rights.
        max_duration_seconds: Maximum live session duration in seconds.
    """

    schema: DatabentoSchema
    raw_symbols: tuple[str, ...]
    entitlement_id: str
    max_bytes: int
    start_ns: int | None = None
    allow_order_ids: bool = False
    max_duration_seconds: float = 3600.0

    def __post_init__(self) -> None:
        """Reject wildcard, ambiguous, or rights-inconsistent subscriptions.

        Raises:
            ValueError: If symbols are not distinct explicit raw symbols, entitlement or caps
                are invalid, or MBO order-ID rights do not match the selected schema.
        """
        object.__setattr__(self, "schema", DatabentoSchema(self.schema))
        if (
            not isinstance(self.raw_symbols, tuple)
            or not self.raw_symbols
            or len(self.raw_symbols) > 2000
            or any(
                not isinstance(symbol, str)
                or not _RAW_SYMBOL.fullmatch(symbol)
                or symbol == "ALL_SYMBOLS"
                for symbol in self.raw_symbols
            )
            or len(set(self.raw_symbols)) != len(self.raw_symbols)
        ):
            raise ValueError("use one to 2000 distinct explicit raw symbols")
        object.__setattr__(self, "raw_symbols", tuple(sorted(self.raw_symbols)))
        if not isinstance(self.entitlement_id, str) or not self.entitlement_id.strip():
            raise ValueError("a declared data entitlement identifier is required")
        if type(self.max_bytes) is not int or not 0 < self.max_bytes <= _I64_MAX:
            raise ValueError("max_bytes must be a positive finite total-spool limit")
        if self.start_ns is not None and (
            type(self.start_ns) is not int or not 0 < self.start_ns <= _I64_MAX
        ):
            raise ValueError("start_ns must be a positive UTC nanosecond timestamp")
        if type(self.allow_order_ids) is not bool or self.allow_order_ids != (
            self.schema is DatabentoSchema.MBO
        ):
            raise ValueError("MBO requires an order-ID rights request")
        if (
            isinstance(self.max_duration_seconds, bool)
            or not isinstance(self.max_duration_seconds, (int, float))
            or not math.isfinite(self.max_duration_seconds)
            or not 0 < self.max_duration_seconds <= 86_400
        ):
            raise ValueError("max_duration_seconds must be finite and at most one day")

    @property
    def request_id(self) -> str:
        """Return a stable identity for this subscription and its declared rights.

        Returns:
            Artifact digest over dataset, schema, symbols, start, caps, and entitlement scope.
        """
        return artifact_id(
            "databento-live-request-v1",
            {
                "dataset": DATASET,
                "schema": self.schema.value,
                "raw_symbols": self.raw_symbols,
                "entitlement_id": self.entitlement_id,
                "max_bytes": self.max_bytes,
                "max_duration_seconds": self.max_duration_seconds,
                "start_ns": self.start_ns,
                "allow_order_ids": self.allow_order_ids,
                "stype_in": "raw_symbol",
            },
        ).digest


@dataclass(frozen=True, slots=True)
class LiveCaptureReceipt:
    """Identify a closed raw DBN capture and its reconnect journal.

    Args:
        request: Validated live subscription represented by this capture.
        destination: Directory containing the capture and its manifest.
        raw_sha256: SHA-256 digest of the archived raw DBN stream.
        journal_sha256: SHA-256 digest of the reconnect journal.
        reconnect_count: Number of reconnect markers recorded in that journal.
        coverage_verified: Whether the captured source coverage is verified.
        sequence_gaps_checked: Whether record-level sequence gaps were checked.
        reconnect_coverage_verified: Whether reconnect continuity was verified.

    Attributes:
        request: Validated live subscription represented by this capture.
        destination: Directory containing the capture and its manifest.
        raw_sha256: SHA-256 digest of the archived raw DBN stream.
        journal_sha256: SHA-256 digest of the reconnect journal.
        reconnect_count: Number of reconnect markers recorded in that journal.
        coverage_verified: False until source coverage is independently reconciled.
        sequence_gaps_checked: False until record-level sequence continuity is checked.
        reconnect_coverage_verified: False until reconnect coverage is reconciled.

    Returns:
        A receipt value identifying the closed capture and its reconnect evidence.
    """

    request: LiveStreamRequest
    destination: Path
    raw_sha256: str
    journal_sha256: str
    reconnect_count: int
    coverage_verified: bool = False
    sequence_gaps_checked: bool = False
    reconnect_coverage_verified: bool = False


class _StorageBudget:
    """Reserve one finite byte budget across the raw archive and reconnect journal."""

    def __init__(self, max_bytes: int) -> None:
        """Create a synchronized quota for all capture payload files.

        Args:
            max_bytes: Maximum combined bytes reserved for DBN and reconnect data.
        """
        self._max_bytes = max_bytes
        self._claimed_bytes = 0
        self._lock = threading.Lock()

    def claim(self, size: int) -> None:
        """Reserve bytes before either capture file writes them.

        Args:
            size: Number of bytes the pending write can consume.

        Raises:
            OSError: If the write would exceed the shared capture quota.
        """
        with self._lock:
            if size < 0 or self._claimed_bytes + size > self._max_bytes:
                raise OSError("live capture exceeded its total spool byte limit")
            self._claimed_bytes += size


class _DurableWriter:
    """Write each SDK byte block through to disk before acknowledging it."""

    def __init__(
        self,
        stream: BinaryIO,
        budget: _StorageBudget,
        write_guard: Callable[[], None] | None = None,
    ) -> None:
        """Bind the writer to an exclusively created raw DBN file.

        Args:
            stream: Binary destination opened exclusively by the capture owner.
            budget: Shared quota covering the raw DBN and reconnect journal.
            write_guard: Optional guard checked before accepting SDK bytes.
        """
        self._stream = stream
        self._budget = budget
        self._write_guard = write_guard
        self.bytes_written = 0
        self.failure: Exception | None = None

    def write(self, data: bytes) -> int:
        """Persist one DBN block and fsync it before returning to the SDK.

        Args:
            data: Raw bytes delivered by the vendor SDK.

        Returns:
            Number of raw bytes accepted by the file.

        Raises:
            OSError: If the byte quota, write, flush, or fsync fails.
            PermissionError: If the write guard rejects this SDK block.
        """
        try:
            if self._write_guard is not None:
                self._write_guard()
            self._budget.claim(len(data))
            written = self._stream.write(data)
            if type(written) is int and written > 0:
                self.bytes_written += written
            if written != len(data):
                raise OSError("short write while capturing raw DBN")
            self._stream.flush()
            os.fsync(self._stream.fileno())
            return written
        except Exception as exc:
            self.failure = exc
            raise

    def writable(self) -> bool:
        """Report the SDK-required binary writer capability.

        Returns:
            ``True`` because this object accepts binary writes.
        """
        return True

    @property
    def closed(self) -> bool:
        """Expose the wrapped stream's closed state to the SDK.

        Returns:
            ``True`` if the underlying binary stream has been closed.
        """
        return self._stream.closed

    def flush(self) -> None:
        """Flush and fsync the raw archive.

        Raises:
            OSError: If flushing or syncing the underlying file fails.
        """
        self._stream.flush()
        os.fsync(self._stream.fileno())

    def close(self) -> None:
        """Close the raw archive after its final durable flush.

        Raises:
            OSError: If flushing, syncing, or closing the underlying file fails.
        """
        self.flush()
        self._stream.close()


class _DurableJournal:
    """Append and fsync reconnect markers independently of raw DBN bytes."""

    def __init__(self, path: Path, budget: _StorageBudget) -> None:
        """Create a new journal without overwriting an earlier capture.

        Args:
            path: Exclusive JSONL journal destination.
            budget: Shared quota covering the raw DBN and reconnect journal.

        Raises:
            FileExistsError: If the journal path already exists.
            OSError: If the journal cannot be opened for exclusive writing.
        """
        self._stream = path.open("xb")
        self._budget = budget
        self.count = 0
        self.bytes_written = 0
        self.failure: Exception | None = None

    def append(self, value: dict[str, int | str | bool | None]) -> None:
        """Append one canonical JSON record and make it durable.

        Args:
            value: Bounded scalar reconnect evidence to serialize as one JSON line.

        Raises:
            OSError: If the byte quota, write, flush, or fsync fails.
        """
        try:
            line = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
            payload = line.encode("utf-8")
            self._budget.claim(len(payload))
            written = self._stream.write(payload)
            if type(written) is int and written > 0:
                self.bytes_written += written
            if written != len(payload):
                raise OSError("short write while recording reconnect journal")
            self._stream.flush()
            os.fsync(self._stream.fileno())
            self.count += 1
        except Exception as exc:
            self.failure = exc
            raise

    def close(self) -> None:
        """Flush, fsync, and close the reconnect journal.

        Raises:
            OSError: If flushing, syncing, or closing the journal fails.
        """
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()


def _timestamp_ns(value: object) -> int:
    """Convert the SDK reconnect timestamp to an integer UTC nanosecond value.

    Args:
        value: SDK integer, pandas-style timestamp, or timezone-aware datetime.

    Returns:
        Nonnegative UTC nanoseconds.

    Raises:
        ValueError: If the SDK value is not a supported UTC timestamp.
    """
    if type(value) is int and 0 <= value <= _I64_MAX:
        return value
    pandas_value = getattr(value, "value", None)
    if type(pandas_value) is int and 0 <= pandas_value <= _I64_MAX:
        return pandas_value
    if isinstance(value, datetime) and value.tzinfo is not None:
        delta = value.astimezone(UTC) - datetime(1970, 1, 1, tzinfo=UTC)
        result = ((delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1_000
        if 0 <= result <= _I64_MAX:
            return result
    raise ValueError("SDK reconnect callback supplied an invalid UTC timestamp")


def _file_provenance(path: Path) -> tuple[int, str] | None:
    """Return physical bytes and SHA-256 for any capture file that reached disk.

    Args:
        path: Raw or journal file to identify.

    Returns:
        Physical byte count and hash, or ``None`` if the file cannot be read.
    """
    if not path.is_file():
        return None
    try:
        return path.stat().st_size, file_sha256(path)
    except OSError:
        return None


def _databento_sdk_version() -> str | None:
    """Return the installed Databento SDK version when this environment has it.

    Returns:
        Installed package version, or ``None`` when the optional SDK is absent.
    """
    try:
        return version("databento")
    except PackageNotFoundError:
        return None


class DatabentoLiveCapture:
    """Persist one SDK live session as a raw DBN archive with recovery evidence.

    The SDK client is injected, so constructing this adapter cannot open a
    provider connection. A failed or interrupted capture is preserved with a
    non-closed status and must not be used as a complete dataset.
    """

    def __init__(
        self,
        client: _LiveClient,
        entitlement_verifier: EntitlementVerifier,
        *,
        clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        """Bind the SDK client to an authoritative entitlement verifier and UTC clock.

        Args:
            client: Constructed SDK client; this method does not connect it.
            entitlement_verifier: Trusted resolver of current provider rights.
            clock_ns: UTC nanosecond clock used for entitlement and capture provenance.
        """
        self._client = client
        self._entitlement_verifier = entitlement_verifier
        self._clock_ns = clock_ns

    def _verify_entitlement(self, request: LiveStreamRequest, now_ns: int) -> EntitlementGrant:
        """Require verified current rights for every requested stream dimension.

        Args:
            request: Requested schema, exact raw symbols, and order-ID capability.
            now_ns: Current UTC nanoseconds supplied by the injected clock.

        Returns:
            Verified entitlement evidence that covers the complete request.

        Raises:
            PermissionError: If the verifier fails or any requested right is absent or stale.
        """
        try:
            grant = self._entitlement_verifier.verify(request.entitlement_id, now_ns)
        except Exception as exc:
            raise PermissionError("Databento entitlement verification failed") from exc
        if (
            not isinstance(grant, EntitlementGrant)
            or grant.entitlement_id != request.entitlement_id
            or grant.dataset != DATASET
            or not isinstance(grant.schemas, tuple)
            or not all(isinstance(schema, str) for schema in grant.schemas)
            or request.schema.value not in grant.schemas
            or not isinstance(grant.raw_symbols, tuple)
            or not all(isinstance(symbol, str) for symbol in grant.raw_symbols)
            or not set(request.raw_symbols).issubset(grant.raw_symbols)
            or type(grant.valid_from_ns) is not int
            or type(grant.valid_until_ns) is not int
            or not 0 <= grant.valid_from_ns < grant.valid_until_ns <= _I64_MAX
            or not grant.valid_from_ns <= now_ns < grant.valid_until_ns
            or type(grant.order_ids_allowed) is not bool
            or request.allow_order_ids
            and not grant.order_ids_allowed
            or not isinstance(grant.evidence_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", grant.evidence_sha256)
        ):
            raise PermissionError("Databento entitlement does not cover this current request")
        return grant

    def capture(self, request: LiveStreamRequest, destination: Path) -> LiveCaptureReceipt:
        """Capture one verified symbol subscription into an exclusive directory.

        Args:
            request: Explicit schema, symbols, start time, and rights reference.
            destination: New directory for raw DBN, reconnect journal, and manifest.

        Returns:
            A receipt binding the raw archive and reconnect journal hashes.

        Raises:
            ValueError: If the injected clock does not return a valid UTC nanosecond timestamp.
            FileExistsError: If the destination already exists.
            PermissionError: If current schema, symbols, or MBO rights are not verified.
            RuntimeError: If the bounded live session or storage does not close cleanly.
            OSError: If the destination, initial manifest, or directory sync cannot be created.
        """
        started_ns = self._clock_ns()
        if type(started_ns) is not int or not 0 <= started_ns <= _I64_MAX:
            raise ValueError("capture clock must return nonnegative UTC nanoseconds")
        grant = self._verify_entitlement(request, started_ns)

        def entitlement_now_ns() -> int:
            """Return current time only while the verified grant remains valid.

            Returns:
                Current UTC nanoseconds before entitlement expiry.

            Raises:
                ValueError: If the injected clock returns an invalid timestamp.
                PermissionError: If the verified entitlement has expired.
            """
            now_ns = self._clock_ns()
            if type(now_ns) is not int or not 0 <= now_ns <= _I64_MAX:
                raise ValueError("capture clock must return nonnegative UTC nanoseconds")
            if now_ns >= grant.valid_until_ns:
                raise PermissionError("Databento entitlement expired during capture")
            return now_ns

        def ensure_entitlement_current() -> None:
            """Reject SDK writes after the verified entitlement expires.

            Raises:
                ValueError: If the injected clock returns an invalid timestamp.
                PermissionError: If the verified entitlement has expired.
            """
            entitlement_now_ns()

        destination = destination.resolve()
        destination.mkdir(parents=True, exist_ok=False)
        raw_path = destination / "raw.dbn"
        journal_path = destination / "reconnects.jsonl"
        manifest_path = destination / "capture.json"
        request_payload = {
            "request_id": request.request_id,
            "dataset": DATASET,
            **asdict(request),
            "schema": request.schema.value,
            "stype_in": "raw_symbol",
            "capture_started_at_ns": started_ns,
            "databento_sdk_version": _databento_sdk_version(),
            "entitlement_verified_at_ns": started_ns,
            "entitlement_evidence_sha256": grant.evidence_sha256,
            "verified_entitlement": {
                "dataset": grant.dataset,
                "schemas": grant.schemas,
                "raw_symbols": grant.raw_symbols,
                "valid_from_ns": grant.valid_from_ns,
                "valid_until_ns": grant.valid_until_ns,
                "order_ids_allowed": grant.order_ids_allowed,
            },
        }
        state: dict[str, object] = {
            **request_payload,
            "capture_state": "recording",
            "coverage_verified": False,
            "sequence_gaps_checked": False,
            "resume_supported": False,
            "reconnect_coverage_verified": False,
            "sequence_continuity": reconcile_sequence_continuity((), None).to_metadata(),
            "total_spool_limit_bytes": request.max_bytes,
        }
        write_json_atomic(manifest_path, state)
        fsync_directory(destination)
        raw_stream: BinaryIO | None = None
        writer: _DurableWriter | None = None
        journal: _DurableJournal | None = None
        failure: Exception | None = None
        timer: threading.Timer | None = None
        timed_out = threading.Event()
        entitlement_expired = threading.Event()

        def stop_after_write_failure(exc: Exception) -> None:
            """Remember an SDK callback error and terminate rather than drop bytes.

            Args:
                exc: Failure raised while writing stream bytes or reconnect evidence.
            """
            nonlocal failure
            failure = exc
            with suppress(Exception):
                self._client.terminate()

        def on_reconnect(last: object, resumed: object) -> None:
            """Record both sides of each SDK reconnect for later gap analysis.

            Args:
                last: SDK timestamp of the last event before reconnect.
                resumed: SDK timestamp at which the resumed stream starts.

            Raises:
                RuntimeError: If the callback runs before the reconnect journal is created.
                ValueError: If either SDK timestamp cannot be converted to UTC nanoseconds.
                OSError: If the reconnect marker cannot be durably appended.
            """
            ensure_entitlement_current()
            if journal is None:
                raise RuntimeError("reconnect occurred before journal creation")
            previous_ns = _timestamp_ns(last)
            resumed_ns = _timestamp_ns(resumed)
            discontinuity = resumed_ns > previous_ns
            journal.append(
                {
                    "event": "reconnected",
                    "last_event_ns": previous_ns,
                    "resumed_start_ns": resumed_ns,
                    "timestamp_discontinuity_candidate": discontinuity,
                    "candidate_start_ns": previous_ns if discontinuity else None,
                    "candidate_end_ns": resumed_ns if discontinuity else None,
                    "sequence_gap_verified": False,
                }
            )

        try:
            raw_stream = raw_path.open("xb")
            budget = _StorageBudget(request.max_bytes)
            writer = _DurableWriter(raw_stream, budget, write_guard=ensure_entitlement_current)
            journal = _DurableJournal(journal_path, budget)
            self._client.add_stream(
                cast(BinaryIO, writer), exception_callback=stop_after_write_failure
            )
            self._client.add_reconnect_callback(
                on_reconnect, exception_callback=stop_after_write_failure
            )
            self._client.subscribe(
                dataset=DATASET,
                schema=request.schema.value,
                symbols=request.raw_symbols,
                stype_in="raw_symbol",
                start=request.start_ns,
                snapshot=False,
            )
            if failure is not None or writer.failure is not None or journal.failure is not None:
                raise RuntimeError("durable stream setup failed") from (
                    failure or writer.failure or journal.failure
                )

            def stop_at_deadline() -> None:
                """Stop the capture and record a timeout when its duration limit expires."""
                if entitlement_is_deadline:
                    entitlement_expired.set()
                    stop_after_write_failure(
                        PermissionError("Databento entitlement expired during capture")
                    )
                else:
                    timed_out.set()
                    stop_after_write_failure(
                        TimeoutError("live capture exceeded its duration limit")
                    )

            timer_started_ns = entitlement_now_ns()
            entitlement_seconds_remaining = (
                grant.valid_until_ns - timer_started_ns
            ) / 1_000_000_000
            entitlement_is_deadline = entitlement_seconds_remaining <= request.max_duration_seconds
            timer_seconds = min(request.max_duration_seconds, entitlement_seconds_remaining)
            timer = threading.Timer(timer_seconds, stop_at_deadline)
            timer.daemon = True
            timer.start()
            self._client.start()
            self._client.block_for_close()
            timer.cancel()
            if entitlement_expired.is_set():
                raise PermissionError("Databento entitlement expired during capture")
            if timed_out.is_set():
                raise TimeoutError("Databento live capture exceeded its duration limit")
            finished_ns = entitlement_now_ns()
            if failure is not None or writer.failure is not None or journal.failure is not None:
                raise RuntimeError("durable stream capture failed") from (
                    failure or writer.failure or journal.failure
                )
            writer.close()
            raw_stream = None
            journal.close()
            dbn_version = getattr(getattr(self._client, "metadata", None), "version", None)
            state.update(
                {
                    "capture_state": "closed",
                    "raw_sha256": file_sha256(raw_path),
                    "reconnect_journal_sha256": file_sha256(journal_path),
                    "reconnect_count": journal.count,
                    "raw_bytes": raw_path.stat().st_size,
                    "journal_bytes": journal_path.stat().st_size,
                    "total_spool_bytes": raw_path.stat().st_size + journal_path.stat().st_size,
                    "capture_finished_at_ns": finished_ns,
                    # The live callback exposes timestamps, not the declared provider
                    # sequence domain/reset contract; keep continuity explicitly unknown.
                    "sequence_continuity": reconcile_sequence_continuity((), None).to_metadata(),
                }
            )
            state["source_capture_identity"] = {
                "schema_version": "source-capture-identity.v1",
                "state": "closed",
                "raw_payload_path": raw_path.name,
                "raw_sha256": state["raw_sha256"],
                "raw_size_bytes": state["raw_bytes"],
                "request_sha256": request.request_id,
            }
            if type(dbn_version) is int and dbn_version >= 0:
                state["dbn_version"] = dbn_version
            write_json_atomic(manifest_path, state)
            fsync_directory(destination)
            return LiveCaptureReceipt(
                request=request,
                destination=destination,
                raw_sha256=cast(str, state["raw_sha256"]),
                journal_sha256=cast(str, state["reconnect_journal_sha256"]),
                reconnect_count=journal.count,
                coverage_verified=False,
                sequence_gaps_checked=False,
                reconnect_coverage_verified=False,
            )
        except Exception as exc:
            failure = failure or exc
            if timer is not None:
                timer.cancel()
            if writer is not None:
                with suppress(Exception):
                    writer.flush()
            if journal is not None:
                with suppress(Exception):
                    journal.close()
            if raw_stream is not None and not raw_stream.closed:
                with suppress(Exception):
                    raw_stream.close()
            state.update(
                {
                    "capture_state": "failed",
                    "failure_type": type(failure).__name__,
                    "reconnect_count": journal.count if journal is not None else 0,
                    "capture_finished_at_ns": self._clock_ns(),
                    "sequence_continuity": reconcile_sequence_continuity((), None).to_metadata(),
                }
            )
            raw_provenance = _file_provenance(raw_path)
            journal_provenance = _file_provenance(journal_path)
            if raw_provenance is not None:
                state["raw_bytes"], state["raw_sha256"] = raw_provenance
            if journal_provenance is not None:
                state["journal_bytes"], state["reconnect_journal_sha256"] = journal_provenance
            if raw_provenance is not None or journal_provenance is not None:
                state["total_spool_bytes"] = sum(
                    provenance[0]
                    for provenance in (raw_provenance, journal_provenance)
                    if provenance is not None
                )
            write_json_atomic(manifest_path, state)
            fsync_directory(destination)
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError("Databento live capture did not close cleanly") from exc
        finally:
            if timer is not None:
                timer.cancel()
            if raw_stream is not None and not raw_stream.closed:
                try:
                    raw_stream.close()
                except Exception:
                    if failure is None:
                        raise


__all__ = [
    "DatabentoLiveCapture",
    "EntitlementGrant",
    "EntitlementVerifier",
    "LiveCaptureReceipt",
    "LiveStreamRequest",
]
