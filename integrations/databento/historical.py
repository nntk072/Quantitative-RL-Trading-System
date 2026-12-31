"""Quote and archive bounded historical Databento requests through the pinned SDK."""

from __future__ import annotations

import fcntl
import json
import re
import shutil
import tempfile
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from importlib import import_module
from pathlib import Path
from typing import Protocol, SupportsBytes, cast

import pyarrow as pa

from artifacts.atomic import fsync_directory, fsync_tree, write_json_atomic
from artifacts.identity import artifact_id, file_sha256
from market_data.contracts import DatasetRef, MarketDataset
from market_data.event_schemas import (
    DEPTH_EVENT_SCHEMA,
    DEPTH_EVENT_SCHEMA_ID,
    FUTURES_BAR_SCHEMA,
    FUTURES_BAR_SCHEMA_ID,
    FUTURES_TRADE_SCHEMA,
    FUTURES_TRADE_SCHEMA_ID,
)
from market_data.futures.specs import InstrumentMaster
from market_data.partitioned_bars import (
    PublishedDataset,
    publish_depth_event_dataset,
    publish_futures_bar_dataset,
    publish_futures_trade_dataset,
    publish_staged_directory_noreplace,
    resolve_dataset,
    verify_dataset,
)

from .normalize import (
    DATASET,
    OHLCV_SCHEMA_ID,
    DatabentoSchema,
    NormalizedBar,
    NormalizedRow,
    event_time_ns,
    normalize_record,
    receive_time_ns,
)

_DAY_NS = 86_400_000_000_000
_I64_MAX = (1 << 63) - 1
_MAX_PAGES = 366
_RAW_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9 -]{0,61}[A-Z0-9]|[A-Z0-9]")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MARKET_RTYPES = {
    DatabentoSchema.OHLCV_1M: 33,
    DatabentoSchema.TBBO: 1,
    DatabentoSchema.MBP_10: 10,
    DatabentoSchema.MBO: 160,
}


class _MetadataAPI(Protocol):
    def get_cost(
        self,
        *,
        dataset: str,
        start: int,
        end: int,
        symbols: tuple[str, ...],
        schema: str,
        stype_in: str,
    ) -> float:
        """Return the provider's estimated cost for a scoped request.

        Args:
            dataset: Provider dataset identifier.
            start: Inclusive UTC nanosecond start of the requested range.
            end: Exclusive UTC nanosecond end of the requested range.
            symbols: Explicit input symbols to price.
            schema: Provider schema identifier.
            stype_in: Symbol type used to interpret ``symbols``.

        Returns:
            Estimated request cost in the provider's USD units.
        """
        ...


class _TimeseriesAPI(Protocol):
    def get_range(
        self,
        *,
        dataset: str,
        start: int,
        end: int,
        symbols: tuple[str, ...],
        schema: str,
        stype_in: str,
        stype_out: str,
        path: Path,
    ) -> _Store:
        """Download and decode one bounded historical range to a path.

        Args:
            dataset: Provider dataset identifier.
            start: Inclusive UTC nanosecond start of the requested range.
            end: Exclusive UTC nanosecond end of the requested range.
            symbols: Explicit input symbols to request.
            schema: Provider schema identifier.
            stype_in: Symbol type used to interpret ``symbols``.
            stype_out: Symbol type requested in decoded output records.
            path: Destination for the downloaded DBN archive.

        Returns:
            Decoded store with the page metadata attached.
        """
        ...


class _HistoricalClient(Protocol):
    @property
    def metadata(self) -> _MetadataAPI:
        """Return the SDK metadata endpoint.

        Returns:
            Client endpoint used for dry-run historical cost quotes.
        """
        ...

    @property
    def timeseries(self) -> _TimeseriesAPI:
        """Return the SDK historical timeseries endpoint.

        Returns:
            Client endpoint used to download bounded historical pages.
        """
        ...


class _MappingInterval(Protocol):
    def __getitem__(self, key: str) -> object:
        """Return a mapping field by name.

        Args:
            key: Metadata field name to retrieve.

        Returns:
            Value stored under ``key``.

        Raises:
            KeyError: If the metadata interval has no such field.
        """
        ...


class _DBNMetadata(Protocol):
    dataset: str
    schema: object
    start: int
    end: int | None
    symbols: Sequence[str]
    stype_in: object
    stype_out: object
    version: int
    ts_out: bool
    mappings: Mapping[str, Sequence[_MappingInterval]]
    partial: Sequence[str]
    not_found: Sequence[str]


class _Store(Iterable[object], Protocol):
    @property
    def metadata(self) -> _DBNMetadata:
        """Return metadata attached to the decoded DBN store.

        Returns:
            Dataset, schema, bounds, symbol and mapping metadata for this page.
        """
        ...


@dataclass(frozen=True, slots=True)
class HistoricalRequest:
    """Identify a raw-symbol time range and its declared entitlement.

    Bounds are half-open UTC ns on the provider's range axis, receive time
    when supplied and event time for OHLCV. Pages are local time chunks.

    Args:
        schema: Requested Databento feed schema.
        raw_symbols: One to 2000 distinct explicit raw symbols. The request stores them sorted.
        start_ns: Inclusive UTC nanosecond start bound on the provider range axis.
        end_ns: Exclusive UTC nanosecond end bound on the provider range axis.
        entitlement_id: Non-empty identifier for the entitlement authorizing this request.
        page_span_ns: Maximum duration of one page, in nanoseconds, at most one day.
        allow_order_ids: Whether the entitlement permits MBO order identifiers; this must be
            true exactly for MBO requests.

    Returns:
        A validated request with its schema normalized to ``DatabentoSchema`` and raw symbols
        stored in sorted order.

    Raises:
        ValueError: If symbols are not distinct explicit raw symbols, bounds are invalid,
            the page plan is too large, the entitlement identifier is empty, the page span is
            invalid, or MBO order-ID rights do not match the schema.

    Attributes:
        schema: Requested Databento schema.
        raw_symbols: Distinct explicit raw symbols, stored in sorted order.
        start_ns: Inclusive UTC nanosecond start bound.
        end_ns: Exclusive UTC nanosecond end bound.
        entitlement_id: Identifier for the entitlement authorizing this request.
        page_span_ns: Maximum page duration, no longer than one day.
        allow_order_ids: Whether MBO order identifiers are authorized.
    """

    schema: DatabentoSchema
    raw_symbols: tuple[str, ...]
    start_ns: int
    end_ns: int
    entitlement_id: str
    page_span_ns: int = _DAY_NS
    allow_order_ids: bool = False

    def __post_init__(self) -> None:
        """Validate capability, scope, timestamp bounds, and order-ID rights.

        Raises:
            ValueError: If the schema, explicit-symbol scope, UTC bounds, page plan, entitlement
                identifier, or MBO order-ID rights are invalid.
        """
        object.__setattr__(self, "schema", DatabentoSchema(self.schema))
        if not isinstance(self.raw_symbols, tuple) or not 1 <= len(self.raw_symbols) <= 2000:
            raise ValueError("specify one to 2000 explicit raw symbols")
        if any(
            not isinstance(symbol, str)
            or not _RAW_SYMBOL.fullmatch(symbol)
            or symbol == "ALL_SYMBOLS"
            for symbol in self.raw_symbols
        ) or len(set(self.raw_symbols)) != len(self.raw_symbols):
            raise ValueError("use distinct explicit raw symbols without wildcard or ALL_SYMBOLS")
        object.__setattr__(self, "raw_symbols", tuple(sorted(self.raw_symbols)))
        if (
            type(self.start_ns) is not int
            or type(self.end_ns) is not int
            or not 0 <= self.start_ns < self.end_ns <= _I64_MAX
        ):
            raise ValueError("request must supply increasing UTC nanosecond bounds")
        if type(self.page_span_ns) is not int or not 0 < self.page_span_ns <= _DAY_NS:
            raise ValueError("page_span_ns must be positive and no longer than one day")
        if (self.end_ns - self.start_ns - 1) // self.page_span_ns >= _MAX_PAGES:
            raise ValueError(f"request exceeds {_MAX_PAGES} time pages")
        if not self.entitlement_id.strip():
            raise ValueError("an entitlement identifier is required")
        if type(self.allow_order_ids) is not bool or self.allow_order_ids != (
            self.schema is DatabentoSchema.MBO
        ):
            raise ValueError("MBO requires explicit order-ID rights")

    @property
    def request_id(self) -> str:
        """Return the deterministic scope identity of this request.

        Returns:
            Stable artifact digest over the dataset and all validated request fields.
        """
        return artifact_id(
            "databento-historical-request-v1", {"dataset": DATASET, **asdict(self)}
        ).digest

    @property
    def pages(self) -> tuple[tuple[int, int], ...]:
        """Return bounded, non-overlapping SDK request ranges.

        Returns:
            Half-open ``(start_ns, end_ns)`` pages in request order, each no longer than
            ``page_span_ns`` and together covering the full request range.
        """
        return tuple(
            (start, min(start + self.page_span_ns, self.end_ns))
            for start in range(self.start_ns, self.end_ns, self.page_span_ns)
        )


@dataclass(frozen=True, slots=True)
class HistoricalQuote:
    """Bind the USD estimates for each time page to a request identity.

    Args:
        request_id: Identity of the historical request being quoted.
        page_costs_usd: Non-empty tuple of finite, non-negative per-page USD estimates.

    Returns:
        A quote whose aggregate estimate is available through ``total_usd``.

    Raises:
        ValueError: If page estimates are not a non-empty tuple of finite, non-negative
            ``Decimal`` amounts.

    Attributes:
        request_id: Deterministic identity of the scoped historical request.
        page_costs_usd: Immutable, finite, non-negative USD estimate for each page.
    """

    request_id: str
    page_costs_usd: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        """Require one finite, non-negative estimate per quoted page.

        Raises:
            ValueError: If page estimates are empty, mutable, non-Decimal, negative, or non-finite.
        """
        if not isinstance(self.page_costs_usd, tuple) or not self.page_costs_usd:
            raise ValueError("the quote must contain immutable page estimates")
        for value in self.page_costs_usd:
            _require_usd(value)

    @property
    def total_usd(self) -> Decimal:
        """Return the total quoted USD across the request.

        Returns:
            Sum of the immutable per-page estimates as a ``Decimal``.
        """
        return sum(self.page_costs_usd, start=Decimal(0))


@dataclass(frozen=True, slots=True)
class HistoricalBudget:
    """Record explicit prior approval for one quote and destination.

    Args:
        quote: Per-page cost quote being approved.
        approval_id: Non-empty identifier for the prior approval.
        max_spend_usd: Finite, non-negative aggregate USD spending ceiling.
        destination: Local archive directory; the stored path is resolved during construction.

    Returns:
        An approval record with a resolved destination path.

    Raises:
        ValueError: If the approval identifier is empty, the ceiling is not a finite,
            non-negative ``Decimal``, or the quote total exceeds that ceiling.

    Attributes:
        quote: Per-page cost quote being approved.
        approval_id: Non-empty identifier for the prior approval.
        max_spend_usd: Finite, non-negative aggregate USD spending ceiling.
        destination: Resolved local archive destination.
    """

    quote: HistoricalQuote
    approval_id: str
    max_spend_usd: Decimal
    destination: Path

    def __post_init__(self) -> None:
        """Require explicit approval and a ceiling that covers the quote.

        Raises:
            ValueError: If the approval ID is empty, the ceiling is invalid, or the quote total
                exceeds the approved spend ceiling.
        """
        if not self.approval_id.strip():
            raise ValueError("historical fetch requires explicit quote approval")
        _require_usd(self.max_spend_usd)
        if self.quote.total_usd > self.max_spend_usd:
            raise ValueError("historical quote exceeds the approved spend ceiling")
        object.__setattr__(self, "destination", self.destination.resolve())


@dataclass(frozen=True, slots=True)
class HistoricalReceipt:
    """Describe checksum-bound DBN pages available for local decoding.

    Args:
        request: Scope and page plan represented by the archive.
        destination: Directory containing the request manifest and DBN pages.
        page_hashes: SHA-256 digest for each page, in request page order.

    Returns:
        A receipt that can be checked against the archive and used for local decoding.

    Attributes:
        request: Scope and page plan represented by the archive.
        destination: Directory containing the request manifest and DBN pages.
        page_hashes: SHA-256 digest for each page, in request page order.
    """

    request: HistoricalRequest
    destination: Path
    page_hashes: tuple[str, ...]

    @property
    def provenance_id(self) -> str:
        """Return the provenance identity of the complete archived request.

        Returns:
            Stable artifact digest over the request identity and ordered page hashes.
        """
        return artifact_id(
            "databento-historical-archive-v1",
            {"request_id": self.request.request_id, "page_hashes": self.page_hashes},
        ).digest


def _require_usd(value: Decimal) -> None:
    """Require a finite, non-negative Decimal amount.

    Args:
        value: Amount to validate in USD.

    Raises:
        ValueError: If ``value`` is not a finite, non-negative ``Decimal``.
    """
    if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
        raise ValueError("USD amounts must be finite non-negative decimals")


def _sdk_decode(path: Path) -> _Store:
    """Decode a local DBN archive with the installed Databento SDK.

    Args:
        path: Local DBN archive to open.

    Returns:
        SDK store containing the decoded records and attached metadata.

    Raises:
        ModuleNotFoundError: If the optional Databento SDK is not installed.
        OSError: If the SDK cannot read the archive from ``path``.
    """
    dbnstore = import_module("databento").DBNStore
    return cast(_Store, dbnstore.from_file(path))


def _utc_date(ns: int) -> date:
    """Convert UTC nanoseconds since epoch to a calendar date.

    Args:
        ns: UTC nanoseconds from the Unix epoch.

    Returns:
        UTC calendar date containing the timestamp.
    """
    return (_EPOCH + timedelta(days=ns // _DAY_NS)).date()


def _datetime_ns(value: datetime) -> int:
    """Convert an aware datetime to exact UTC nanoseconds since epoch.

    Args:
        value: Timezone-aware datetime representing the requested instant.

    Returns:
        Integer nanoseconds between the UTC epoch and ``value``.

    Raises:
        TypeError: If ``value`` is naive and cannot be subtracted from the aware UTC epoch.
    """
    delta = value - _EPOCH
    return ((delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1_000


def _manifest(path: Path) -> dict[str, object]:
    """Read a JSON archive manifest and require an object at its root.

    Args:
        path: Manifest file to read as UTF-8 JSON.

    Returns:
        Parsed JSON object with string keys.

    Raises:
        OSError: If the manifest cannot be read.
        ValueError: If the JSON is malformed or its top-level value is not an object.
    """
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid historical manifest {path}")
    return cast(dict[str, object], payload)


def _read_page(
    page: Path, request: HistoricalRequest, bounds: tuple[int, int]
) -> tuple[str, Decimal]:
    """Verify a staged page's scope and checksum, then return its cost.

    Args:
        page: Staged or published page directory containing ``page.json`` and the DBN file.
        request: Approved request whose identity must match the page manifest.
        bounds: Expected half-open UTC nanosecond bounds for this page.

    Returns:
        Pair of the DBN file's SHA-256 digest and its parsed USD quote.

    Raises:
        OSError: If a manifest or DBN page cannot be read.
        ValueError: If page scope, checksum, or quoted cost is invalid.
    """
    payload = _manifest(page / "page.json")
    if payload.get("request_id") != request.request_id or payload.get("bounds_ns") != list(bounds):
        raise ValueError(f"historical page scope differs from the request at {page}")
    digest = file_sha256(page / "raw.dbn.zst")
    if payload.get("raw_sha256") != digest:
        raise ValueError(f"historical DBN checksum mismatch at {page}")
    return digest, _parse_cost(payload.get("quoted_cost_usd"))


def _parse_cost(value: object) -> Decimal:
    """Parse and validate a provider cost estimate as a USD Decimal.

    Args:
        value: Provider estimate or serialized estimate value.

    Returns:
        Finite, non-negative cost represented exactly as ``Decimal``.

    Raises:
        ValueError: If the value cannot be parsed as a finite, non-negative decimal amount.
    """
    try:
        cost = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid historical cost estimate") from exc
    _require_usd(cost)
    return cost


def _verify_metadata(
    metadata: _DBNMetadata, request: HistoricalRequest, bounds: tuple[int, int]
) -> None:
    """Ensure SDK metadata matches the approved request page.

    Args:
        metadata: Metadata attached to the decoded SDK page.
        request: Approved schema and raw-symbol scope.
        bounds: Expected half-open UTC nanosecond page bounds.

    Raises:
        ValueError: If the dataset, schema, bounds, symbols, or symbol types differ from approval.
    """
    if (
        metadata.dataset != DATASET
        or str(metadata.schema) != request.schema.value
        or (metadata.start, metadata.end) != bounds
        or set(metadata.symbols) != set(request.raw_symbols)
        or str(metadata.stype_in) != "raw_symbol"
        or str(metadata.stype_out) != "instrument_id"
    ):
        raise ValueError("SDK response metadata differs from approved request scope")


def _record_is_market_data(record: object, schema: DatabentoSchema) -> bool:
    """Return whether a decoded record belongs to the requested feed.

    Args:
        record: SDK-decoded DBN record to classify.
        schema: Requested feed whose DBN record type is accepted.

    Returns:
        ``True`` when the record type is the market-data record type for ``schema``.
    """
    return getattr(record, "rtype", None) == _MARKET_RTYPES[schema]


def _range_timestamp(record: object, schema: DatabentoSchema) -> int:
    """Return the provider timestamp used to order and bound the record.

    Args:
        record: SDK-decoded DBN market record.
        schema: Feed schema that determines whether receive time is available.

    Returns:
        Receive timestamp when supplied, otherwise the event timestamp, in UTC nanoseconds.

    Raises:
        ValueError: If the selected timestamp field is missing or outside its integer range.
    """
    receive = receive_time_ns(record, schema)
    return event_time_ns(record) if receive is None else receive


def _mapping_for(metadata: _DBNMetadata, record: object, schema: DatabentoSchema) -> str:
    """Resolve a record's vendor instrument ID to one raw symbol.

    Args:
        metadata: Page metadata containing date-bounded instrument mappings.
        record: Market record whose vendor instrument ID is being resolved.
        schema: Feed schema used to select the provider timestamp for the mapping date.

    Returns:
        The unique raw symbol whose mapping interval contains the record date.

    Raises:
        KeyError: If a mapping interval omits a required ``symbol``, ``start_date``, or
            ``end_date`` field.
        ValueError: If mapping dates are malformed or no unique interval covers the record.
    """
    vendor_instrument = str(getattr(record, "instrument_id", ""))
    mapping_date = _utc_date(_range_timestamp(record, schema))
    matches = {
        symbol
        for symbol, intervals in metadata.mappings.items()
        for interval in intervals
        if str(interval["symbol"]) == vendor_instrument
        and date.fromisoformat(str(interval["start_date"]))
        <= mapping_date
        < date.fromisoformat(str(interval["end_date"]))
    }
    if len(matches) != 1:
        raise ValueError(f"missing or ambiguous DBN instrument mapping for {vendor_instrument}")
    return matches.pop()


def _records(store: _Store) -> Iterable[object]:
    """Yield decoded records while promoting truncation warnings to errors.

    Args:
        store: Decoded DBN store to iterate.

    Yields:
        Each decoded metadata or market-data record in store order.

    Raises:
        Warning: If the decoder reports a truncated or incomplete DBN record.
    """
    # The pinned decoder reports a truncated record as a warning at end of iteration.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="DBN file is truncated or contains an incomplete record"
        )
        yield from store


def _unique_market_records(
    store: _Store, schema: DatabentoSchema, bounds: tuple[int, int]
) -> Iterable[object]:
    """Yield unique market records ordered within the requested time range.

    Args:
        store: Decoded DBN page to scan.
        schema: Requested feed used to identify market records and their range timestamps.
        bounds: Half-open UTC nanosecond bounds that every emitted market record must satisfy.

    Yields:
        First encoding of each market record in provider timestamp order, deduplicated within
        each timestamp cohort.

    Raises:
        ValueError: If a market record is outside the page bounds or arrives out of order.
        TypeError: If a market record cannot be converted to its DBN byte encoding.
    """
    # Deduplicate exact SDK record encodings within one provider time cohort.
    # An equal payload necessarily has the same provider timestamp.
    previous = bounds[0]
    seen: set[bytes] = set()
    for record in _records(store):
        if not _record_is_market_data(record, schema):
            continue
        timestamp = _range_timestamp(record, schema)
        if not previous <= timestamp < bounds[1]:
            raise ValueError("DBN market records fall outside the ordered provider time range")
        if timestamp != previous:
            seen.clear()
            previous = timestamp
        payload = bytes(cast(SupportsBytes, record))
        if payload not in seen:
            seen.add(payload)
            yield record


def _page_evidence(store: _Store, schema: DatabentoSchema) -> dict[str, object]:
    """Summarize record counts, time bounds, and DBN metadata for a page.

    Args:
        store: Decoded DBN page to summarize.
        schema: Requested feed used to separate market records and choose receive-time fields.

    Returns:
        JSON-compatible counts, observed timestamp bounds, DBN version flags, symbol status,
        and date-bounded instrument mappings.

    Raises:
        ValueError: If a market record has an invalid event or receive timestamp.
        Warning: If the decoder reports a truncated or incomplete DBN record.
    """
    counts = {"market_records": 0, "other_records": 0}
    times: dict[str, list[int]] = {}
    for record in _records(store):
        if not _record_is_market_data(record, schema):
            counts["other_records"] += 1
            continue
        counts["market_records"] += 1
        for name, value in (
            ("event_time_ns", event_time_ns(record)),
            ("received_at_ns", receive_time_ns(record, schema)),
        ):
            if value is not None:
                low, high = times.get(name, [value, value])
                times[name] = [min(low, value), max(high, value)]
    meta = store.metadata
    return {
        **counts,
        "time_bounds": times,
        "dbn_version": meta.version,
        "ts_out": meta.ts_out,
        "partial": list(meta.partial),
        "not_found": list(meta.not_found),
        "mappings": {
            name: [
                {key: str(interval[key]) for key in ("start_date", "end_date", "symbol")}
                for interval in intervals
            ]
            for name, intervals in meta.mappings.items()
        },
    }


class DatabentoDatasetSource:
    """Archive approved raw DBN pages or load checksum-verified local data.

    SDK clients are supplied explicitly. Local reads use the SDK only for decoding
    and can use a fake decoder in offline tests.
    """

    def __init__(
        self,
        *,
        client: _HistoricalClient | None = None,
        decoder: Callable[[Path], _Store] = _sdk_decode,
        archives: Mapping[str, HistoricalReceipt] | None = None,
        instrument_master: InstrumentMaster | None = None,
        raw_symbol_aliases: Mapping[str, str] | None = None,
    ) -> None:
        """Configure optional historical access and explicitly registered local datasets.

        Args:
            client: Optional SDK-compatible client for quoting and downloading historical data.
            decoder: Function that decodes one local DBN archive path. Defaults to the installed
                Databento SDK decoder.
            archives: Dataset-ID to receipt mapping for explicitly registered local archives.
                The source keeps a shallow copy of this mapping.
            instrument_master: Effective instrument definitions used to normalize and load rows.
            raw_symbol_aliases: Mapping from Databento raw symbols to canonical instrument IDs.
                The source keeps a shallow copy of this mapping.

        Returns:
            ``None`` after storing the optional dependencies and copies of the mappings.
        """
        self._client = client
        self._decode = decoder
        self._archives = dict(archives or {})
        self._instrument_master = instrument_master
        self._raw_symbol_aliases = dict(raw_symbol_aliases or {})

    def quote(self, request: HistoricalRequest) -> HistoricalQuote:
        """Return a dry-run USD estimate without initiating a paid data request.

        Args:
            request: Validated schema, symbols, and half-open time range to quote.

        Returns:
            Quote bound to the request identity, with one estimate per page.

        Raises:
            ValueError: If no SDK client is configured or a provider estimate is invalid.
        """
        return HistoricalQuote(
            request.request_id, tuple(self._quote_page(request, bounds) for bounds in request.pages)
        )

    def _quote_page(self, request: HistoricalRequest, bounds: tuple[int, int]) -> Decimal:
        """Query the SDK's dry-run estimate for one bounded time page.

        Args:
            request: Approved schema and symbol scope to quote.
            bounds: Half-open UTC nanosecond bounds of this request page.

        Returns:
            Parsed, finite, non-negative page cost in USD.

        Raises:
            ValueError: If no SDK client is configured or its estimate is not a valid USD amount.
        """
        if self._client is None:
            raise ValueError("a historical SDK client is required for a cost quote")
        return _parse_cost(
            self._client.metadata.get_cost(
                dataset=DATASET,
                start=bounds[0],
                end=bounds[1],
                symbols=request.raw_symbols,
                schema=request.schema.value,
                stype_in="raw_symbol",
            )
        )

    def fetch(
        self, request: HistoricalRequest, budget: HistoricalBudget, destination: Path
    ) -> HistoricalReceipt:
        """Resume approved SDK time pages and publish their raw bytes and metadata.

        Quotes and attempts are recorded in USD. The SDK has no server-side
        spend ceiling. An ambiguous paid attempt is preserved for reconciliation
        and blocks an automatic retry. A fully staged page can resume without
        paying twice.

        Args:
            request: Validated historical scope to archive.
            budget: Approval matching the request, page quote, and destination.
            destination: Local directory in which page data is published.

        Returns:
            Receipt containing checksums for all archived request pages.

        Raises:
            ValueError: If approval does not match the request, a refreshed quote exceeds its
                approval, returned metadata differs, or archive metadata is malformed or conflicts.
            RuntimeError: If a staged paid attempt lacks its page manifest.
            OSError: If archive files cannot be created, synchronized, or renamed.
        """
        destination = destination.resolve()
        if (
            budget.quote.request_id != request.request_id
            or len(budget.quote.page_costs_usd) != len(request.pages)
            or budget.destination != destination
        ):
            raise ValueError("approval does not match the request, page plan, and destination")
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / ".fetch.lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            self._bind_archive(request, destination)
            reserved = Decimal(0)
            for index, bounds in enumerate(request.pages):
                reserved += self._fetch_page(request, budget, destination, bounds, index, reserved)
            return self.read_receipt(request, destination)

    def _bind_archive(self, request: HistoricalRequest, destination: Path) -> None:
        """Bind the destination to this request or reject a conflicting archive.

        Args:
            request: Request identity that owns the archive directory.
            destination: Archive directory in which to create or check ``request.json``.

        Raises:
            ValueError: If an existing manifest is malformed or belongs to another request.
            OSError: If the manifest cannot be read or atomically written.
        """
        path = destination / "request.json"
        if path.exists():
            if _manifest(path).get("request_id") != request.request_id:
                raise ValueError("archive destination belongs to a different historical request")
            return
        write_json_atomic(
            path, {"request_id": request.request_id, "dataset": DATASET, **asdict(request)}
        )

    def _fetch_page(
        self,
        request: HistoricalRequest,
        budget: HistoricalBudget,
        destination: Path,
        bounds: tuple[int, int],
        index: int,
        reserved: Decimal,
    ) -> Decimal:
        """Resume or finalize one staged archive page and return its cost.

        Args:
            request: Request identity and expected page plan.
            budget: Quote and approved spend ceiling for this fetch.
            destination: Archive root containing the staged or published page.
            bounds: Expected half-open UTC nanosecond bounds for this page.
            index: Zero-based position of the page in the request plan.
            reserved: Previously accepted page costs in USD.

        Returns:
            Validated cost of the page, whether it was already staged or freshly downloaded.

        Raises:
            RuntimeError: If an interrupted paid attempt has no page manifest to reconcile.
            ValueError: If an existing page's scope, checksum, or quoted cost is invalid.
            OSError: If the staged page cannot be synchronized or published.
        """
        page = destination / f"page-{index:04d}"
        stage = destination / f".page-{index:04d}.pending"
        if page.exists():
            return _read_page(page, request, bounds)[1]
        if stage.exists():
            if not (stage / "page.json").is_file():
                raise RuntimeError(f"unreconciled paid attempt at {stage}")
            cost = _read_page(stage, request, bounds)[1]
        else:
            cost = self._download(request, budget, bounds, index, stage, reserved)
        fsync_tree(stage)
        stage.rename(page)
        fsync_directory(destination)
        return cost

    def _download(
        self,
        request: HistoricalRequest,
        budget: HistoricalBudget,
        bounds: tuple[int, int],
        index: int,
        stage: Path,
        reserved: Decimal,
    ) -> Decimal:
        """Download one page after rechecking quote and aggregate spend limits.

        Args:
            request: Approved request schema and raw-symbol scope.
            budget: Per-page quote and aggregate spend approval.
            bounds: Half-open UTC nanosecond bounds of the page.
            index: Zero-based page position used to select its approved quote.
            stage: New pending directory that receives the raw page and evidence.
            reserved: Previously accepted page costs in USD.

        Returns:
            Rechecked provider cost for the downloaded page in USD.

        Raises:
            ValueError: If no SDK client is configured, the current quote exceeds its page
                approval or aggregate ceiling, or returned metadata differs from the request.
            OSError: If staging, writing, checksum calculation, or synchronization fails.
        """
        if self._client is None:
            raise ValueError("a historical SDK client is required for a new page")
        cost = self._quote_page(request, bounds)
        if cost > budget.quote.page_costs_usd[index]:
            raise ValueError("current historical page cost exceeds what was approved")
        if reserved + cost > budget.max_spend_usd:
            raise ValueError("current page and previously reserved costs exceed the spend ceiling")
        stage.mkdir()
        attempt = {
            "approval_id": budget.approval_id,
            "quoted_cost_usd": str(cost),
            "approved_max_spend_usd": str(budget.max_spend_usd),
        }
        write_json_atomic(stage / "attempt.json", attempt)
        fsync_directory(stage.parent)
        raw = stage / "raw.dbn.zst"
        store = self._client.timeseries.get_range(
            dataset=DATASET,
            start=bounds[0],
            end=bounds[1],
            symbols=request.raw_symbols,
            schema=request.schema.value,
            stype_in="raw_symbol",
            stype_out="instrument_id",
            path=raw,
        )
        _verify_metadata(store.metadata, request, bounds)
        write_json_atomic(
            stage / "page.json",
            {
                **attempt,
                **_page_evidence(store, request.schema),
                "request_id": request.request_id,
                "bounds_ns": list(bounds),
                "raw_sha256": file_sha256(raw),
            },
        )
        return cost

    @staticmethod
    def read_receipt(request: HistoricalRequest, destination: Path) -> HistoricalReceipt:
        """Resolve an archive by verifying request identity and each DBN checksum.

        Args:
            request: Expected request scope and page plan.
            destination: Directory containing the archive.

        Returns:
            Receipt with verified page hashes in request order.

        Raises:
            ValueError: If request identity, page scope, checksum, or quoted page cost is invalid.
            OSError: If a manifest or page cannot be read.
        """
        destination = destination.resolve()
        if _manifest(destination / "request.json").get("request_id") != request.request_id:
            raise ValueError("archive destination does not match historical request")
        hashes = tuple(
            _read_page(destination / f"page-{index:04d}", request, bounds)[0]
            for index, bounds in enumerate(request.pages)
        )
        return HistoricalReceipt(request, destination, hashes)

    def iter_rows(self, receipt: HistoricalReceipt) -> Iterable[NormalizedRow]:
        """Stream canonical rows from a verified archive using effective definitions.

        Args:
            receipt: Archive receipt whose pages are reverified before decoding.

        Yields:
            Normalized rows in page and provider record order.

        Raises:
            ValueError: If the instrument master is absent, the receipt no longer matches,
                SDK metadata differs from the request, a market record is outside its ordered
                provider range, an instrument mapping is missing or ambiguous, or record fields
                cannot be normalized with the effective instrument definition.
            KeyError: If a decoded raw symbol has no configured alias.
            OSError: If a manifest or archived DBN page cannot be read.
            Warning: If the decoder reports a truncated or incomplete DBN page.
        """
        if self._instrument_master is None:
            raise ValueError("an instrument master is required to normalize DBN archives")
        if self.read_receipt(receipt.request, receipt.destination) != receipt:
            raise ValueError("archive no longer matches the registered receipt")
        schema = receipt.request.schema
        record_index = 0
        for index, bounds in enumerate(receipt.request.pages):
            store = self._decode(receipt.destination / f"page-{index:04d}" / "raw.dbn.zst")
            metadata = store.metadata
            _verify_metadata(metadata, receipt.request, bounds)
            for record in _unique_market_records(store, schema, bounds):
                raw = _mapping_for(metadata, record, schema)
                instrument_id = self._raw_symbol_aliases[raw]
                instrument = self._instrument_master.resolve(instrument_id, event_time_ns(record))
                yield from normalize_record(
                    record,
                    schema,
                    instrument,
                    record_index=record_index,
                    allow_order_ids=receipt.request.allow_order_ids,
                )
                record_index += 1

    def load(self, reference: DatasetRef) -> MarketDataset:
        """Load a logical dataset from its registered local checksum-bound archive.

        Args:
            reference: Logical dataset identity, schema, instrument, and half-open time range.

        Returns:
            Dataset containing normalized rows for the requested instrument and schema whose
            selected time field falls within ``[reference.start, reference.end)``.

        Raises:
            KeyError: If ``reference.dataset_id`` is not registered or a decoded raw symbol has
                no configured alias.
            ValueError: If the instrument master is absent, normalized provenance or schema
                differs, the requested time range extends beyond the archived request, or an
                archived record cannot be normalized with its effective instrument definition.
            OSError: If archive manifests or DBN pages cannot be read while verifying provenance
                or loading rows.
            Warning: If the decoder reports a truncated or incomplete DBN page.
        """
        receipt = self._archives[reference.dataset_id]
        master = self._instrument_master
        if master is None:
            raise ValueError("an instrument master is required for a logical dataset")
        if reference.provenance_id != self.normalized_provenance_id(receipt):
            raise ValueError("dataset reference does not match normalized provenance")
        start = _datetime_ns(reference.start)
        end = _datetime_ns(reference.end)
        if start < receipt.request.start_ns or end > receipt.request.end_ns:
            raise ValueError("dataset reference is outside the archived time request")
        columns = {
            DEPTH_EVENT_SCHEMA_ID: frozenset(DEPTH_EVENT_SCHEMA.names),
            FUTURES_TRADE_SCHEMA_ID: frozenset(FUTURES_TRADE_SCHEMA.names),
            OHLCV_SCHEMA_ID: NormalizedBar.__required_keys__,
        }
        version = reference.schema.version
        time_field = reference.schema.time_field
        if columns.get(version) != frozenset(reference.schema.fields) or time_field not in {
            "event_time",
            "received_at",
            "available_at",
        }:
            raise ValueError("dataset reference does not match a normalized historical schema")
        rows = []
        for row in self.iter_rows(receipt):
            if row["instrument_id"] != reference.instrument_id:
                continue
            if row["schema_id"] != version:
                continue
            time = row[time_field]
            if isinstance(time, int) and start <= time < end:
                rows.append(row)
        return MarketDataset(reference, tuple(rows))

    def publish_archive(
        self, receipt: HistoricalReceipt, store: Path
    ) -> tuple[PublishedDataset, ...]:
        """Normalize and atomically publish all immutable datasets from a verified archive.

        The method stages every normalized event group under one private archive root, writes
        an archive manifest, and exposes the children only after a no-replace root rename. A
        validation or write failure before that rename leaves no child dataset in ``store``.
        Replaying the same receipt verifies and returns the same committed child identities.

        Args:
            receipt: Verified archive whose DBN pages, metadata, mappings, and hashes are checked.
            store: Root directory for immutable archive publications.

        Returns:
            Published child datasets in deterministic event-kind/instrument/source order.

        Raises:
            ValueError: If the instrument master, normalized rows, or archive identity is invalid.
            OSError: If staging, fsync, atomic publication, or output verification fails.
        """
        if self._instrument_master is None:
            raise ValueError("an instrument master is required to publish an archive")
        rows = list(self.iter_rows(receipt))
        if not rows:
            raise ValueError("verified archive contains no market events")
        grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
        for row in rows:
            kind = {
                FUTURES_TRADE_SCHEMA_ID: "futures_trade",
                DEPTH_EVENT_SCHEMA_ID: "depth",
                OHLCV_SCHEMA_ID: "futures_bar",
            }.get(str(row["schema_id"]))
            if kind is None:
                raise ValueError(f"unsupported normalized schema {row['schema_id']!r}")
            grouped.setdefault((kind, str(row["instrument_id"]), str(row["source_id"])), []).append(
                dict(row)
            )
        page_versions = {
            str(
                _manifest(receipt.destination / f"page-{index:04d}" / "page.json").get(
                    "dbn_version", "unknown"
                )
            )
            for index in range(len(receipt.request.pages))
        }
        source_version = ",".join(sorted(page_versions))
        store.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".databento-archive.", suffix=".partial", dir=store))
        staged_children: list[PublishedDataset] = []
        try:
            child_root = staging / "datasets"
            for (kind, instrument_id, source_id), event_rows in sorted(grouped.items()):
                schema = {
                    "futures_trade": FUTURES_TRADE_SCHEMA,
                    "depth": DEPTH_EVENT_SCHEMA,
                    "futures_bar": FUTURES_BAR_SCHEMA,
                }[kind]
                if kind == "futures_bar":
                    for event_row in event_rows:
                        event_row["schema_id"] = FUTURES_BAR_SCHEMA_ID
                table = pa.Table.from_pylist(event_rows, schema=schema)
                publisher = {
                    "futures_trade": publish_futures_trade_dataset,
                    "depth": publish_depth_event_dataset,
                    "futures_bar": publish_futures_bar_dataset,
                }[kind]
                staged_children.append(
                    publisher(
                        table,
                        child_root,
                        instrument_master=self._instrument_master,
                        instrument_id=instrument_id,
                        source_id=source_id,
                        raw_source_sha256=receipt.provenance_id,
                        request_sha256=receipt.request.request_id,
                        source_version=source_version,
                    )
                )
            children = sorted(staged_children, key=lambda item: item.identity)
            manifest = {
                "archive_provenance_id": receipt.provenance_id,
                "request_id": receipt.request.request_id,
                "children": [
                    {"identity": dataset.identity, "path": f"datasets/{dataset.identity}"}
                    for dataset in children
                ],
            }
            archive_identity = artifact_id(
                "databento-published-archive-v1",
                {
                    "archive_provenance_id": receipt.provenance_id,
                    "request_id": receipt.request.request_id,
                    "children": [dataset.identity for dataset in children],
                },
            ).digest
            write_json_atomic(staging / "archive.json", manifest)
            fsync_tree(staging)
            final = store / archive_identity
            try:
                publish_staged_directory_noreplace(staging, final)
            except FileExistsError:
                if _manifest(final / "archive.json") != manifest:
                    raise ValueError(
                        "published archive identity conflicts with existing content"
                    ) from None
                for dataset in children:
                    verify_dataset(resolve_dataset(final / "datasets" / dataset.identity))
                shutil.rmtree(staging)
            return tuple(
                PublishedDataset(
                    final / "datasets" / dataset.identity, dataset.identity, dataset.row_count
                )
                for dataset in staged_children
            )
        except BaseException:
            if staging.exists():
                shutil.rmtree(staging)
            raise

    def normalized_provenance_id(self, receipt: HistoricalReceipt) -> str:
        """Bind normalized identity to immutable DBN, effective definitions, and symbol aliases.

        Args:
            receipt: Verified archive receipt whose normalized identity is being computed.

        Returns:
            Stable artifact digest over the archive, instrument definitions, symbol aliases,
            normalizer and adapter source, conversion and event-schema source, and DBN versions.

        Raises:
            ValueError: If no instrument master is configured or a page manifest is malformed.
            OSError: If an archive manifest or a source file used in the identity cannot be read.
        """
        if self._instrument_master is None:
            raise ValueError("an instrument master is required for normalized provenance")
        root = Path(__file__).parents[2]
        dbn_versions = tuple(
            sorted(
                {
                    cast(
                        str,
                        _manifest(receipt.destination / f"page-{index:04d}" / "page.json").get(
                            "dbn_version", "unknown"
                        ),
                    )
                    for index, _ in enumerate(receipt.request.pages)
                }
            )
        )
        return artifact_id(
            "databento-normalization-v1",
            {
                "archive": receipt.provenance_id,
                "instrument_master": self._instrument_master.content_sha256,
                "raw_symbol_aliases": self._raw_symbol_aliases,
                "normalizer_sha256": file_sha256(Path(__file__).with_name("normalize.py")),
                "adapter_sha256": file_sha256(Path(__file__)),
                "instrument_conversion_sha256": file_sha256(root / "market_data/futures/specs.py"),
                "event_schema_sha256": file_sha256(root / "market_data/event_schemas.py"),
                "dbn_versions": dbn_versions,
            },
        ).digest
