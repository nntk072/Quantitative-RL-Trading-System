"""Content-addressed store and bounded executor for technical feature-node outputs.

CAUSAL-FEATURE-GRAPH items 3, 4 and 11, for the eleven technical families. Each family on each
timeframe is one node. Its output frame is stored under a key built from the node's content hash
(definition, configuration, bars source hash, upstream hashes and implementation), the code identity
and the feature cache version. A configuration change therefore recomputes only the nodes whose
hash changed. Independent missing nodes are computed in a pool bounded by ``MAX_BUILD_WORKERS``.

The stored frames are raw, before normalization. Normalization and the cross-family matrix stages
still run on the assembled matrix, so a node's stored output does not depend on fit state.

Session VWAP (``vwap_dist`` on the primary block, present only when the bars carry ``session_id``) is
declared as a data-dependent node. It is recomputed on each build and is not stored.

The same node-store machinery backs the primary families of ``primary_family_nodes``; ``map_bounded``
is the bounded pool both use.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import pandas as pd
from omegaconf import DictConfig

from artifacts.atomic import write_text_atomic
from features.pipeline.feature_cache_identity import (
    FEATURE_CACHE_VERSION,
    feature_matrix_logical_hash,
)
from features.pipeline.feature_graph import FeatureGraph
from features.pipeline.feature_registry import code_identity, technical_nodes
from features.technical.indicators import (
    TECHNICAL_FAMILIES,
    VWAP_FAMILY,
    technical_families,
    technical_family_frame,
)

T = TypeVar("T")
U = TypeVar("U")
MAX_BUILD_WORKERS = 4
NODE_STORE_SCHEMA = "feature-node-output-v1"
# Bar columns that any node may read. Missing ones are skipped in the source hash. The activity
# columns are the ones ``activity_series`` reads, so a change of activity source is a source change.
SOURCE_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "session_id",
    "tick_count",
    "tickvol",
    "vol",
)


@dataclass(frozen=True)
class NodeBuildReport:
    """Which technical nodes a build reused from the store and which it computed.

    Attributes:
        reused: Node ids whose output came from the store.
        computed: Node ids computed in this build.
    """

    reused: tuple[str, ...] = ()
    computed: tuple[str, ...] = ()


@dataclass
class NodeOutputStore:
    """Content-addressed store of node output frames, in memory or in a directory.

    Each entry is one parquet file and one sidecar holding the frame's logical content hash. A read
    whose sidecar is missing or does not match the parquet is a miss, so a damaged entry is
    recomputed and never returned.

    Attributes:
        root: Directory for the on-disk store, or None for an in-process store.
    """

    root: Path | None = None
    _memory: dict[str, pd.DataFrame] = field(default_factory=dict)

    def get(
        self, key: str, *, digest: Callable[[pd.DataFrame], str] = feature_matrix_logical_hash
    ) -> pd.DataFrame | None:
        """Return the stored frame for a key, or None on a miss.

        Args:
            key: Storage key from :func:`node_storage_key`.
            digest: Logical content hash the entry was written with. Matrix nodes use the default;
                row-table sidecars use ``table_logical_hash``.

        Returns:
            A copy of the stored frame, or None when the entry is absent or does not verify.
        """
        if self.root is None:
            stored = self._memory.get(key)
            return None if stored is None else stored.copy()
        parquet_path, sidecar_path = self._paths(key)
        if not (parquet_path.is_file() and sidecar_path.is_file()):
            return None
        try:
            frame = pd.read_parquet(parquet_path)
        except (OSError, ValueError):
            return None
        recorded = sidecar_path.read_text(encoding="utf-8").strip()
        return frame if recorded == digest(frame) else None

    def put(
        self,
        key: str,
        frame: pd.DataFrame,
        *,
        digest: Callable[[pd.DataFrame], str] = feature_matrix_logical_hash,
    ) -> None:
        """Store a frame under a key, replacing any previous entry.

        Args:
            key: Storage key from :func:`node_storage_key`.
            frame: Node output to store.
            digest: Logical content hash recorded beside the entry; see :meth:`get`.
        """
        if self.root is None:
            self._memory[key] = frame.copy()
            return
        parquet_path, sidecar_path = self._paths(key)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{key[:16]}.", suffix=".parquet", dir=parquet_path.parent
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        try:
            frame.to_parquet(temporary_path)
            os.replace(temporary_path, parquet_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        write_text_atomic(sidecar_path, digest(frame) + "\n")

    def _paths(self, key: str) -> tuple[Path, Path]:
        """Return the parquet and sidecar paths for a key in the on-disk store.

        Args:
            key: Storage key.

        Returns:
            ``(parquet path, logical-hash sidecar path)``.

        Raises:
            RuntimeError: If the store has no directory.
        """
        if self.root is None:
            raise RuntimeError("in-process store has no paths")
        return self.root / f"{key}.parquet", self.root / f"{key}.logical"


def node_storage_key(node_hash: str, identity: str) -> str:
    """Return the store key for one node: its content hash, the code identity and the cache version.

    Args:
        node_hash: Content hash of the node from ``FeatureGraph.content_hashes``.
        identity: Code identity digest from ``feature_registry.code_identity``.

    Returns:
        Hex sha256 digest used as the entry name.
    """
    payload = {
        "schema": NODE_STORE_SCHEMA,
        "feature_cache_version": FEATURE_CACHE_VERSION,
        "code_identity": identity,
        "node": node_hash,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bars_source_hash(bars: pd.DataFrame) -> str:
    """Digest the bar content a technical family can read.

    Args:
        bars: Bars of one timeframe, with a datetime index.

    Returns:
        Logical content hash over the index and the source columns that are present.
    """
    columns = [column for column in SOURCE_COLUMNS if column in bars.columns]
    return feature_matrix_logical_hash(bars[columns])


def check_workers(max_workers: int) -> None:
    """Refuse a worker count outside the bounded pool.

    Args:
        max_workers: Requested parallelism.

    Raises:
        ValueError: If the count is below 1 or above ``MAX_BUILD_WORKERS``.
    """
    if not 1 <= max_workers <= MAX_BUILD_WORKERS:
        raise ValueError(f"build_workers must be between 1 and {MAX_BUILD_WORKERS}")


def map_bounded(items: Sequence[T], function: Callable[[T], U], max_workers: int) -> list[U]:
    """Apply a function to each item, in a pool bounded by ``max_workers``, keeping item order.

    Args:
        items: Independent work items.
        function: Pure function of one item; it must not share mutable state with the others.
        max_workers: Pool size, from 1 to ``MAX_BUILD_WORKERS``.

    Returns:
        The results, in the order of ``items``.

    Raises:
        ValueError: If ``max_workers`` is outside the bounded pool.
    """
    check_workers(max_workers)
    if max_workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
            return list(pool.map(function, items))
    return [function(item) for item in items]


def build_technical_blocks(
    bars_by_timeframe: Mapping[str, pd.DataFrame],
    feature_cfg: DictConfig,
    *,
    store: NodeOutputStore | None = None,
    max_workers: int = 1,
) -> tuple[dict[str, pd.DataFrame], NodeBuildReport]:
    """Build the technical block of every timeframe, reusing stored node outputs.

    Each returned block equals ``build_indicators(bars, feature_cfg)`` for its timeframe, column
    for column and value for value. Without a store, every node is computed; with a store, a node
    whose storage key is present is read back instead.

    Args:
        bars_by_timeframe: Uppercase timeframe label to bars, with a datetime index.
        feature_cfg: The resolved ``features`` configuration node.
        store: Optional node store. Reuse and writes happen only when it is given.
        max_workers: Bounded pool size for independent missing nodes, from 1 to ``MAX_BUILD_WORKERS``.

    Returns:
        The technical block per timeframe, and the report of reused and computed node ids.

    Raises:
        ValueError: If ``max_workers`` is outside the bounded pool.
    """
    check_workers(max_workers)
    timeframes = list(bars_by_timeframe)
    node_keys: dict[tuple[str, str], str] = {}
    if store is not None:
        identity = code_identity()
        source_hashes = {tf: bars_source_hash(bars) for tf, bars in bars_by_timeframe.items()}
        hashes = FeatureGraph(technical_nodes(feature_cfg, timeframes)).content_hashes(
            source_hashes
        )
        for tf in timeframes:
            for family in TECHNICAL_FAMILIES:
                node_keys[(tf, family)] = node_storage_key(hashes[f"{tf}.{family}"], identity)

    frames: dict[tuple[str, str], pd.DataFrame] = {}
    reused: list[str] = []
    missing: list[tuple[str, str]] = []
    for tf in timeframes:
        for family in TECHNICAL_FAMILIES:
            hit = None if store is None else store.get(node_keys[(tf, family)])
            if hit is None:
                missing.append((tf, family))
            else:
                frames[(tf, family)] = hit
                reused.append(f"{tf}.{family}")

    def compute(item: tuple[str, str]) -> pd.DataFrame:
        """Compute one missing technical node from its bars.

        Args:
            item: ``(timeframe, family)`` of the node.

        Returns:
            The family frame, as ``build_indicators`` would emit it.
        """
        tf, family = item
        return technical_family_frame(bars_by_timeframe[tf], feature_cfg, family)

    computed_frames = map_bounded(missing, compute, max_workers)
    for item, frame in zip(missing, computed_frames, strict=True):
        frames[item] = frame
        if store is not None:
            store.put(node_keys[item], frame)

    blocks: dict[str, pd.DataFrame] = {}
    for tf in timeframes:
        bars = bars_by_timeframe[tf]
        parts: list[pd.DataFrame] = []
        for family in technical_families(bars, feature_cfg):
            if family == VWAP_FAMILY:
                parts.append(technical_family_frame(bars, feature_cfg, family))
            else:
                # A stored frame read back from parquet loses its index frequency; the bars' own
                # index is re-attached so a reused block equals a computed one.
                parts.append(frames[(tf, family)].set_axis(bars.index, axis=0))
        blocks[tf] = pd.concat(parts, axis=1)
    report = NodeBuildReport(
        reused=tuple(reused),
        computed=tuple(f"{tf}.{family}" for tf, family in missing),
    )
    return blocks, report


__all__: list[str] = [
    "MAX_BUILD_WORKERS",
    "NODE_STORE_SCHEMA",
    "NodeBuildReport",
    "NodeOutputStore",
    "SOURCE_COLUMNS",
    "bars_source_hash",
    "build_technical_blocks",
    "map_bounded",
    "node_storage_key",
]
