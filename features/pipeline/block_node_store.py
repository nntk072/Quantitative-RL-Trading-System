"""Content-addressed node outputs for timeframe and structure blocks, computed in the bounded pool.

CAUSAL-FEATURE-GRAPH items 3, 4 and 11. A block job is one pure computation of a feature block from
named source frames and an explicit parameter mapping: a per-timeframe opt-in block, a sweep block,
a higher-timeframe structure block, the M1 structure block. Its stored output is keyed by the
block name, the digest of each source frame, the parameters, the code identity and the feature
cache version, so a rebuild recomputes a block only when one of those changed.

Independent missing jobs run in ``technical_node_store.map_bounded`` with the same bound as the
technical nodes (1 to ``MAX_BUILD_WORKERS``). A stored output is read back only when its logical
hash verifies, and it is re-indexed to the job's index, so a reused block equals a computed one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from features.pipeline.feature_cache_identity import (
    FEATURE_CACHE_VERSION,
    feature_matrix_logical_hash,
)
from features.pipeline.technical_node_store import (
    NodeOutputStore,
    bars_source_hash,
    check_workers,
    map_bounded,
)

BLOCK_NODE_SCHEMA = "feature-block-node-v1"
_BAR_SOURCE_COLUMNS = frozenset({"open", "high", "low", "close", "volume", "tick_count", "tickvol"})


@dataclass(frozen=True)
class BlockJob:
    """One block node: a pure computation of a feature block from its sources and parameters.

    Attributes:
        name: Node id, for example ``"M5.fvg"`` or ``"M1.structure"``; unique within one build.
        sources: Named source frames the block reads. Each is digested into the storage key.
        params: JSON-serializable configuration of the block. Every value it reads belongs here.
        index: The index the block's output is aligned to; a stored output is re-indexed to it.
        compute: Zero-argument pure function returning the block frame on ``index``.
    """

    name: str
    sources: Mapping[str, pd.DataFrame]
    params: Mapping[str, Any]
    index: pd.Index
    compute: Callable[[], pd.DataFrame]


@dataclass(frozen=True)
class BlockBuildReport:
    """Which block nodes a build reused from the store and which it computed.

    Attributes:
        reused: Node ids whose output came from the store.
        computed: Node ids computed in this build.
    """

    reused: tuple[str, ...] = ()
    computed: tuple[str, ...] = ()


def source_digest(frame: pd.DataFrame) -> str:
    """Digest one source frame: bar content when it carries bar columns, otherwise its full content.

    Args:
        frame: A source frame of a block job.

    Returns:
        Logical content hash of the frame.
    """
    if _BAR_SOURCE_COLUMNS.intersection(frame.columns):
        return bars_source_hash(frame)
    return feature_matrix_logical_hash(frame)


def block_storage_key(
    name: str, source_digests: Mapping[str, str], params: Mapping[str, Any], identity: str
) -> str:
    """Return the store key of one block node.

    Args:
        name: Node id of the block.
        source_digests: Digest of each named source frame.
        params: Block parameters, JSON-serializable.
        identity: Code identity digest from ``feature_registry.code_identity``.

    Returns:
        Hex sha256 digest used as the entry name.

    Raises:
        TypeError: If a parameter is not JSON-serializable.
    """
    payload = {
        "schema": BLOCK_NODE_SCHEMA,
        "feature_cache_version": FEATURE_CACHE_VERSION,
        "code_identity": identity,
        "block": name,
        "sources": dict(sorted(source_digests.items())),
        "params": params,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_block_jobs(
    jobs: Sequence[BlockJob],
    *,
    store: NodeOutputStore | None,
    identity: str,
    max_workers: int = 1,
) -> tuple[dict[str, pd.DataFrame], BlockBuildReport]:
    """Return the output of each block job, reusing stored outputs and computing the rest in the pool.

    Args:
        jobs: Independent block jobs with unique names.
        store: Optional node store. Reuse and writes happen only when it is given.
        identity: Code identity digest; used only with a store.
        max_workers: Bounded pool size for the missing jobs, from 1 to the pool bound.

    Returns:
        The output of every job keyed by node id, in job order, and the reuse report.

    Raises:
        ValueError: If ``max_workers`` is outside the bounded pool, a name repeats, or a computed
            output is not aligned to its job's index.
    """
    check_workers(max_workers)
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("block job names must be unique within one build")

    keys: dict[str, str] = {}
    if store is not None:
        for job in jobs:
            digests = {name: source_digest(frame) for name, frame in job.sources.items()}
            keys[job.name] = block_storage_key(job.name, digests, job.params, identity)

    frames: dict[str, pd.DataFrame] = {}
    reused: list[str] = []
    missing: list[BlockJob] = []
    for job in jobs:
        hit = None if store is None else store.get(keys[job.name])
        if hit is None:
            missing.append(job)
        else:
            frames[job.name] = hit.set_axis(job.index, axis=0)
            reused.append(job.name)

    computed_frames = map_bounded(missing, lambda job: job.compute(), max_workers)
    for job, frame in zip(missing, computed_frames, strict=True):
        if not frame.index.equals(job.index):
            raise ValueError(f"block {job.name} is not aligned to its declared index")
        # Re-attach the job's index so a computed output and a reused one carry the same index.
        aligned = frame.set_axis(job.index, axis=0)
        frames[job.name] = aligned
        if store is not None:
            store.put(keys[job.name], aligned)

    ordered = {job.name: frames[job.name] for job in jobs}
    report = BlockBuildReport(
        reused=tuple(reused),
        computed=tuple(job.name for job in missing),
    )
    return ordered, report


__all__ = [
    "BLOCK_NODE_SCHEMA",
    "BlockBuildReport",
    "BlockJob",
    "block_storage_key",
    "run_block_jobs",
    "source_digest",
]
