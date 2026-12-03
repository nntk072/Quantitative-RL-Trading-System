"""Content-addressed stage nodes: the runner that keys each inline builder stage like a block node.

CAUSAL-FEATURE-GRAPH items 3 and 11. An inline stage of ``build_features`` (London distance, PO3
state, session levels, trader context and so on) is one node. Its storage key is built by
``block_node_store.run_block_jobs`` from the digest of each source frame, the parameters, the code
identity and the feature cache version, exactly as a block node is keyed. The sources are the frames
the stage reads and the parameters are every other value it reads, so a changed input or parameter
recomputes that node, and a node whose inputs are unchanged is read back from the store.

Without a store the runner calls the stage function directly, so the matrix is the batch
computation. With a store the stored frame is returned only when its logical hash verifies, and it is
re-indexed to the target index, so a reused stage equals a computed one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - typing only; runtime imports stay lazy to avoid a cycle.
    from features.pipeline.block_node_store import BlockBuildReport
    from features.pipeline.technical_node_store import NodeOutputStore

# The block runner has the signature of ``block_node_store.run_block_jobs``.
RunBlockJobs = Callable[..., tuple[dict[str, pd.DataFrame], "BlockBuildReport"]]


@dataclass
class StageRunner:
    """Runs one builder stage as a content-addressed node, or directly when there is no store.

    Attributes:
        store: Node store, or None for the direct batch computation.
        identity: Code identity digest, used only with a store.
        runner: The block runner the stage goes through. The builder passes its own reference so a
            caller that wraps it observes every stage.
        reused: Node names read back from the store, in call order.
        computed: Node names computed in this build, in call order.
    """

    store: NodeOutputStore | None = None
    identity: str = ""
    runner: RunBlockJobs | None = None
    reused: list[str] = field(default_factory=list)
    computed: list[str] = field(default_factory=list)

    def run(
        self,
        name: str,
        *,
        index: pd.Index,
        sources: Mapping[str, pd.DataFrame],
        params: Mapping[str, Any],
        compute: Callable[[], pd.DataFrame],
    ) -> pd.DataFrame:
        """Return the output of one stage, reusing its stored node when the key is present.

        Args:
            name: Node id of the stage, unique within one call.
            index: Index the stage output is aligned to.
            sources: Each frame the stage reads, by name. Every column read must be included.
            params: JSON-serializable values the stage reads that are not in ``sources``.
            compute: Zero-argument pure function returning the stage output on ``index``.

        Returns:
            The stage output.

        Raises:
            ValueError: If the computed output is not aligned to ``index``.
        """
        if self.store is None:
            return compute()
        # Imported here: block_node_store reaches feature_registry, which reaches the PO3 stage.
        from features.pipeline.block_node_store import BlockJob, run_block_jobs

        runner = run_block_jobs if self.runner is None else self.runner
        job = BlockJob(name=name, sources=sources, params=params, index=index, compute=compute)
        frames, report = runner([job], store=self.store, identity=self.identity, max_workers=1)
        self.reused.extend(report.reused)
        self.computed.extend(report.computed)
        return frames[name]

    def run_sidecar(
        self,
        name: str,
        *,
        sources: Mapping[str, pd.DataFrame],
        params: Mapping[str, Any],
        compute: Callable[[], pd.DataFrame],
    ) -> pd.DataFrame:
        """Return a row-table sidecar output, reusing its stored node when the key is present.

        A sidecar has its own length and dtypes and is not aligned to the bar index, so it is keyed by
        its name, its sources and its parameters exactly as a stage is, but stored and verified with
        the row-table digest. It is the output of a detector whose main output is index-aligned; the
        caller computes both from one pass when either is missing.

        Args:
            name: Node id of the sidecar, unique within one call.
            sources: Each frame the sidecar reads, by name.
            params: JSON-serializable values the sidecar reads that are not in ``sources``.
            compute: Zero-argument pure function returning the sidecar frame.

        Returns:
            The sidecar frame, as computed or as read back from the store.
        """
        if self.store is None:
            return compute()
        # Imported here for the same cycle reason as ``run``.
        from features.pipeline.block_node_store import block_storage_key, source_digest
        from features.pipeline.feature_cache_identity import table_logical_hash

        digests = {source: source_digest(frame) for source, frame in sources.items()}
        key = block_storage_key(name, digests, params, self.identity)
        hit = self.store.get(key, digest=table_logical_hash)
        if hit is not None:
            self.reused.append(name)
            return hit
        frame = compute()
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"sidecar {name} must be a DataFrame")
        self.store.put(key, frame, digest=table_logical_hash)
        self.computed.append(name)
        return frame


def select_columns(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Return the named columns that the frame carries, in the given order.

    Args:
        frame: Frame to select from.
        names: Candidate column names; absent ones are skipped.

    Returns:
        A copy of the present columns, possibly with no columns.
    """
    return frame[[name for name in names if name in frame.columns]].copy()


def new_columns(result: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Return the columns a stage added to its working frame, in the order it added them.

    Args:
        result: Working frame after the stage ran.
        base: Frame the stage started from.

    Returns:
        The columns of ``result`` that ``base`` does not carry.
    """
    return result.drop(columns=[column for column in base.columns if column in result.columns])


def unprefix(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Return the columns carrying a prefix, with the prefix removed.

    Args:
        frame: Frame whose columns a stage prefixed to keep several outputs in one node.
        prefix: Prefix to select and strip.

    Returns:
        The selected columns under their original names.
    """
    selected = frame[[str(c) for c in frame.columns if str(c).startswith(prefix)]].copy()
    selected.columns = [str(c)[len(prefix) :] for c in selected.columns]
    return selected


__all__ = ["RunBlockJobs", "StageRunner", "new_columns", "select_columns", "unprefix"]
