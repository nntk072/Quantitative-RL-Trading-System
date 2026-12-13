"""Content-addressed node outputs for the M1 families computed outside the technical block.

CAUSAL-FEATURE-GRAPH items 3, 4 and 11, for the primary-timeframe families that depend only on the
primary bars and on each other: session levels, the previous-day range, ATR(5), volume spike, wick
ratio and sweep velocity. Each family is one node. Its output frame is stored under the node's
content hash, the code identity and the feature cache version, as the technical nodes are. A
rebuild therefore recomputes a family only when its own definition, the primary bars it reads, or
its upstream family changed.

Families run in two waves. The first wave reads only the bars. The second wave, sweep velocity,
reads the session levels and ATR(5) of the first wave. Each wave is computed in the bounded pool of
``technical_node_store.map_bounded``. The outputs equal the inline computations of
``build_features`` column for column and value for value.

Not covered: the structure family, higher-timeframe blocks, the London distance (its inputs are
tied to the PD-context block), the NY session clock (its inputs include the session configuration)
and the opt-in blocks. Those remain in the sequential builder stages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from features.pipeline.feature_graph import FeatureGraph, FeatureNode
from features.pipeline.feature_registry import code_identity
from features.pipeline.technical_node_store import (
    NodeOutputStore,
    bars_source_hash,
    check_workers,
    map_bounded,
    node_storage_key,
)
from features.technical.indicators import atr, sweep_velocity, volume_spike, wick_ratio
from features.technical.structure import detect_session_levels
from market_data.transforms.activity import activity_series

PRIMARY = "M1"
PRIMARY_BARS_ID = f"{PRIMARY}.bars"
# Families in declaration order, with the wave each one belongs to.
FIRST_WAVE: tuple[str, ...] = (
    "session_levels",
    "prev_day_range",
    "atr_5",
    "volume_spike",
    "wick_ratio",
)
SECOND_WAVE: tuple[str, ...] = ("sweep_velocity",)
PRIMARY_FAMILIES: tuple[str, ...] = (*FIRST_WAVE, *SECOND_WAVE)
SESSION_COLUMNS: tuple[str, ...] = (
    "asian_high",
    "asian_low",
    "london_high",
    "london_low",
    "prev_day_close",
)
PREV_DAY_COLUMNS: tuple[str, ...] = ("prev_day_high", "prev_day_low")
VOLUME_SPIKE_WINDOW = 20
ATR_PERIOD = 5


@dataclass(frozen=True)
class FamilyBuildReport:
    """Which primary-family nodes a build reused from the store and which it computed.

    Attributes:
        reused: Node ids whose output came from the store.
        computed: Node ids computed in this build.
        unavailable: Node ids whose inputs are absent, so they produce no output.
    """

    reused: tuple[str, ...] = ()
    computed: tuple[str, ...] = ()
    unavailable: tuple[str, ...] = ()


def _node_id(family: str) -> str:
    """Return the declared node id of a primary family.

    Args:
        family: Family name, for example ``"atr_5"``.

    Returns:
        The node id ``"M1.<family>"``.
    """
    return f"{PRIMARY}.{family}"


def _compute(
    family: str, primary: pd.DataFrame, upstream: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """Compute one primary family from the bars and, for sweep velocity, its first-wave inputs.

    Args:
        family: Family name in ``PRIMARY_FAMILIES``.
        primary: Primary M1 bars with OHLC and a datetime index.
        upstream: Frames of the first wave, keyed by family, for the second wave.

    Returns:
        The family frame with the family's output columns, aligned to ``primary.index``.

    Raises:
        ValueError: If the family is unknown or a volume spike is requested without activity.
    """
    if family == "session_levels":
        return detect_session_levels(primary)[list(SESSION_COLUMNS)]
    if family == "prev_day_range":
        return detect_session_levels(primary)[list(PREV_DAY_COLUMNS)]
    if family == "atr_5":
        return atr(primary, period=ATR_PERIOD).rename("atr_5").to_frame()
    if family == "volume_spike":
        activity = activity_series(primary)
        if activity is None:
            raise ValueError("volume_spike needs tick-count or volume activity")
        return volume_spike(activity, window=VOLUME_SPIKE_WINDOW).rename("volume_spike").to_frame()
    if family == "wick_ratio":
        return wick_ratio(primary).rename("wick_ratio").to_frame()
    if family == "sweep_velocity":
        levels = upstream["session_levels"]
        return sweep_velocity(
            primary,
            london_high=levels["london_high"],
            london_low=levels["london_low"],
            asian_high=levels["asian_high"],
            asian_low=levels["asian_low"],
            atr_period=ATR_PERIOD,
        )
    raise ValueError(f"unknown primary family: {family!r}")


def _family_hashes(
    nodes: Mapping[str, FeatureNode], families: Sequence[str], primary: pd.DataFrame
) -> dict[str, str]:
    """Return the content hash of each primary-family node from the declared graph.

    Args:
        nodes: Declared nodes keyed by node id; must contain ``M1.bars`` and each family node.
        families: Families to hash.
        primary: Primary bars whose source hash is part of every node hash.

    Returns:
        Mapping from family name to node content hash.
    """
    subgraph = [nodes[PRIMARY_BARS_ID], *(nodes[_node_id(family)] for family in families)]
    hashes = FeatureGraph(subgraph).content_hashes({PRIMARY: bars_source_hash(primary)})
    return {family: hashes[_node_id(family)] for family in families}


def build_primary_families(
    primary: pd.DataFrame,
    *,
    nodes: Mapping[str, FeatureNode] | None = None,
    store: NodeOutputStore | None = None,
    max_workers: int = 1,
) -> tuple[dict[str, pd.DataFrame], FamilyBuildReport]:
    """Build the primary families, reusing stored node outputs and computing the rest in waves.

    Without ``nodes`` no content hash can be formed, so the store is not used and every family is
    computed. With ``nodes`` (the declared graph of the build) and a store, a family whose storage
    key is present is read back instead of recomputed.

    Args:
        primary: Primary M1 bars with OHLC, optional activity columns and a datetime index.
        nodes: Declared feature nodes keyed by node id, from ``registry_nodes``. Optional.
        store: Optional node store. Reuse and writes happen only when both ``store`` and ``nodes``
            are given.
        max_workers: Bounded pool size for independent missing families, from 1 to the pool bound.

    Returns:
        The frame of each available family, and the report of reused, computed and unavailable
        node ids. A family without activity is absent from the frames and reported unavailable.

    Raises:
        ValueError: If ``max_workers`` is outside the bounded pool.
    """
    check_workers(max_workers)
    # The volume spike needs activity; without it the family is absent, as in the builder.
    has_activity = activity_series(primary) is not None
    available = [f for f in PRIMARY_FAMILIES if f != "volume_spike" or has_activity]
    unavailable = () if has_activity else (_node_id("volume_spike"),)
    keys: dict[str, str] = {}
    if store is not None and nodes is not None:
        hashes = _family_hashes(nodes, available, primary)
        identity = code_identity()
        keys = {family: node_storage_key(hashes[family], identity) for family in available}

    frames: dict[str, pd.DataFrame] = {}
    reused: list[str] = []
    computed: list[str] = []
    for wave in (FIRST_WAVE, SECOND_WAVE):
        missing: list[str] = []
        for family in wave:
            if family not in available:
                continue
            hit = None if store is None or family not in keys else store.get(keys[family])
            if hit is None:
                missing.append(family)
            else:
                frames[family] = hit.set_axis(primary.index, axis=0)
                reused.append(_node_id(family))
        results = map_bounded(
            missing,
            lambda family: _compute(family, primary, frames),
            max_workers,
        )
        for family, frame in zip(missing, results, strict=True):
            frames[family] = frame
            computed.append(_node_id(family))
            if store is not None and family in keys:
                store.put(keys[family], frame)
    report = FamilyBuildReport(
        reused=tuple(reused),
        computed=tuple(computed),
        unavailable=unavailable,
    )
    return frames, report


__all__ = [
    "PRIMARY_FAMILIES",
    "FamilyBuildReport",
    "build_primary_families",
]
