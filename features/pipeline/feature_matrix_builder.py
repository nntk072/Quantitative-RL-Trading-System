"""Build configured market features on a causal minute-level time index.

Technical indicators, structure, SMT, liquidity, session, and trade-setup
features are calculated on their configured source timeframes. Higher-timeframe
results are forward-filled onto the primary minute series only after the source
bar closes, preserving causal timing for the simulation and live consumers.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from artifacts.atomic import write_json_atomic, write_text_atomic
from configuration.paths import repository_root
from features.context.entry_ideas import build_entry_idea_features  # noqa: F401 (patch target)
from features.context.swing_retracement import SWING_LEVELS
from features.pipeline.block_node_store import BlockJob, run_block_jobs
from features.pipeline.context_stage_nodes import (
    decision_close_column,
    entry_idea_flag_columns,
    htf_distance_columns,
    london_distance_columns,
    ltf_structure_columns,
    pd_context_columns,
    trader_context_columns,
)
from features.pipeline.feature_build_inputs import (
    DEFAULT_MTF_CONTEXT_TIMEFRAMES,
    configured_feature_timeframes,
    feature_block_enabled,
    resample_market_pair,
    source_timeframe_training_mask,
    split_raw_fvg_features,
)
from features.pipeline.feature_cache_identity import (
    FEATURE_CACHE_VERSION,
    feature_cache_content_hash,
    feature_cache_logical_path,
    feature_matrix_logical_hash,
    table_logical_hash,
)
from features.pipeline.feature_graph import FeatureGraph, assert_output_layout
from features.pipeline.feature_registry import code_identity, registry_nodes
from features.pipeline.normalization import (
    apply_rolling_zscore_state,
    fit_rolling_zscore_state,
    rolling_zscore,
)
from features.pipeline.po3_stage import append_po3_state_features
from features.pipeline.po3_stage_nodes import po3_full_columns, po3_tag_columns
from features.pipeline.primary_family_nodes import build_primary_families
from features.pipeline.session_stage import append_session_features
from features.pipeline.stage_nodes import StageRunner
from features.pipeline.structure_stage import append_structure_features
from features.pipeline.technical_node_store import (
    MAX_BUILD_WORKERS,
    NodeOutputStore,
    build_technical_blocks,
)
from features.pipeline.timeframe_block_nodes import (
    entry_idea_job,
    fvg_job,
    htf_pd_distance_job,
    htf_structure_job,
    liquidity_jobs,
    m1_structure_job,
    order_block_job,
    smt_job,
)
from features.technical.indicators import ny_session_clock
from features.technical.streaming_swings import checked_swing_engine
from features.technical.structure import TIMEFRAME_CONFIG
from market_data.transforms.activity import activity_series
from market_data.transforms.align import align_timeframes, timeframe_close_times
from market_data.transforms.resample import resample
from market_data.transforms.session_schedule import scheduled_session_close_map

_DEFAULT_HTF_TIMEFRAMES = DEFAULT_MTF_CONTEXT_TIMEFRAMES
# Capped normalised FVG distance: value used when no zone is active nearby.
_FVG_DIST_CAP = 5.0
# Kept off the z-score path: prices for the stop ladder, and the 0/1 retest
# and active flags the entry gate reads on any timeframe prefix.


def _align_block(
    spine: pd.Index,
    timeframe: str,
    block: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    completed_bars: bool,
    scheduled_closes: dict[str, str],
    session_start: str,
) -> pd.DataFrame:
    """Causally align one higher-timeframe block onto the spine: the output of one align node.

    The availability of each row is the close of its source bar (clipped to the scheduled close), as in
    ``align_blocks``. The result carries only the aligned columns.

    Args:
        spine: Index of the target rows.
        timeframe: Timeframe label of the block; prefixes its columns.
        block: Higher-timeframe feature block on the bars index.
        bars: Bars the block was computed from; their index gives the availability times.
        completed_bars: Whether to shift blocks that lack close timestamps.
        scheduled_closes: Date-specific scheduled close times.
        session_start: Session start used to clip availability.

    Returns:
        The aligned block columns, indexed on ``spine``.
    """
    close_times = timeframe_close_times(bars, timeframe, scheduled_closes, session_start)
    return align_timeframes(
        pd.DataFrame(index=spine),
        {timeframe: block},
        completed_bars=completed_bars,
        availability_times={timeframe: close_times},
    )


def _zscore_node(
    stages: StageRunner,
    name: str,
    frame: pd.DataFrame,
    *,
    train_mask: pd.Series | None,
    window: int,
    mode: str,
) -> pd.DataFrame:
    """Train-only rolling z-score of one frame, keyed as a frame node when the runner has a store.

    The node output is a frame. The fit state that a persisted run also records is a JSON side product
    and stays inline in the builder: it is computed from the same frame and mask only when requested.

    Args:
        stages: Stage runner; without a store the z-score is computed directly.
        name: Node id, unique within one build.
        frame: Frame to normalize, on its final spine.
        train_mask: Boolean training selector, or None for unmasked statistics.
        window: Rolling window in rows.
        mode: Normalization mode.

    Returns:
        The normalized frame, equal to ``rolling_zscore`` on the same inputs.
    """
    if stages.store is None:
        return rolling_zscore(frame, window=window, train_mask=train_mask, mode=mode)
    params = {
        "window": int(window),
        "mode": str(mode),
        "frame_sha256": table_logical_hash(frame),
        "train_mask_sha256": (
            None
            if train_mask is None
            else table_logical_hash(pd.DataFrame({"train_mask": train_mask}))
        ),
    }
    return stages.run(
        name,
        index=frame.index,
        sources={},
        params=params,
        compute=partial(rolling_zscore, frame, window=window, train_mask=train_mask, mode=mode),
    )


def _technical_timeframes(feat_cfg: DictConfig) -> list[str]:
    """Return the uppercase timeframes whose technical blocks one build needs, primary first.

    Args:
        feat_cfg: The resolved ``features`` configuration node.

    Returns:
        ``M1`` followed by each configured higher timeframe, without repeats.
    """
    htf_cfg_tfs = getattr(feat_cfg, "htf_timeframes", None)
    htf_tfs = list(htf_cfg_tfs) if htf_cfg_tfs is not None else list(_DEFAULT_HTF_TIMEFRAMES)
    return list(dict.fromkeys(["M1", *(str(tf).upper() for tf in htf_tfs)]))


def _normalization_configuration_sha256(cfg: DictConfig | None, *, mode: str, window: int) -> str:
    """Hash only configuration that defines feature values and their fit.

    Args:
        cfg: Resolved run config whose feature, strategy, session, and data settings matter.
        mode: Normalization fit mode.
        window: Rolling-statistic lookback in bars.

    Returns:
        SHA-256 digest for the feature and normalization configuration.
    """
    payload: dict[str, Any] = {
        "feature_cache_version": FEATURE_CACHE_VERSION,
        "mode": mode,
        "window": int(window),
    }
    if cfg is not None:
        feature_cfg = OmegaConf.select(cfg, "features", default={})
        strategy_cfg = OmegaConf.select(cfg, "strategy", default={})
        session_cfg = OmegaConf.select(cfg, "session", default={})
        payload["features"] = (
            OmegaConf.to_container(feature_cfg, resolve=True)
            if OmegaConf.is_config(feature_cfg)
            else feature_cfg
        )
        payload["strategy"] = (
            OmegaConf.to_container(strategy_cfg, resolve=True)
            if OmegaConf.is_config(strategy_cfg)
            else strategy_cfg
        )
        payload["session"] = (
            OmegaConf.to_container(session_cfg, resolve=True)
            if OmegaConf.is_config(session_cfg)
            else session_cfg
        )
        data_fields = (
            "data.primary",
            "data.secondary",
            "data.timeframes",
            "data.tz",
            "data.timestamp_clock",
            "data.session_schedule_file",
        )
        payload["data"] = {
            field: OmegaConf.select(cfg, field, default=None) for field in data_fields
        }
        payload["point_size"] = OmegaConf.select(cfg, "costs.point_size", default=None)
        schedule_value = OmegaConf.select(cfg, "data.session_schedule_file", default=None)
        if schedule_value:
            schedule_path = Path(str(schedule_value)).expanduser()
            if not schedule_path.is_absolute():
                schedule_path = repository_root(__file__) / schedule_path
            payload["session_schedule_sha256"] = (
                hashlib.sha256(schedule_path.read_bytes()).hexdigest()
                if schedule_path.is_file()
                else "missing"
            )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _normalization_state_respects_training_mask(
    state: dict[str, Any], train_mask: pd.Series | None
) -> bool:
    """Reject cached scaler fits whose recorded availability exceeds training data.

    Args:
        state: Cached feature-normalization state with per-stage availability.
        train_mask: Chronological mask identifying rows permitted for fitting.

    Returns:
        Whether every recorded normalization stage ends within the training rows.
    """
    if train_mask is None or not bool(train_mask.any()):
        return False
    stages = state.get("stages")
    if not isinstance(stages, dict) or not stages:
        return False
    last_train = pd.Timestamp(train_mask.index[train_mask][-1])
    for stage in stages.values():
        if not isinstance(stage, dict) or not isinstance(stage.get("as_of"), str):
            return False
        try:
            as_of = pd.Timestamp(stage["as_of"])
        except (TypeError, ValueError):
            return False
        if (as_of.tzinfo is None) != (last_train.tzinfo is None):
            return False
        comparable_last_train = last_train
        if as_of.tzinfo is not None and comparable_last_train.tzinfo is not None:
            as_of = as_of.tz_convert("UTC")
            comparable_last_train = comparable_last_train.tz_convert("UTC")
        if as_of > comparable_last_train:
            return False
    return True


# Default MTF subset for SMT divergence, structure, and liquidity sweeps. Each
# block accepts an explicit list of standard resampled timeframes; the bounded
# default keeps column growth predictable.


def build_features(
    primary: pd.DataFrame,
    secondary: pd.DataFrame | None = None,
    cfg: DictConfig | None = None,
    train_mask: pd.Series | None = None,
    cache_path: Path | None = None,
    force: bool = False,
    normalization_mode: str = "legacy_masked_window",
    timeframe_bars: dict[str, pd.DataFrame] | None = None,
    secondary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    fit_state_path: Path | None = None,
    fitted_normalization_state: dict[str, Any] | None = None,
    node_store_dir: Path | None = None,
    build_workers: int = 1,
    swing_engine: str = "batch",
    cache_required: bool = False,
) -> pd.DataFrame:
    """Build the full feature matrix for the primary instrument.

    Args:
        primary: Cleaned, session-filtered M1 DataFrame (US100).
        secondary: US500 M1 DataFrame for SMT divergence (optional but recommended).
        cfg: Full OmegaConf config; ``cfg.features`` sub-node is used.
        train_mask: Boolean Series aligned to primary index; True = training bar.
        cache_path: If given, save/load feature parquet here.
        force: Ignore existing cache.
        normalization_mode: Normalization behavior used for continuous feature columns.
        timeframe_bars: Optional precomputed primary bars indexed by timeframe.
        secondary_timeframe_bars: Optional precomputed correlated-symbol bars by timeframe.
        fit_state_path: Persist the train-only normalization fit state beside this run/cache.
        fitted_normalization_state: Apply a previously captured state without refitting.
        node_store_dir: Directory of the technical node store. Each technical node's raw output is
            read from it when its content hash matches, and written to it otherwise. Output values
            are unchanged; only recomputation is avoided.
        build_workers: Bounded pool size for independent technical nodes that must be computed,
            from 1 to ``MAX_BUILD_WORKERS``. Output values do not depend on it.
        swing_engine: Engine of the fractal pivots and ATR zigzag in the M1 structure, liquidity
            sweep and higher-timeframe structure blocks: ``"batch"`` (the reference definition) or
            ``"streaming"`` (``features.technical.streaming_swings``). The two are equal row by row,
            so output values do not depend on it.
        cache_required: Fail unless the exact existing cache and fit state validate.

    Returns:
        DataFrame returned by ``build_features``.

    Raises:
        ValueError: If ``build_workers`` is outside the bounded pool, or the swing engine is unknown.
    """
    if not 1 <= build_workers <= MAX_BUILD_WORKERS:
        raise ValueError(f"build_workers must be between 1 and {MAX_BUILD_WORKERS}")
    checked_swing_engine(swing_engine)
    # The declared graph is validated before any cache is read: a cycle, a missing dependency or a
    # duplicate output refuses the build rather than producing an unlabeled matrix.
    declared_nodes = (
        registry_nodes(
            cfg.features,
            with_secondary=secondary is not None,
            with_session_id="session_id" in primary.columns,
            with_activity=activity_series(primary) is not None,
        )
        if cfg is not None and "features" in cfg
        else None
    )
    # Declared outputs that the build cannot produce from its inputs (absent activity data).
    unavailable_outputs: set[str] = set()
    if declared_nodes is not None:
        FeatureGraph(declared_nodes)
    expected_hash = feature_cache_content_hash(
        cfg,
        primary,
        train_mask=train_mask,
        secondary=secondary,
        normalization_mode=normalization_mode,
        timeframe_bars=timeframe_bars,
        secondary_timeframe_bars=secondary_timeframe_bars,
    )
    normalization_window = (
        int(cfg.features.zscore_window) if cfg is not None and "features" in cfg else 252
    )
    normalization_config_sha256 = _normalization_configuration_sha256(
        cfg, mode=normalization_mode, window=normalization_window
    )
    if fit_state_path is not None and fitted_normalization_state is not None:
        raise ValueError("fit_state_path and fitted_normalization_state are mutually exclusive")
    if cache_required and (force or cache_path is None):
        raise ValueError("a required feature cache needs a cache path and cannot be forced")
    if cache_required and cache_path is not None and not cache_path.is_file():
        raise FileNotFoundError(f"required feature cache is missing: {cache_path}")
    if fit_state_path is not None and train_mask is None:
        raise ValueError("persisting a feature normalization state requires a training mask")
    if fitted_normalization_state is not None:
        if fitted_normalization_state.get("schema") != "feature-normalization-v1":
            raise ValueError("unsupported feature normalization state")
        if fitted_normalization_state.get("configuration_sha256") != normalization_config_sha256:
            raise ValueError(
                "feature normalization state does not match the effective configuration"
            )
        if fitted_normalization_state.get("mode") != normalization_mode:
            raise ValueError("feature normalization state mode differs from the requested mode")
        if fitted_normalization_state.get("window") != normalization_window:
            raise ValueError("feature normalization state window differs from the effective config")
        stages = fitted_normalization_state.get("stages")
        if not isinstance(stages, dict):
            raise ValueError("feature normalization state must contain stage fits")
        for stage_name, stage_state in stages.items():
            if not isinstance(stage_state, dict):
                raise ValueError(f"feature normalization stage {stage_name!r} is malformed")
            if (
                stage_state.get("mode") != normalization_mode
                or stage_state.get("window") != normalization_window
            ):
                raise ValueError(
                    f"feature normalization stage {stage_name!r} differs from the run fit contract"
                )
    requested_reference_mode = str(
        (OmegaConf.select(cfg, "features.po3_reference_mode") if cfg is not None else None)
        or "m1_legacy"
    )
    sweep_audit_path = Path(str(cache_path) + ".htf_sweeps.parquet") if cache_path else None
    if cache_path and Path(cache_path).exists() and not force:
        meta_path = Path(str(cache_path) + ".hash")
        state_ready = fit_state_path is None
        if fit_state_path is not None and fit_state_path.is_file():
            try:
                cached_state = json.loads(fit_state_path.read_text(encoding="utf-8"))
                cached_stages = cached_state.get("stages", {})
                matrix_fit = (
                    cached_stages.get("matrix") if isinstance(cached_stages, dict) else None
                )
                source_fit = (
                    cached_stages.get("source:D1") if isinstance(cached_stages, dict) else None
                )
                source_fit_required = bool(
                    cfg is not None
                    and OmegaConf.select(
                        cfg, "features.normalize_d1_technical_on_source", default=False
                    )
                )
                if isinstance(matrix_fit, dict):
                    apply_rolling_zscore_state(
                        pd.DataFrame(columns=matrix_fit.get("columns", [])), matrix_fit
                    )
                if isinstance(source_fit, dict):
                    apply_rolling_zscore_state(
                        pd.DataFrame(columns=source_fit.get("columns", [])), source_fit
                    )
                state_ready = (
                    cached_state.get("schema") == "feature-normalization-v1"
                    and cached_state.get("feature_cache_hash") == expected_hash
                    and cached_state.get("configuration_sha256") == normalization_config_sha256
                    and isinstance(matrix_fit, dict)
                    and (not source_fit_required or isinstance(source_fit, dict))
                    and _normalization_state_respects_training_mask(cached_state, train_mask)
                )
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                state_ready = False
        audit_ready = requested_reference_mode != "htf_confirmed" or (
            sweep_audit_path is not None and sweep_audit_path.exists()
        )
        if (
            audit_ready
            and state_ready
            and meta_path.exists()
            and meta_path.read_text(encoding="utf-8").strip() == expected_hash
        ):
            cached = pd.read_parquet(cache_path)
            # A storage-key match is not enough: the parquet must still hold the logical content
            # recorded when it was written. Otherwise it is a stale or damaged file, so rebuild.
            logical_path = feature_cache_logical_path(cache_path)
            recorded_logical = (
                logical_path.read_text(encoding="utf-8").strip() if logical_path.is_file() else None
            )
            if recorded_logical is not None and recorded_logical == feature_matrix_logical_hash(
                cached
            ):
                return cached

    if cache_required:
        raise ValueError(
            "required feature cache is missing or fails its identity and fit-state checks"
        )

    feat_cfg = cfg.features if cfg is not None else None
    captured_stages: dict[str, dict[str, Any]] = {}
    secondary_m1: pd.DataFrame | None = secondary  # M1 copy kept for per-TF resampling
    primary_timeframes = {str(tf).upper(): frame for tf, frame in (timeframe_bars or {}).items()}
    primary_timeframes["M1"] = primary
    secondary_timeframe_frames = {
        str(tf).upper(): frame for tf, frame in (secondary_timeframe_bars or {}).items()
    }
    if secondary is not None:
        secondary_timeframe_frames["M1"] = secondary
    scheduled_closes = scheduled_session_close_map(cfg)
    session_timezone = str(
        (OmegaConf.select(cfg, "strategy.session.timezone") if cfg is not None else None)
        or (OmegaConf.select(cfg, "session.timezone") if cfg is not None else None)
        or (OmegaConf.select(cfg, "session.tz") if cfg is not None else None)
        or (OmegaConf.select(cfg, "data.tz") if cfg is not None else None)
        or "America/Chicago"
    )
    default_session_start, default_session_end = {
        "America/Chicago": ("08:30", "15:00"),
        "America/New_York": ("09:30", "16:00"),
    }.get(session_timezone, ("16:30", "23:00"))
    session_start = str(
        (OmegaConf.select(cfg, "session.start") if cfg is not None else None)
        or default_session_start
    )
    session_end = str(
        (OmegaConf.select(cfg, "session.end") if cfg is not None else None) or default_session_end
    )

    # Inline stages and block nodes share one store. Each stage is keyed by its inputs, so a stage whose
    # inputs are unchanged is read back. Without a store every stage is computed directly.
    block_store = None if node_store_dir is None else NodeOutputStore(Path(node_store_dir))
    stages = StageRunner(
        store=block_store,
        identity=code_identity() if block_store is not None else "",
        runner=run_block_jobs,
    )
    primary_digest = "" if block_store is None else table_logical_hash(primary)

    def primary_tf_bars(tf: str) -> pd.DataFrame:
        """Return cached primary bars or derive them for one timeframe.

        A resampled table is a pure function of the M1 bars: it is keyed by their table digest and the
        timeframe when a node store is given.

        Args:
            tf: Target market timeframe label.

        Returns:
            Primary-symbol OHLC bars at the requested timeframe.
        """
        key = str(tf).upper()
        frame = primary_timeframes.get(key)
        if frame is None:
            if key == "M1":
                frame = primary
            elif block_store is None:
                frame = resample(primary, key)  # type: ignore[arg-type]
            else:
                frame = stages.run_sidecar(
                    f"resample.{key}",
                    sources={},
                    params={"m1_table_sha256": primary_digest, "timeframe": key},
                    compute=lambda: resample(primary, key),  # type: ignore[arg-type]
                )
            primary_timeframes[key] = frame
        return frame

    if block_store is not None:
        # Every timeframe the builder can read is resampled once here, through the keyed path, so no
        # later stage calls ``resample`` directly on the node-store path.
        for timeframe in TIMEFRAME_CONFIG:
            primary_tf_bars(timeframe)

    def align_blocks(
        target: pd.DataFrame,
        blocks: dict[str, pd.DataFrame],
        *,
        completed_bars: bool = True,
    ) -> pd.DataFrame:
        """Align feature blocks using their timestamped bar-close availability.

        Each block is aligned by its own node when a store is given: the node is keyed by the block
        digest, its bars index, the target spine and the availability parameters, so a join whose
        block is unchanged is read back. The result equals the single ``align_timeframes`` join.

        Args:
            target: Base timeframe index that receives the merged features.
            blocks: Higher-timeframe feature blocks keyed by timeframe.
            completed_bars: Whether to shift blocks that lack close timestamps.

        Returns:
            Target rows with causally aligned feature columns.
        """
        if block_store is None:
            availability = {
                str(tf): timeframe_close_times(
                    primary_tf_bars(str(tf)), str(tf), scheduled_closes, session_start
                )
                for tf in blocks
            }
            return align_timeframes(
                target,
                blocks,
                completed_bars=completed_bars,
                availability_times=availability,
            )
        spine = table_logical_hash(pd.DataFrame(index=target.index))
        jobs: list[BlockJob] = []
        for tf, block in blocks.items():
            if block is None or block.empty:
                continue
            name = str(tf)
            bars = primary_tf_bars(name)
            jobs.append(
                BlockJob(
                    name=f"align.{name}",
                    sources={"bars": pd.DataFrame(index=bars.index)},
                    params={
                        "block_sha256": table_logical_hash(block),
                        "completed_bars": bool(completed_bars),
                        "scheduled_closes": scheduled_closes,
                        "session_start": session_start,
                        "spine_sha256": spine,
                    },
                    index=target.index,
                    compute=partial(
                        _align_block,
                        target.index,
                        name,
                        block,
                        bars,
                        completed_bars=completed_bars,
                        scheduled_closes=scheduled_closes,
                        session_start=session_start,
                    ),
                )
            )
        aligned, _align_report = run_block_jobs(
            jobs, store=block_store, identity=stages.identity, max_workers=build_workers
        )
        return pd.concat([target, *aligned.values()], axis=1)

    htf_sweep_audit = pd.DataFrame()

    # Technical blocks of the primary and each higher timeframe. Each node is computed, or read back
    # from the node store, once per build; the blocks equal build_indicators on the same bars.
    technical_blocks: dict[str, pd.DataFrame] = {}
    if feat_cfg is not None:
        technical_blocks, _technical_report = build_technical_blocks(
            {tf: primary_tf_bars(tf) for tf in _technical_timeframes(feat_cfg)},
            feat_cfg,
            store=None if node_store_dir is None else NodeOutputStore(Path(node_store_dir)),
            max_workers=build_workers,
        )
    # Primary families outside the technical block (session levels, previous-day range, ATR(5),
    # volume spike, wick ratio, sweep velocity). Each is a node: reused from the store when its
    # content hash matches, otherwise computed in the bounded pool, first wave then second wave.
    primary_families, _primary_report = build_primary_families(
        primary,
        nodes=None if declared_nodes is None else {node.node_id: node for node in declared_nodes},
        store=(
            None
            if node_store_dir is None or declared_nodes is None
            else NodeOutputStore(Path(node_store_dir))
        ),
        max_workers=build_workers,
    )

    # Block nodes of the per-timeframe and structure stages (CAUSAL-FEATURE-GRAPH items 3, 4, 11).
    # Each reads only bars, the M1 ATR(5) or the configuration, never the matrix being assembled, so
    # the missing ones run in the bounded pool here. The stages below consume the frames in the same
    # order as the former inline loops, so the matrix layout is unchanged.
    # Inline stages are content-addressed nodes too (see ``stages`` above): each is read from block_store
    # when its key is present and computed otherwise, through the same block runner the block nodes use.
    block_jobs: list[BlockJob] = []
    htf_cfg_tfs = getattr(feat_cfg, "htf_timeframes", None) if feat_cfg is not None else None
    block_htf_tfs = list(htf_cfg_tfs) if htf_cfg_tfs is not None else list(_DEFAULT_HTF_TIMEFRAMES)
    smt_tfs_used: list[str] = []
    fvg_tfs_used: list[str] = []
    order_block_tfs: list[str] = []
    order_block_m1 = False
    liquidity_tfs: list[str] = []
    entry_idea_tfs: list[str] = []
    pd_htf_tfs: list[str] = []
    structure_tfs: list[str] = []
    if feat_cfg is not None:
        block_jobs.append(m1_structure_job(primary, cfg, swing_engine=swing_engine))
        if secondary is not None:
            smt_swing = int(getattr(feat_cfg, "smt_swing_period", 5))
            smt_window = int(getattr(feat_cfg, "smt_corr_window", 20))
            if feature_block_enabled(feat_cfg, "smt", False):
                block_jobs.append(
                    smt_job(
                        "M1", primary, secondary, swing_period=smt_swing, corr_window=smt_window
                    )
                )
                for tf in configured_feature_timeframes(
                    feat_cfg, "smt", DEFAULT_MTF_CONTEXT_TIMEFRAMES
                ):
                    if str(tf) == "M1":
                        continue  # M1 already present unprefixed
                    pri_tf, sec_tf = resample_market_pair(
                        primary,
                        secondary_m1,
                        str(tf),
                        primary_timeframes,
                        secondary_timeframe_frames,
                    )
                    if sec_tf is None or pri_tf.empty or sec_tf.empty:
                        continue
                    smt_tfs_used.append(str(tf))
                    block_jobs.append(
                        smt_job(
                            str(tf),
                            pri_tf,
                            sec_tf,
                            swing_period=smt_swing,
                            corr_window=smt_window,
                        )
                    )
        if bool(getattr(feat_cfg, "include_fvg_ifvg", False)):
            fvg_cfg_tfs = getattr(feat_cfg, "fvg_timeframes", None)
            if fvg_cfg_tfs is not None:
                fvg_block_tfs = [str(t) for t in list(fvg_cfg_tfs)]
            else:
                fvg_block_tfs = ["M1", *[str(t) for t in block_htf_tfs]]
            configured_buffer_fraction = (
                OmegaConf.select(cfg, "features.gap_reaction_buffer_fraction")
                if cfg is not None
                else None
            )
            configured_buffer_enabled = (
                OmegaConf.select(cfg, "features.gap_reaction_buffer_enabled")
                if cfg is not None
                else None
            )
            buffer_enabled = (
                True if configured_buffer_enabled is None else bool(configured_buffer_enabled)
            )
            reaction_buffer_fraction = (
                (
                    float(configured_buffer_fraction)
                    if configured_buffer_fraction is not None
                    else 0.1
                )
                if buffer_enabled
                else 0.0
            )
            for tf in fvg_block_tfs:
                fvg_tfs_used.append(str(tf))
                block_jobs.append(
                    fvg_job(
                        str(tf),
                        primary_tf_bars(str(tf)),
                        reaction_buffer_fraction=reaction_buffer_fraction,
                        reaction_buffer_enabled=buffer_enabled,
                    )
                )
        if feature_block_enabled(feat_cfg, "order_blocks", False):
            ob_cfg = getattr(feat_cfg, "order_blocks", None)
            ob_tfs = configured_feature_timeframes(
                feat_cfg, "order_blocks", ("M1", *_DEFAULT_HTF_TIMEFRAMES)
            )
            ob_swing = int(getattr(ob_cfg, "swing_period", 5))
            ob_impulse = float(getattr(ob_cfg, "impulse_atr", 0.5))
            ob_search = int(getattr(ob_cfg, "search_bars", 10))
            ob_max_age = int(getattr(ob_cfg, "max_age_bars", 240))
            if "M1" in {str(tf).upper() for tf in ob_tfs}:
                order_block_m1 = True
                block_jobs.append(
                    order_block_job(
                        "M1",
                        primary,
                        swing_period=ob_swing,
                        impulse_atr=ob_impulse,
                        search_bars=ob_search,
                        max_age_bars=ob_max_age,
                    )
                )
            for timeframe in ob_tfs:
                tf_name = str(timeframe).upper()
                if tf_name == "M1":
                    continue
                tf_bars = primary_tf_bars(tf_name)
                if tf_bars.empty:
                    continue
                order_block_tfs.append(tf_name)
                block_jobs.append(
                    order_block_job(
                        tf_name,
                        tf_bars,
                        swing_period=ob_swing,
                        impulse_atr=ob_impulse,
                        search_bars=ob_search,
                        max_age_bars=ob_max_age,
                    )
                )
        if feature_block_enabled(feat_cfg, "liquidity", False):
            liquidity_swing = int(getattr(feat_cfg, "smt_swing_period", 5))
            for tf in configured_feature_timeframes(
                feat_cfg, "liquidity", DEFAULT_MTF_CONTEXT_TIMEFRAMES
            ):
                if str(tf) == "M1":
                    continue
                pri_tf, _ = resample_market_pair(primary, None, str(tf), primary_timeframes)
                if pri_tf.empty:
                    continue
                sweep_job, level_job = liquidity_jobs(
                    str(tf), pri_tf, swing_period=liquidity_swing, swing_engine=swing_engine
                )
                liquidity_tfs.append(str(tf))
                block_jobs.extend([sweep_job, level_job])
        if feature_block_enabled(feat_cfg, "entry_ideas", False):
            idea_timeframes = configured_feature_timeframes(
                feat_cfg,
                "entry_ideas",
                ("M1", *_DEFAULT_HTF_TIMEFRAMES),
            )
            idea_low = float(getattr(feat_cfg.entry_ideas, "retracement_low", 0.5))
            idea_high = float(getattr(feat_cfg.entry_ideas, "retracement_high", 0.786))
            raw_idea_levels = getattr(feat_cfg.entry_ideas, "levels", SWING_LEVELS)
            idea_levels = tuple(float(value) for value in raw_idea_levels)
            if not 0.0 <= idea_low < idea_high <= 1.0:
                raise ValueError("entry-idea retracement bounds must satisfy 0 <= low < high <= 1")
            for timeframe in idea_timeframes:
                tf_name = str(timeframe).upper()
                if tf_name not in TIMEFRAME_CONFIG:
                    raise ValueError(f"unsupported entry-idea timeframe: {tf_name}")
                tf_bars = primary_tf_bars(tf_name)
                if tf_bars.empty:
                    continue
                entry_idea_tfs.append(tf_name)
                block_jobs.append(
                    entry_idea_job(
                        tf_name,
                        tf_bars,
                        retracement_low=idea_low,
                        retracement_high=idea_high,
                        level_values=idea_levels,
                    )
                )
        if bool(getattr(feat_cfg, "include_pd_context", False)):
            for tf in block_htf_tfs:
                pri_tf, _ = resample_market_pair(primary, None, str(tf), primary_timeframes)
                if pri_tf.empty:
                    continue
                tf_cfg = TIMEFRAME_CONFIG.get(str(tf), TIMEFRAME_CONFIG["M1"])
                pd_htf_tfs.append(str(tf))
                block_jobs.append(
                    htf_pd_distance_job(
                        str(tf),
                        pri_tf,
                        primary_families["atr_5"]["atr_5"],
                        swing_period=int(tf_cfg["left"]),
                        atr_mult=float(tf_cfg["atr_mult"]),
                    )
                )
        if feature_block_enabled(feat_cfg, "structure", False):
            for timeframe in configured_feature_timeframes(
                feat_cfg, "structure", DEFAULT_MTF_CONTEXT_TIMEFRAMES
            ):
                if str(timeframe) == "M1":
                    continue
                structure_bars, _ = resample_market_pair(
                    primary, None, str(timeframe), primary_timeframes
                )
                if structure_bars.empty:
                    continue
                structure_tfs.append(str(timeframe))
                block_jobs.append(
                    htf_structure_job(
                        str(timeframe), structure_bars, cfg, swing_engine=swing_engine
                    )
                )
    block_frames, _block_report = run_block_jobs(
        block_jobs,
        store=block_store,
        identity=stages.identity,
        max_workers=build_workers,
    )

    if feat_cfg is not None:
        feat = technical_blocks["M1"]
    else:
        # fallback: basic returns only
        feat = pd.DataFrame(
            {"ret_1": np.log(primary["close"]).diff()},
            index=primary.index,
        )

        # M1 block is z-scored with the rest; per-TF blocks join before
        # normalisation for the same treatment. Secondary is resampled from its
        # own M1 bars so each TF compares like-for-like bars.
    if (
        secondary is not None
        and feat_cfg is not None
        and feature_block_enabled(feat_cfg, "smt", False)
    ):
        feat = pd.concat([feat, block_frames["M1.smt"]], axis=1)
        smt_blocks: dict[str, pd.DataFrame] = {tf: block_frames[f"{tf}.smt"] for tf in smt_tfs_used}
        if smt_blocks:
            feat = align_blocks(feat, smt_blocks)

        # Run the same indicator build on each HTF's own bars, then causally
        # forward-fill onto the M1 spine. Done BEFORE normalisation so HTF
        # columns are z-scored like the M1 ones.
    d1_source_normalized_columns: list[str] = []
    if feat_cfg is not None:
        window = int(feat_cfg.zscore_window)
        normalize_d1_on_source = bool(getattr(feat_cfg, "normalize_d1_technical_on_source", False))
        htf_cfg_tfs = getattr(feat_cfg, "htf_timeframes", None)
        htf_tfs = list(htf_cfg_tfs) if htf_cfg_tfs is not None else list(_DEFAULT_HTF_TIMEFRAMES)
        if htf_tfs:
            htf_blocks: dict[str, pd.DataFrame] = {}
            for tf in htf_tfs:
                tf_name = str(tf).upper()
                tf_bars = primary_tf_bars(tf_name)
                block = technical_blocks[tf_name]
                if tf_name == "D1" and normalize_d1_on_source:
                    daily_train_mask = source_timeframe_training_mask(
                        tf_bars,
                        primary,
                        train_mask,
                        tf_name,
                        scheduled_closes,
                        session_start,
                    )
                    if fitted_normalization_state is not None:
                        source_state = fitted_normalization_state.get("stages", {}).get("source:D1")
                        if not isinstance(source_state, dict):
                            raise ValueError("feature normalization state is missing source:D1 fit")
                        block = apply_rolling_zscore_state(block, source_state)
                    else:
                        if fit_state_path is not None:
                            captured_stages["source:D1"] = fit_rolling_zscore_state(
                                block,
                                train_mask=cast(pd.Series, daily_train_mask),
                                window=window,
                                mode=normalization_mode,
                            )
                        block = _zscore_node(
                            stages,
                            f"{tf_name}.source_zscore",
                            block,
                            train_mask=daily_train_mask,
                            window=window,
                            mode=normalization_mode,
                        )
                    d1_source_normalized_columns = [f"D1_{column}" for column in block.columns]
                htf_blocks[tf_name] = block
            feat = align_blocks(feat, htf_blocks)

    _fvg_raw = pd.DataFrame(index=primary.index)
    if feat_cfg is not None:
        # PO3 phase tag: time-derived, identical across TFs once aligned.
        if bool(getattr(feat_cfg, "include_po3", False)):
            session = OmegaConf.select(cfg, "session") if cfg is not None else None
            po3 = po3_tag_columns(
                primary.index,
                session_start=str(session.get("start", "16:30")) if session else "16:30",
                session_end=str(session.get("end", "23:00")) if session else "23:00",
                stages=stages,
            )
            feat = pd.concat([feat, po3], axis=1)

            # FVG zones cover the primary timeframe and configured higher timeframes.
            # build_fvg_zone_features is TF-agnostic, so this is purely what goes
            # into the loop: ["M1"] + htf_timeframes (config-overridable via
            # fvg_timeframes), giving M1_fvg_*/M5_fvg_*/... columns.
        if bool(getattr(feat_cfg, "include_fvg_ifvg", False)):
            fvg_blocks: dict[str, pd.DataFrame] = {
                tf: block_frames[f"{tf}.fvg"] for tf in fvg_tfs_used
            }
            feat = align_blocks(feat, fvg_blocks)
            # Zone prices and the retest flag must stay raw. The distance
            # columns above are normalised with the rest of the matrix.
            feat, _fvg_raw = split_raw_fvg_features(feat)

    window = feat_cfg.zscore_window if feat_cfg is not None else 252
    # Epoch-nanosecond columns are times (declared units epoch_ns), not features. They stay raw and
    # are never z-scored (CAUSAL-FEATURE-GRAPH item 9d). They are re-attached after normalization.
    pre_epoch_columns = list(feat.columns)
    epoch_raw_columns = [column for column in feat.columns if str(column).endswith("_ns")]
    epoch_raw = feat.loc[:, epoch_raw_columns].copy()
    feat = feat.drop(columns=epoch_raw_columns)
    if feat_cfg is not None and d1_source_normalized_columns:
        source_normalized_columns = [
            column for column in d1_source_normalized_columns if column in feat
        ]
        original_columns = list(feat.columns)
        source_normalized = feat[source_normalized_columns]
        matrix_to_normalize = feat.drop(columns=source_normalized_columns)
        if fitted_normalization_state is not None:
            matrix_state = fitted_normalization_state.get("stages", {}).get("matrix")
            if not isinstance(matrix_state, dict):
                raise ValueError("feature normalization state is missing matrix fit")
            feat = apply_rolling_zscore_state(matrix_to_normalize, matrix_state)
        else:
            if fit_state_path is not None:
                captured_stages["matrix"] = fit_rolling_zscore_state(
                    matrix_to_normalize,
                    train_mask=cast(pd.Series, train_mask),
                    window=window,
                    mode=normalization_mode,
                )
            feat = _zscore_node(
                stages,
                "matrix.zscore",
                matrix_to_normalize,
                train_mask=train_mask,
                window=window,
                mode=normalization_mode,
            )
        feat = pd.concat([feat, source_normalized], axis=1).reindex(columns=original_columns)
    else:
        if fitted_normalization_state is not None:
            matrix_state = fitted_normalization_state.get("stages", {}).get("matrix")
            if not isinstance(matrix_state, dict):
                raise ValueError("feature normalization state is missing matrix fit")
            feat = apply_rolling_zscore_state(feat, matrix_state)
        else:
            if fit_state_path is not None:
                captured_stages["matrix"] = fit_rolling_zscore_state(
                    feat,
                    train_mask=cast(pd.Series, train_mask),
                    window=window,
                    mode=normalization_mode,
                )
            feat = _zscore_node(
                stages,
                "matrix.zscore_unsourced",
                feat,
                train_mask=train_mask,
                window=window,
                mode=normalization_mode,
            )
    if len(_fvg_raw.columns) > 0:
        feat = pd.concat([feat, _fvg_raw], axis=1)
    if len(epoch_raw.columns) > 0:
        feat = pd.concat([feat, epoch_raw], axis=1)
        # Restore the declared column order: re-attached raw columns return to their positions.
        feat = feat.reindex(
            columns=[c for c in pre_epoch_columns if c in feat.columns]
            + [c for c in feat.columns if c not in pre_epoch_columns]
        )

    structure_frames: dict[str, pd.DataFrame] = {}
    if feat_cfg is not None:
        structure_frames["M1"] = block_frames["M1.structure"]
        structure_frames.update({tf: block_frames[f"{tf}.htf_structure"] for tf in structure_tfs})
    feat, structure, _mtf_struct_levels = append_structure_features(
        primary,
        feat,
        feature_config=feat_cfg,
        cfg=cfg,
        resample_pair=lambda timeframe: resample_market_pair(
            primary, None, timeframe, primary_timeframes
        ),
        align_blocks=align_blocks,
        timeframe_list=configured_feature_timeframes,
        enabled=feature_block_enabled,
        default_timeframes=DEFAULT_MTF_CONTEXT_TIMEFRAMES,
        blocks=structure_frames or None,
    )

    # Context-qualified order blocks are calculated on each source timeframe,
    # then aligned only after that source candle is complete. Price boundaries
    # remain raw metadata for stop/target selection; flags and ATR distances are
    # available to the policy as features.
    if feat_cfg is not None and feature_block_enabled(feat_cfg, "order_blocks", False):
        if order_block_m1:
            feat = pd.concat([feat, block_frames["M1.order_blocks"]], axis=1)
        ob_blocks: dict[str, pd.DataFrame] = {
            tf: block_frames[f"{tf}.order_blocks"] for tf in order_block_tfs
        }
        if ob_blocks:
            feat = align_blocks(feat, ob_blocks)

            # Added AFTER normalization so the 0/1 entry signals and the numeric
            # trigger code keep their raw meaning (exactly like structure levels).
    if feat_cfg is not None and bool(getattr(feat_cfg, "include_po3_full", False)):
        po3_htf = str(getattr(feat_cfg, "po3_htf", "M15")).upper()
        po3_ltf = str(getattr(feat_cfg, "po3_ltf", "M5")).upper()
        po3_feats = po3_full_columns(
            primary,
            htf=po3_htf,
            ltf=po3_ltf,
            htf_bars=primary_tf_bars(po3_htf),
            ltf_bars=primary_tf_bars(po3_ltf),
            scheduled_closes=scheduled_closes,
            session_start=session_start,
            stages=stages,
        )
        feat = pd.concat([feat, po3_feats], axis=1)

    levels = pd.concat(
        [primary_families["session_levels"], primary_families["prev_day_range"]], axis=1
    )
    feat = pd.concat([feat, levels], axis=1)
    if "volume_spike" in primary_families:
        feat["volume_spike"] = primary_families["volume_spike"]["volume_spike"]
    else:
        unavailable_outputs.add("volume_spike")
    feat["atr_5"] = primary_families["atr_5"]["atr_5"]

    include_pd = feat_cfg is not None and bool(getattr(feat_cfg, "include_pd_context", False))
    if include_pd:
        sess_tz = session_timezone
        source_clock_model = str(
            OmegaConf.select(cfg, "data.timestamp_clock", default="native")
            if cfg is not None
            else "native"
        )
        pd_ctx = pd_context_columns(
            primary,
            feat["atr_5"],
            tz=sess_tz,
            ny_end=session_end,
            source_clock_model=source_clock_model,
            stages=stages,
        )
        feat = pd.concat([feat, pd_ctx], axis=1)

        # Align higher-timeframe swing and session-range distances separately
        # from the copied technical indicators.
        htf_cfg_tfs = getattr(feat_cfg, "htf_timeframes", None)
        htf_tfs = list(htf_cfg_tfs) if htf_cfg_tfs is not None else list(_DEFAULT_HTF_TIMEFRAMES)
        pd_htf_blocks: dict[str, pd.DataFrame] = {
            tf: block_frames[f"{tf}.pd_distance"] for tf in pd_htf_tfs
        }
        if pd_htf_blocks:
            feat = align_blocks(feat, pd_htf_blocks)

    feat = pd.concat([feat, primary_families["sweep_velocity"]], axis=1)

    feat["wick_ratio"] = primary_families["wick_ratio"]["wick_ratio"]

    # Build sweeps on each resampled timeframe to preserve source-bar timing;
    # widened M1 windows would change their meaning.
    _mtf_sweep_levels: dict[str, pd.DataFrame] = {}
    if feat_cfg is not None and feature_block_enabled(feat_cfg, "liquidity", False):
        sweep_blocks: dict[str, pd.DataFrame] = {
            tf: block_frames[f"{tf}.liquidity_sweeps"] for tf in liquidity_tfs
        }
        for tf in liquidity_tfs:
            _mtf_sweep_levels[tf] = block_frames[f"{tf}.liquidity_session_levels"]
        if sweep_blocks:
            feat = align_blocks(feat, sweep_blocks)

            # Needs atr_5 (computed above) + aligned {TF}_swing levels via ffill.
    if (
        feat_cfg is not None
        and feature_block_enabled(feat_cfg, "structure", False)
        and _mtf_struct_levels
    ):
        feat = pd.concat(
            [
                feat,
                *htf_distance_columns(feat, primary["close"], list(_mtf_struct_levels), stages),
            ],
            axis=1,
        )

    feat, htf_sweep_audit = append_po3_state_features(
        primary,
        feat,
        feature_config=feat_cfg,
        cfg=cfg,
        primary_timeframes=primary_timeframes,
        scheduled_closes=scheduled_closes,
        session_start=session_start,
        levels=levels,
        structure=structure,
        mtf_sweep_levels=_mtf_sweep_levels,
        align_blocks=align_blocks,
        stages=stages,
    )

    # With include_strategy_state, BOS is already present; with include_pd_context
    # alone we add BOS here. MSS is always paired when either flag is on.
    need_ltf_stack = feat_cfg is not None and (
        bool(getattr(feat_cfg, "include_strategy_state", False))
        or bool(getattr(feat_cfg, "include_pd_context", False))
    )
    if need_ltf_stack and structure is not None:
        feat = pd.concat([feat, ltf_structure_columns(primary, feat, structure, stages)], axis=1)

    feat = append_session_features(primary, feat, cfg, feat_cfg, stages=stages)

    # Trader-context columns depend on premium/discount context or strategy-state features.
    need_trader_ctx = feat_cfg is not None and (
        bool(getattr(feat_cfg, "include_strategy_state", False))
        or bool(getattr(feat_cfg, "include_pd_context", False))
    )
    if need_trader_ctx:
        trader_ctx = trader_context_columns(feat, stages)
        for col in trader_ctx.columns:
            feat[col] = trader_ctx[col]

    feat = pd.concat([feat, london_distance_columns(feat, primary["close"], stages)], axis=1)
    # Retain decision price for opt-in setup-entry gating but exclude it from
    # the model observation sequence.
    if feat_cfg is not None and bool(getattr(feat_cfg, "include_previous_session_pd", False)):
        feat = pd.concat(
            [feat, decision_close_column(primary["close"], feat.index, stages)], axis=1
        )
    session = OmegaConf.select(cfg, "session") if cfg is not None else None
    source_clock_model = str(
        OmegaConf.select(cfg, "data.timestamp_clock", default="native")
        if cfg is not None
        else "native"
    )
    # The NY session clock depends only on the index and the session settings: a single block node.
    clock_index = pd.DatetimeIndex(feat.index)
    clock_job = BlockJob(
        name="M1.ny_session",
        sources={"index": pd.DataFrame(index=clock_index)},
        params={
            "start": session_start,
            "end": session_end,
            "session_tz": session_timezone,
            "source_clock_model": source_clock_model,
        },
        index=clock_index,
        compute=lambda: ny_session_clock(
            clock_index,
            session_start,
            session_end,
            session_tz=session_timezone,
            source_clock_model=source_clock_model,
        ),
    )
    clock_frames, _clock_report = run_block_jobs(
        [clock_job],
        store=block_store,
        identity=stages.identity,
        max_workers=build_workers,
    )
    feat = pd.concat([feat, clock_frames["M1.ny_session"]], axis=1)

    # The fib-like swing retracement idea is calculated independently on each
    # configured timeframe. Higher-timeframe signals are visible only after
    # that source candle closes.
    if feat_cfg is not None and feature_block_enabled(feat_cfg, "entry_ideas", False):
        retracement_blocks: dict[str, pd.DataFrame] = {}
        for tf_name in entry_idea_tfs:
            block = block_frames[f"{tf_name}.entry_ideas"]
            if tf_name == "M1":
                feat = pd.concat([feat, block], axis=1)
            else:
                retracement_blocks[tf_name] = block
        if retracement_blocks:
            feat = align_blocks(feat, retracement_blocks)

            # Preserve concurrent ideas as independent flags; one candidate
            # must not suppress another.
        feat = pd.concat([feat, entry_idea_flag_columns(feat, stages)], axis=1)

    feat = feat.dropna(how="all")
    feat.columns = feat.columns.map(str)
    duplicate_columns = feat.columns[feat.columns.duplicated()].unique().tolist()
    if duplicate_columns:
        sample = duplicate_columns[:20]
        raise ValueError(
            "feature builder produced duplicate column names "
            f"({len(duplicate_columns)} unique duplicates): {sample}"
        )

    if declared_nodes is not None:
        empty_frames = {**(timeframe_bars or {}), **(secondary_timeframe_bars or {})}
        skipped_timeframe_prefixes = tuple(
            f"{str(tf).upper()}_"
            for tf, frame in empty_frames.items()
            if frame is None or frame.empty
        )
        assert_output_layout(
            declared_nodes,
            list(feat.columns),
            unavailable_outputs=unavailable_outputs,
            unavailable_prefixes=skipped_timeframe_prefixes,
        )
    if cache_path:
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent
        )
        os.close(fd)
        temporary_path = Path(temporary_name)
        hash_path = path.with_name(path.name + ".hash")
        logical_path = feature_cache_logical_path(path)
        try:
            feat.to_parquet(temporary_path)
            # shortcut: assumes no concurrent cross-identity cache-path reuse; add locking if needed.
            hash_path.unlink(missing_ok=True)
            logical_path.unlink(missing_ok=True)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
        write_text_atomic(logical_path, feature_matrix_logical_hash(feat) + "\n")
        if requested_reference_mode == "htf_confirmed" and sweep_audit_path is not None:
            htf_sweep_audit.to_parquet(sweep_audit_path)
        write_text_atomic(hash_path, expected_hash + "\n")

    if fit_state_path is not None:
        final_state = {
            "schema": "feature-normalization-v1",
            "configuration_sha256": normalization_config_sha256,
            "feature_cache_hash": expected_hash,
            "mode": normalization_mode,
            "window": normalization_window,
            "stages": captured_stages,
        }
        if "matrix" not in captured_stages:  # pragma: no cover - valid persistence paths capture it
            raise RuntimeError("feature builder did not capture its matrix normalization fit")
        write_json_atomic(fit_state_path, final_state, default=None)

    return feat
