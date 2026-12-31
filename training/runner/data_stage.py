"""Focused training data preparation stage."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import tempfile
from pathlib import Path
from typing import Any, cast

import pandas as pd
from omegaconf import OmegaConf

from artifacts.identity import file_sha256
from configuration.paths import repository_root
from evaluation.period_role import (
    evaluation_input_end,
    evaluation_period_role,
    evaluation_period_start,
)
from evaluation.reporting.run_manifest import (
    array_sha256,
    dataset_record,
)
from features import (
    build_features,
    feature_cache_content_hash,
    feature_cache_path,
)
from features.context.policy_market import (
    attach_policy_market_context,
)
from features.contracts import FeatureAssetClass
from features.input_view import FuturesFeatureIdentity
from market_data.futures.rollover import RollOpportunityCompletenessWitness
from market_data.futures.specs import load_instrument_master
from market_data.loading import build_tick_books, load_verified_futures_minute_bars, run_pipeline
from market_data.loading.verified_sources import verified_sources
from market_data.splits.definitions import (
    get_split_config,
    get_train_start_config,
    make_train_mask,
    split_bars,
    split_train_test,
)
from market_data.transforms import scheduled_session_close_map
from market_data.transforms.resample import TF, resample
from training.configuration.survival_gate import validate_portfolio_data, validate_portfolio_gate
from training.setup.environments import (
    max_tick_quote_wait_ms,
)
from training.setup.environments import (
    randomized_fill_latency_ms as resolve_randomized_fill_latency_ms,
)
from training.setup.environments import (
    tick_execution_required as resolve_tick_execution_required,
)
from training.setup.tick_execution_preflight import (
    anchors_for_split,
    registered_no_fill_quote_anchors,
    tick_execution_split_coverage,
    validate_registered_no_fill_anchors,
)

from .stages import TrainingConfigurationStage, TrainingDataStage

log = logging.getLogger(__name__)


def _clip_data_to_development_end(
    data: dict[str, dict[str, pd.DataFrame]], *, train_end: str
) -> dict[str, dict[str, pd.DataFrame]]:
    """Remove report-only rows before feature construction in development-only mode.

    Args:
        data: Market bars grouped by symbol and timeframe.
        train_end: Inclusive last calendar date to retain.

    Returns:
        Bars grouped by symbol and timeframe, clipped through ``train_end``.

    Raises:
        TypeError: If any bar frame does not have a ``DatetimeIndex``.
    """
    clipped: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol, timeframes in data.items():
        clipped[symbol] = {}
        for timeframe, bars in timeframes.items():
            if not isinstance(bars.index, pd.DatetimeIndex):
                raise TypeError(f"{symbol} {timeframe} bars require a DatetimeIndex")
            clipped[symbol][timeframe] = split_bars(bars, train_end=train_end)[0]
    return clipped


def _resolve_feature_asset_class(
    cfg: Any, futures_identity: FuturesFeatureIdentity | None
) -> FeatureAssetClass:
    """Validate the configured source class and reject cross-class identities.

    Args:
        cfg: Resolved configuration containing ``data.asset_class``.
        futures_identity: Optional futures identity, which is invalid for non-futures input.

    Returns:
        The validated non-futures or futures asset class.

    Raises:
        ValueError: If the configured asset class is unsupported or an identity is supplied for
            non-futures input.
    """
    asset_class = str(OmegaConf.select(cfg, "data.asset_class", default="non_futures"))
    if asset_class not in ("non_futures", "futures"):
        raise ValueError("data.asset_class must be 'non_futures' or 'futures'")
    if asset_class == "futures":
        return cast(FeatureAssetClass, asset_class)
    if asset_class == "non_futures" and futures_identity is not None:
        raise ValueError("futures_identity requires data.asset_class='futures'")
    return cast(FeatureAssetClass, asset_class)


def _prepare_training_data(
    stage: TrainingConfigurationStage,
    *,
    futures_identity: FuturesFeatureIdentity | None = None,
) -> TrainingDataStage:
    """Load the market data, build or read the feature cache, and check the tick-only execution preflight for the training stage.

    Args:
        stage: Configuration stage that supplies the resolved configuration and device.
        futures_identity: Resolver-produced identity for the configured futures inputs, when applicable.

    Returns:
        The data stage with the split frames, feature matrices, and cache identity.

    Raises:
        ValueError: When the feature-cache mode, prebuilt cache options, or pinned SHA-256 values are inconsistent, or a pinned
            cache, sidecar, or normalization state does not match its identity.
        FileNotFoundError: When a configured prebuilt cache, its sidecar, sweep audit, or normalization state is missing, or the
            feature build did not persist its train-fitted normalization state.
        SystemExit: When the tick-only execution preflight fails for a split.
    """
    args = stage.args
    cfg = stage.cfg
    configured_asset_class = str(OmegaConf.select(cfg, "data.asset_class", default="non_futures"))
    asset_class = _resolve_feature_asset_class(
        cfg, futures_identity if configured_asset_class != "futures" else None
    )
    development_only = cfg.evaluation.get("development_only", False) is True
    roll_opportunity_witnesses: tuple[RollOpportunityCompletenessWitness, ...] | None = None
    futures_source_available_at: pd.Series | None = None
    period_role = evaluation_period_role(cfg)
    input_end = evaluation_input_end(cfg)
    train_end, test_start = get_split_config(cfg)
    evaluation_start = evaluation_period_start(cfg) or test_start
    train_start = get_train_start_config(cfg)
    if getattr(args, "verified_input_manifest", None) and asset_class != "non_futures":
        raise ValueError("verified input manifests currently require non-futures data")
    if OmegaConf.select(cfg, "features.expressions", default=[]):
        from evaluation.promoted_feature_admission import verify_promoted_bindings

        verify_promoted_bindings(
            repository_root(__file__),
            cfg,
            manifest_path=getattr(args, "verified_input_manifest", None),
            manifest_sha256=getattr(args, "verified_input_sha256", None),
        )
    if asset_class == "futures":
        randomized_fill_latency_ms = resolve_randomized_fill_latency_ms(cfg)
        tick_execution_required = resolve_tick_execution_required(cfg)
        if tick_execution_required or randomized_fill_latency_ms > 0.0:
            raise ValueError(
                "futures training requires an immutable tick dataset when tick execution or "
                "randomized fill latency is enabled; legacy tick loading is not permitted"
            )
        dataset_value = getattr(args, "futures_dataset_path", None) or OmegaConf.select(
            cfg, "data.futures_dataset_path"
        )
        master_value = OmegaConf.select(cfg, "data.futures_instrument_master_path")
        expected_manifest_sha256 = getattr(args, "expected_data_manifest_sha256", None)
        if not dataset_value or not master_value or not expected_manifest_sha256:
            raise ValueError(
                "futures training requires dataset path, instrument master path, and "
                "--expected-data-manifest-sha256"
            )
        dataset_path = Path(str(dataset_value)).expanduser()
        master_path = Path(str(master_value)).expanduser()
        if not dataset_path.is_absolute():
            dataset_path = repository_root(__file__) / dataset_path
        if not master_path.is_absolute():
            master_path = repository_root(__file__) / master_path
        instrument_master = load_instrument_master(master_path.resolve())
        verified = load_verified_futures_minute_bars(
            dataset_path.resolve(),
            instrument_master=instrument_master,
            expected_manifest_sha256=str(expected_manifest_sha256),
        )
        if verified.manifest_sha256 != str(expected_manifest_sha256):
            raise ValueError("resolved futures dataset differs from the expected manifest SHA-256")
        futures_source_available_at = verified.available_at
        futures_identity = verified.dataset.futures_feature_identity
        if not isinstance(futures_identity, FuturesFeatureIdentity):
            raise ValueError("resolved futures dataset has an invalid feature identity")
        roll_opportunity_witnesses = verified.roll_opportunity_witnesses
        if roll_opportunity_witnesses is None or any(
            witness.status != "complete" for witness in roll_opportunity_witnesses
        ):
            raise ValueError("resolved futures dataset lacks complete roll-opportunity evidence")
        primary_symbol = str(cfg.data.primary)
        primary_m1 = verified.bars
        if input_end is not None:
            if not isinstance(primary_m1.index, pd.DatetimeIndex):
                raise TypeError("verified futures M1 bars require a DatetimeIndex")
            cutoff = pd.Timestamp(input_end, tz=primary_m1.index.tz) + pd.DateOffset(days=1)
            primary_m1 = primary_m1.loc[primary_m1.index < cutoff]
        configured_timeframes = [str(tf).upper() for tf in cfg.data.timeframes]
        derived_timeframes = OmegaConf.select(cfg, "data.derived_timeframes", default={})
        allowed_derived = {str(tf).upper() for tf in derived_timeframes.get(primary_symbol, [])}
        require_native_timeframes = bool(
            OmegaConf.select(cfg, "data.require_native_timeframes", default=False)
        )
        timeframe_bars: dict[str, pd.DataFrame] = {"M1": primary_m1}
        for timeframe in configured_timeframes:
            if timeframe == "M1":
                continue
            if require_native_timeframes and timeframe not in allowed_derived:
                raise ValueError(
                    f"futures dataset contains M1 only; configured {timeframe} bars are not "
                    f"declared as derived for {primary_symbol} in data.derived_timeframes"
                )
            try:
                timeframe_bars[timeframe] = resample(primary_m1, cast(TF, timeframe))
            except KeyError as exc:
                raise ValueError(
                    f"futures timeframe {timeframe!r} cannot be causally derived from M1"
                ) from exc
        data = {primary_symbol: timeframe_bars}
    else:
        with verified_sources(
            cfg,
            repository_root(__file__),
            getattr(args, "verified_input_manifest", None),
            getattr(args, "verified_input_sha256", None),
        ):
            data = run_pipeline(
                cfg,
                force=args.force,
                **({"end_inclusive": input_end} if input_end is not None else {}),
            )
            if input_end is not None:
                primary_ticks = build_tick_books(cfg, end_inclusive=input_end).get(
                    str(cfg.data.primary)
                )
            else:
                primary_ticks = build_tick_books(cfg).get(str(cfg.data.primary))
    if development_only:
        data = _clip_data_to_development_end(data, train_end=train_end)
    randomized_fill_latency_ms = resolve_randomized_fill_latency_ms(cfg)
    tick_execution_required = resolve_tick_execution_required(cfg)
    if asset_class == "futures":
        primary_ticks = None

    primary_sym = cfg.data.primary
    secondary_sym = cfg.data.secondary
    primary_m1 = data[primary_sym]["M1"]
    secondary_m1 = data.get(secondary_sym, {}).get("M1")
    primary_timeframe_bars = data[primary_sym]
    if OmegaConf.select(cfg, "features.expressions", default=[]):
        verify_promoted_bindings(
            repository_root(__file__),
            cfg,
            manifest_path=getattr(args, "verified_input_manifest", None),
            manifest_sha256=getattr(args, "verified_input_sha256", None),
            bars=primary_timeframe_bars,
        )
    secondary_timeframe_bars = data.get(secondary_sym, {})
    timeframe_available_at: dict[str, pd.Series] | None = None
    if futures_source_available_at is not None:
        source_available_at = futures_source_available_at.reindex(primary_m1.index)
        timeframe_available_at = {
            timeframe: source_available_at
            for timeframe in primary_timeframe_bars
            if timeframe != "M1"
        }
    elif asset_class == "futures":
        raise ValueError("verified futures dataset lacks source availability values")

    cache_dir = Path(cfg.data.cache_dir)
    # Split dates come first so the z-score fit is train-scoped, and the cache key includes the train mask.
    train_mask = make_train_mask(
        cast(pd.DatetimeIndex, primary_m1.index),
        train_end,
        train_start,
    )
    if tick_execution_required or randomized_fill_latency_ms > 0.0:
        execution_coverage = tick_execution_split_coverage(
            primary_ticks,
            cast(pd.DatetimeIndex, primary_m1.index),
            train_mask,
            evaluation_start,
            session_labels=(primary_m1["session"] if "session" in primary_m1.columns else None),
            session_timezone=str(cfg.session.tz),
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            session_start=str(cfg.session.start),
            session_end=str(cfg.session.end),
            scheduled_session_closes=scheduled_session_close_map(cfg),
            max_latency_ns_exclusive=int(randomized_fill_latency_ms * 1_000_000),
            max_quote_wait_ms=max_tick_quote_wait_ms(cfg),
            include_report_only_split=(not development_only and period_role == "final_report_only"),
        )
        registered_anchors = registered_no_fill_quote_anchors(
            OmegaConf.select(cfg, "execution.approved_no_fill_quote_anchors", default={}),
            str(primary_sym),
        )
        for split_name, report in execution_coverage.items():
            log.info(
                "Tick execution coverage [%s]: covered=%d/%d (%.4f%%)",
                split_name,
                report["covered_count"],
                report["order_count"],
                100.0 * report["coverage_fraction"],
            )
            try:
                validate_registered_no_fill_anchors(
                    report["unavailable_order_times_utc"],
                    anchors_for_split(registered_anchors, split_name, str(evaluation_start)),
                )
            except ValueError as exc:
                raise SystemExit(
                    "Tick-only execution preflight failed for "
                    f"{split_name}: {exc}. Training not started."
                ) from exc
            if split_name == "train" and report["unavailable_count"]:
                log.warning(
                    "Registered fail-closed no-fill anchors [%s]: %d",
                    primary_sym,
                    report["unavailable_count"],
                )
    feature_cache_mode = str(OmegaConf.select(cfg, "data.feature_cache_mode", default="read_write"))
    if feature_cache_mode not in {"read_write", "read_only", "memory_only"}:
        raise ValueError("data.feature_cache_mode must be read_write, read_only, or memory_only")
    prebuilt_cache_value = OmegaConf.select(cfg, "data.prebuilt_feature_cache")
    if prebuilt_cache_value and feature_cache_mode == "memory_only":
        raise ValueError("data.prebuilt_feature_cache cannot be used with memory_only feature mode")
    if feature_cache_mode == "read_only" and not prebuilt_cache_value:
        raise ValueError("read_only feature mode requires data.prebuilt_feature_cache")
    expected_cache_sha256 = OmegaConf.select(cfg, "data.prebuilt_feature_cache_sha256")
    expected_normalization_sha256 = OmegaConf.select(
        cfg, "data.prebuilt_feature_normalization_sha256"
    )
    if feature_cache_mode == "read_only" and (
        not expected_cache_sha256 or not expected_normalization_sha256
    ):
        raise ValueError(
            "read_only feature mode requires pinned cache and normalization SHA-256 values"
        )
    feature_cache_hash = feature_cache_content_hash(
        cfg,
        primary_m1,
        train_mask=train_mask,
        secondary=secondary_m1,
        timeframe_bars=primary_timeframe_bars,
        secondary_timeframe_bars=secondary_timeframe_bars,
        futures_identity=futures_identity,
        asset_class=asset_class,
        timeframe_available_at=timeframe_available_at,
    )
    if prebuilt_cache_value:
        feat_cache = Path(str(prebuilt_cache_value)).expanduser()
        if not feat_cache.is_absolute():
            feat_cache = repository_root(__file__) / feat_cache
        feat_cache = feat_cache.resolve()

        hash_path = Path(str(feat_cache) + ".hash")
        if not feat_cache.is_file() or not hash_path.is_file():
            raise FileNotFoundError(
                f"Configured prebuilt feature cache or its .hash sidecar is missing: {feat_cache}"
            )
        actual_cache_hash = hash_path.read_text(encoding="utf-8").strip()
        if actual_cache_hash != feature_cache_hash:
            raise ValueError(
                "Configured prebuilt feature cache does not match the effective "
                f"data/config hash: {feat_cache} (expected {feature_cache_hash}, "
                f"found {actual_cache_hash})"
            )
        reference_mode = str(OmegaConf.select(cfg, "features.po3_reference_mode") or "m1_legacy")
        sweep_audit_path = Path(str(feat_cache) + ".htf_sweeps.parquet")
        if reference_mode == "htf_confirmed" and not sweep_audit_path.is_file():
            raise FileNotFoundError(
                "Configured prebuilt feature cache is missing its HTF sweep audit: "
                f"{sweep_audit_path}"
            )
        normalization_state_path = Path(str(feat_cache) + ".normalization.json")
        if not normalization_state_path.is_file():
            raise FileNotFoundError(
                "Configured prebuilt feature cache is missing its train-fitted normalization state: "
                f"{normalization_state_path}"
            )
        if feature_cache_mode == "read_only":
            actual_cache_sha256 = file_sha256(feat_cache)
            actual_normalization_sha256 = file_sha256(normalization_state_path)
            if actual_cache_sha256 != str(expected_cache_sha256):
                raise ValueError(
                    "configured prebuilt feature cache bytes do not match the pinned SHA-256: "
                    f"{feat_cache} (expected {expected_cache_sha256}, found {actual_cache_sha256})"
                )
            if actual_normalization_sha256 != str(expected_normalization_sha256):
                raise ValueError(
                    "configured feature normalization state does not match the pinned SHA-256: "
                    f"{normalization_state_path} (expected {expected_normalization_sha256}, "
                    f"found {actual_normalization_sha256})"
                )
        log.info("Using hash-validated prebuilt feature cache: %s", feat_cache)
    else:
        feat_cache = feature_cache_path(
            cache_dir,
            primary_sym,
            cfg,
            primary_m1,
            train_mask=train_mask,
            secondary=secondary_m1,
            timeframe_bars=primary_timeframe_bars,
            secondary_timeframe_bars=secondary_timeframe_bars,
            futures_identity=futures_identity,
            asset_class=asset_class,
            timeframe_available_at=timeframe_available_at,
        )
    feature_cache_materialized = feature_cache_mode == "read_write"
    feature_normalization_state_path = (
        Path(str(feat_cache) + ".normalization.json")
        if feature_cache_mode in {"read_write", "read_only"}
        else None
    )
    feature_builder_inputs: dict[str, Any] = {
        "secondary": secondary_m1,
        "cfg": cfg,
        "train_mask": train_mask,
        "cache_path": (feat_cache if feature_cache_mode in {"read_write", "read_only"} else None),
        "timeframe_bars": primary_timeframe_bars,
        "secondary_timeframe_bars": secondary_timeframe_bars,
        "fit_state_path": feature_normalization_state_path,
        "futures_identity": futures_identity,
        "asset_class": asset_class,
        "timeframe_available_at": timeframe_available_at,
    }
    if feature_cache_mode in {"read_write", "read_only"}:
        if feature_cache_mode == "read_only":
            feature_builder_inputs["cache_required"] = True
        features = build_features(primary_m1, **feature_builder_inputs)
        if (
            feature_normalization_state_path is None
            or not feature_normalization_state_path.is_file()
        ):
            raise FileNotFoundError(
                "feature build did not persist its train-fitted normalization state"
            )
        feature_normalization_state = json.loads(
            feature_normalization_state_path.read_text(encoding="utf-8")
        )
    else:
        with tempfile.TemporaryDirectory(prefix="qrl-feature-fit-", dir="/tmp") as temporary_dir:
            temporary_state_path = Path(temporary_dir) / "normalization.json"
            feature_builder_inputs["fit_state_path"] = temporary_state_path
            features = build_features(primary_m1, **feature_builder_inputs)
            feature_normalization_state = json.loads(
                temporary_state_path.read_text(encoding="utf-8")
            )
    if cfg.get("features", {}).get("expressions"):
        from evaluation.promoted_feature_admission import verify_promoted_fit

        verify_promoted_fit(repository_root(__file__), cfg, feature_normalization_state)
    schedule_path = Path(str(cfg.data.session_schedule_file))
    if not schedule_path.is_absolute():
        schedule_path = repository_root(__file__) / schedule_path
    features = attach_policy_market_context(
        primary_m1,
        features,
        primary_ticks,
        schedule_path=schedule_path,
        session_start=str(cfg.session.start),
        session_end=str(cfg.session.end),
        session_tz=str(cfg.session.tz),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    )
    feature_columns = [str(column) for column in features.columns]

    train_bars, test_bars, train_feat, test_feat = split_train_test(
        primary_m1, features, train_end, evaluation_start, train_start
    )
    train_sec = test_sec = None
    if secondary_m1 is not None and not secondary_m1.empty:
        train_sec, test_sec = split_bars(secondary_m1, train_end, evaluation_start, train_start)
    log.info(
        "Split: train=%d bars (<=%s)  evaluation=%d bars (>=%s)",
        len(train_bars),
        train_end,
        len(test_bars),
        evaluation_start,
    )

    # MVP slice: about 30 calendar days of full-day M1 bars from the train split.
    if args.mvp and len(train_bars) > 0:
        cutoff = pd.Timestamp(train_bars.index[0]) + pd.Timedelta(days=30)
        n_keep = int((train_bars.index < cutoff).sum())
        if 0 < n_keep < len(train_bars):
            train_bars = train_bars.iloc[:n_keep]
            train_feat = train_feat.iloc[:n_keep]
            log.info("MVP: sliced training to %d bars (~30 calendar days)", len(train_bars))

            # Fingerprint the exact split passed to the environments before bundle mode
            # releases the frames. These records are reused for every seed in this run.
    dataset_records = {
        "train_bars": dataset_record(train_bars),
        "test_bars": dataset_record(test_bars),
        "train_features": dataset_record(train_feat),
        "test_features": dataset_record(test_feat),
    }
    if train_sec is not None:
        dataset_records["train_secondary"] = dataset_record(train_sec)
    if test_sec is not None:
        dataset_records["test_secondary"] = dataset_record(test_sec)
    if roll_opportunity_witnesses is not None:
        dataset_records["futures_roll_opportunity"] = {
            "schema_version": "roll-opportunity-completeness-set.v1",
            "status": "complete",
            "source_provenance": "unknown",
            "futures_identity_sha256": futures_identity.content_sha256
            if futures_identity is not None
            else None,
            "witness_sha256": futures_identity.roll_opportunity_witness_sha256
            if futures_identity is not None
            else None,
            "decision_count": len(roll_opportunity_witnesses),
        }
    if primary_ticks is not None:
        tick_digest = hashlib.sha256(
            "".join(
                array_sha256(array)
                for array in (primary_ticks._ts, primary_ticks._bid, primary_ticks._ask)
            ).encode()
        ).hexdigest()
        dataset_records["primary_ticks"] = {
            "rows": int(len(primary_ticks._ts)),
            "columns": ["timestamp_ns", "bid", "ask"],
            "start": (
                str(pd.to_datetime(primary_ticks._ts[0], utc=True))
                if len(primary_ticks._ts)
                else None
            ),
            "end": (
                str(pd.to_datetime(primary_ticks._ts[-1], utc=True))
                if len(primary_ticks._ts)
                else None
            ),
            "sha256": tick_digest,
        }

    portfolio_gate = validate_portfolio_gate(cfg=cfg, args=args)
    if portfolio_gate is not None:
        validate_portfolio_data(
            gate=portfolio_gate,
            dataset_records=dataset_records,
            feature_cache_hash=feature_cache_hash,
        )

    vae_model = None
    env_vae = None
    pre_ny_by_date = None
    if args.use_vae:
        from learning.self_supervised.vae_pre_ny import (
            build_pre_ny_by_date,
            load_vae_from_checkpoint,
        )

        vae_model = load_vae_from_checkpoint(args.vae_path, config_path=args.vae_config)
        # Env keeps a CPU copy so SB3 moving the policy VAE to CUDA cannot break encode().
        env_vae = copy.deepcopy(vae_model).cpu().eval()
        pre_ny_by_date = build_pre_ny_by_date(
            primary_m1,
            seq_len=int(vae_model.encoder.seq_len),
            n_features=int(vae_model.encoder.n_features),
        )
        log.info(
            "VAE loaded from %s (%d pre-NY day sequences)",
            args.vae_path,
            len(pre_ny_by_date),
        )
    import gc

    gc.collect()
    log.info("Parent memory cleanup: released full-history pipeline objects")
    return TrainingDataStage(
        primary_ticks=primary_ticks,
        primary_sym=str(primary_sym),
        cache_dir=cache_dir,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        evaluation_start=evaluation_start,
        schedule_path=schedule_path,
        feature_columns=feature_columns,
        feat_cache=feat_cache,
        feature_normalization_state_path=feature_normalization_state_path,
        feature_cache_mode=feature_cache_mode,
        feature_cache_hash=feature_cache_hash,
        feature_cache_materialized=feature_cache_materialized,
        feature_normalization_state=feature_normalization_state,
        train_bars=train_bars,
        train_feat=train_feat,
        test_bars=test_bars,
        test_feat=test_feat,
        train_sec=train_sec,
        test_sec=test_sec,
        vae_model=vae_model,
        env_vae=env_vae,
        pre_ny_by_date=pre_ny_by_date,
        dataset_records=dataset_records,
        primary_timeframe_bars=primary_timeframe_bars,
        secondary_timeframe_bars=secondary_timeframe_bars,
        futures_identity=futures_identity,
        roll_opportunity_witnesses=roll_opportunity_witnesses,
        asset_class=asset_class,
    )
