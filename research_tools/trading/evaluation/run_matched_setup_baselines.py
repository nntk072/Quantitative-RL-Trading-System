"""Build and evaluate matched setup controls on one declared local data split.

This command runs the Tier 0 always-no-trade and random-eligible-setup controls
through the shared configured ``TradingEnv`` path, then writes an immutable
content-addressed evidence bundle. It does not train a policy or choose a
candidate model. Use the development period for exploratory comparisons;
``exposed_report_only`` is available only for an explicitly labeled report.

Run on an appropriate compute allocation because feature and tick construction
can require substantial CPU and memory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from artifacts.identity import file_sha256
from configuration.configuration_loader import load_config
from configuration.paths import repository_root
from decisioning.actions import build_action_schema_from_config
from decisioning.trade_setup import (
    TRADE_SETUP_IDEAS,
    TRADE_SETUP_TIMEFRAMES,
    TradeSetupActionSchema,
)
from evaluation.period_role import (
    evaluation_input_end,
    evaluation_period_role,
    evaluation_period_start,
    evaluation_stages,
)
from evaluation.reporting.matched_setup_baseline_bundle import (
    write_matched_setup_baseline_bundle,
)
from evaluation.rollout.matched_setup_baselines import (
    RuleSetupBaselineArm,
    evaluate_tier0_setup_baselines,
)
from evaluation.rollout.structure_priority_setup import (
    StructurePrioritySetupPolicy,
    StructurePrioritySetupRolloutModel,
)
from evaluation.rollout.technical_rule_setup import (
    TechnicalRuleSetupPolicy,
    TechnicalRuleSetupRolloutModel,
)
from features import build_features, feature_cache_path
from features.context.policy_market import attach_policy_market_context
from market_data.loading import build_tick_books, run_pipeline
from market_data.splits.definitions import (
    get_exposed_window_config,
    get_split_config,
    get_train_start_config,
    make_train_mask,
    split_train_test,
)
from trading.baselines.classical import EMAMACDRSIStrategy
from training.setup.environments import strategy_from_cfg

_DEFAULT_PROTOCOL = "config/research/prospective_research_protocol.yaml"
_DEFAULT_ARTIFACT_ROOT = "evidence/research/matched_setup_baselines"


def _bundle_config_mismatches(
    bundle_config: Mapping[str, Any],
    resolved_config: Mapping[str, Any],
    *,
    prefix: str = "",
) -> list[str]:
    """Return bundle config keys that differ from the selected resolved config."""
    mismatches: list[str] = []
    for key, expected in bundle_config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in resolved_config:
            mismatches.append(path)
            continue
        actual = resolved_config[key]
        if isinstance(expected, Mapping):
            if not isinstance(actual, Mapping):
                mismatches.append(path)
            else:
                mismatches.extend(_bundle_config_mismatches(expected, actual, prefix=path))
        elif expected != actual:
            mismatches.append(path)
    return mismatches


def _load_registered_data_bundle_manifest(
    manifest_path: Path | None,
    *,
    expected_sha256: str | None,
    resolved_config: Mapping[str, Any],
    derived_raw_columns: Sequence[str] | None = None,
    repository: Path | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Verify a registered cache manifest before loading market data.

    Raises:
        ValueError: If the manifest path and expected hash are not given together, the expected hash
            hash is not
            lowercase hex, the manifest hash differs from the registration, the manifest is
            unreadable, its cache
            schema or feature-config hash is invalid, or its identity does not match the resolved
            config.
        FileNotFoundError: If the registered manifest file is missing.
    """
    if manifest_path is None and expected_sha256 is None:
        return None, None
    if manifest_path is None or expected_sha256 is None:
        raise ValueError("data-bundle manifest path and expected SHA-256 must be supplied together")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected data-bundle manifest SHA-256 must be lowercase hex")
    root = repository.resolve() if repository is not None else repository_root()
    resolved_path = manifest_path.expanduser()
    if not resolved_path.is_absolute():
        resolved_path = root / resolved_path
    resolved_path = resolved_path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"registered data-bundle manifest is missing: {resolved_path}")
    actual_sha256 = file_sha256(resolved_path)
    if actual_sha256 != expected_sha256:
        raise ValueError("registered data-bundle manifest SHA-256 does not match the registration")
    try:
        manifest = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("registered data-bundle manifest is unreadable") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("key") != resolved_path.parent.name
        or not isinstance(manifest.get("bundle_version"), int)
        or not isinstance(manifest.get("arrays"), Mapping)
        or not isinstance(manifest.get("source_fingerprints"), Mapping)
        or not isinstance(manifest.get("config"), Mapping)
    ):
        raise ValueError("registered data-bundle manifest has an invalid cache schema")
    bundle_config = manifest["config"]
    expected_config = dict(resolved_config)
    feature_config_hash = bundle_config.get("feature_config_hash")
    if feature_config_hash is not None:
        if not isinstance(feature_config_hash, str) or not feature_config_hash:
            raise ValueError("registered data-bundle feature config hash is invalid")
        expected_config["feature_config_hash"] = feature_config_hash
    if derived_raw_columns is not None:
        strategy_config = dict(expected_config.get("strategy", {}) or {})
        strategy_config["raw_columns"] = list(derived_raw_columns)
        expected_config["strategy"] = strategy_config
    mismatches = _bundle_config_mismatches(bundle_config, expected_config)
    if mismatches:
        raise ValueError(
            "registered data-bundle config mismatch with current config: "
            + ", ".join(mismatches[:8])
        )
    return resolved_path, manifest


def _clip_frames_to_end(
    frames: Mapping[str, pd.DataFrame], *, end_date: str
) -> dict[str, pd.DataFrame]:
    """Drop rows after an inclusive local-calendar date before feature construction.

    Raises:
        TypeError: If a timeframe's bars do not have a ``DatetimeIndex``.
    """
    clipped: dict[str, pd.DataFrame] = {}
    for timeframe, bars in frames.items():
        if not isinstance(bars.index, pd.DatetimeIndex):
            raise TypeError(f"{timeframe} bars require a DatetimeIndex")
        clipped[timeframe] = bars[make_train_mask(bars.index, end_date)]
    return clipped


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the immutable input and evaluation choices.

    Args:
        argv: Argument list without the program name. ``None`` parses ``sys.argv[1:]``.

    Returns:
        Parsed ``argparse.Namespace``. ``--period-role`` is required and limited to ``development``, ``development_validation``, or ``exposed_report_only``; the remaining options carry their argparse defaults, such as 2000 bootstrap samples and bootstrap seed 42.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Resolved config or overlay")
    parser.add_argument(
        "--period-role",
        choices=("development", "development_validation", "exposed_report_only"),
        required=True,
        help="Declare which configured chronological split is evaluated",
    )
    parser.add_argument("--dataset", default="training", help="Configured local dataset name")
    parser.add_argument(
        "--stage",
        choices=("validation", "testing"),
        default=None,
        help="With --period-role exposed_report_only, replay only this configured stage window",
    )
    parser.add_argument("--execution-seed", type=int, required=True)
    parser.add_argument("--random-policy-seed", type=int, required=True)
    parser.add_argument("--absolute-risk-budget-usd", type=float, required=True)
    parser.add_argument("--normalized-risk", type=float, default=0.5)
    parser.add_argument("--trade-probability", type=float, default=1.0)
    parser.add_argument(
        "--include-structure-priority",
        action="store_true",
        help=(
            "also evaluate the fixed Tier 1 structure rule using canonical "
            "setup-family and timeframe order"
        ),
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=(
            "always_no_trade",
            "random_eligible_setup",
            "structure_priority",
            "technical_rule",
        ),
        help="Select independent policy arms to run and persist in this evidence bundle",
    )
    parser.add_argument(
        "--tick-fill-slippage-points",
        type=float,
        default=None,
        help="Override configured costs.slippage_points for market fills; use 0 for replay.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path(_DEFAULT_ARTIFACT_ROOT),
        help="Immutable bundle root, including a scratch path outside the repository",
    )
    parser.add_argument(
        "--data-bundle-manifest",
        type=Path,
        help="Exact registered feature/data bundle manifest used to match this evaluation",
    )
    parser.add_argument(
        "--expected-data-bundle-manifest-sha256",
        help="Registered SHA-256 for --data-bundle-manifest; both options are required together",
    )
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=(),
        help="Validated config key=value overrides applied after the selected config",
    )
    return parser.parse_args(argv)


def _additional_policies(
    cfg: DictConfig,
    *,
    include_structure_priority: bool,
    normalized_risk: float,
    baseline_names: Sequence[str] | None = None,
    bars: pd.DataFrame | None = None,
) -> dict[str, RuleSetupBaselineArm]:
    """Build requested fixed rules against the configured action schema and bars.

    Raises:
        ValueError: If the structure-priority baseline is requested without a trade-setup schema or
            ``trade_setup_actions=true``, or the technical rule is requested without development
            bars or the bars
            are too short.
    """
    requested = set(baseline_names or ())
    include_technical_rule = "technical_rule" in requested
    if not include_structure_priority and not include_technical_rule:
        return {}
    action_schema = build_action_schema_from_config(cfg.env)
    if not isinstance(action_schema, TradeSetupActionSchema):
        raise ValueError("structure-priority setup baseline requires a trade setup schema")
    if "trade_setup" not in action_schema.names:
        raise ValueError("structure-priority setup baseline requires trade_setup_actions=true")
    policies: dict[str, RuleSetupBaselineArm] = {}
    if include_structure_priority:
        structure_rule = StructurePrioritySetupPolicy(
            action_schema,
            idea_priority=TRADE_SETUP_IDEAS,
            timeframe_priority=TRADE_SETUP_TIMEFRAMES,
            normalized_risk=normalized_risk,
        )
        policies["structure_priority"] = RuleSetupBaselineArm(
            StructurePrioritySetupRolloutModel(structure_rule)
        )
    if include_technical_rule:
        if bars is None:
            raise ValueError("technical_rule requires the selected development bars")
        first_bar_index = int(cfg.env.obs_window)
        if len(bars) <= first_bar_index:
            raise ValueError(
                "technical_rule requires bars beyond the configured observation window"
            )
        strategy = EMAMACDRSIStrategy(bars)
        signals = np.fromiter(
            (strategy.act_at(index) for index in range(len(bars))),
            dtype=np.float64,
            count=len(bars),
        )
        technical_rule = TechnicalRuleSetupPolicy(
            action_schema,
            signals=signals,
            first_bar_index=first_bar_index,
            normalized_risk=normalized_risk,
        )
        policies["technical_rule"] = RuleSetupBaselineArm(
            TechnicalRuleSetupRolloutModel(technical_rule)
        )
    return policies


def select_period(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    cfg: Any,
    period_role: str,
    stage: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the configured development, validation, or exposed report window.

    Args:
        bars: Bar frame with a ``DatetimeIndex``. Its rows are filtered to the selected window.
        features: Feature frame with exactly the same rows and timestamps as ``bars``.
        cfg: Loaded configuration. Supplies the train/test split boundaries and the evaluation period bounds and role.
        stage: Optional ``evaluation_stages`` name (``validation`` or ``testing``). With ``exposed_report_only`` it narrows the 2026 report interval to that stage's own window, so each stage is replayed from a fresh account.
        period_role: ``"development"`` selects the training split. ``"development_validation"`` selects the configured evaluation bounds. ``"exposed_report_only"`` selects the 2026-01-01 through 2026-10-16 report interval, inclusive.

    Returns:
        Tuple ``(selected_bars, selected_features)``: the rows of ``bars`` and ``features`` inside the chosen window, in their original order and index.

    Raises:
        TypeError: If the bars do not have a ``DatetimeIndex``.
        ValueError: If bars and features differ in row count or timestamps, the period role does not
            match the configured role, development validation lacks configured bounds, or the
            selected split is empty.
    """
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise TypeError("matched setup evaluation requires a DatetimeIndex")
    if len(bars) != len(features) or not bars.index.equals(features.index):
        raise ValueError("bars and features must have identical rows and ordered timestamps")
    if period_role == "development":
        train_end, test_start = get_split_config(cfg)
        train_start = get_train_start_config(cfg)
        train_bars, _, train_features, _ = split_train_test(
            bars, features, train_end, test_start, train_start
        )
        selected_bars, selected_features = train_bars, train_features
    elif period_role == "development_validation":
        if evaluation_period_role(cfg) != period_role:
            raise ValueError("period_role must match evaluation.period_role")
        start = evaluation_period_start(cfg)
        end = evaluation_input_end(cfg)
        if start is None or end is None:
            raise ValueError("development_validation requires configured evaluation bounds")
        dates = bars.index.tz_localize(None) if bars.index.tz is not None else bars.index
        start_ts = pd.Timestamp(start)
        end_exclusive = pd.Timestamp(end) + pd.DateOffset(days=1)
        validation_mask = (dates >= start_ts) & (dates < end_exclusive)
        selected_bars = bars.loc[validation_mask]
        selected_features = features.loc[validation_mask]
    elif period_role == "exposed_report_only" and stage is not None:
        windows = {item.name: item for item in evaluation_stages(cfg)}
        if stage not in windows:
            raise ValueError(f"stage {stage!r} is not configured in evaluation.stages")
        window = windows[stage]
        window_start, window_end = get_exposed_window_config(cfg)
        dates = bars.index.tz_localize(None) if bars.index.tz is not None else bars.index
        stage_mask = (
            (dates >= pd.Timestamp(window.start))
            & (dates < pd.Timestamp(window.end) + pd.DateOffset(days=1))
            & (dates >= pd.Timestamp(window_start))
            & (dates < pd.Timestamp(window_end) + pd.DateOffset(days=1))
        )
        selected_bars = bars.loc[stage_mask]
        selected_features = features.loc[stage_mask]
    elif period_role == "exposed_report_only":
        train_end, test_start = get_split_config(cfg)
        train_start = get_train_start_config(cfg)
        _, report_bars, _, report_features = split_train_test(
            bars, features, train_end, test_start, train_start
        )
        report_index = cast(pd.DatetimeIndex, report_bars.index)
        selected_dates = (
            report_index.tz_localize(None) if report_index.tz is not None else report_index
        )
        window_start, window_end = get_exposed_window_config(cfg)
        exposed_mask = (selected_dates >= pd.Timestamp(window_start)) & (
            selected_dates < pd.Timestamp(window_end) + pd.DateOffset(days=1)
        )
        selected_bars = report_bars.loc[exposed_mask]
        selected_features = report_features.loc[exposed_mask]
    else:
        raise ValueError(
            "period_role must be development, development_validation, or exposed_report_only"
        )
    if selected_bars.empty:
        raise ValueError(f"configured {period_role} split is empty")
    return selected_bars, selected_features


def _source_files(
    cfg: DictConfig,
    dataset_name: str,
    config_path: Path,
    *,
    registered_data_bundle_manifest: Path | None = None,
) -> dict[str, Path]:
    """Resolve and name local source inputs included in bundle provenance.

    Raises:
        ValueError: If the configured dataset is missing.
        FileNotFoundError: If local provenance inputs are missing.
    """
    data_cfg = cfg.data
    datasets = data_cfg.get("datasets")
    if not isinstance(datasets, Mapping) or dataset_name not in datasets:
        raise ValueError(f"configured local dataset is missing: {dataset_name}")
    dataset = datasets[dataset_name]
    raw_root = Path(str(dataset.raw_dir)).expanduser()
    if not raw_root.is_absolute():
        raw_root = repository_root() / raw_root
    sources: dict[str, Path] = {"selected_config": config_path.resolve()}
    if registered_data_bundle_manifest is not None:
        sources["registered_data_bundle_manifest"] = registered_data_bundle_manifest.resolve()

    for symbol_value in data_cfg.symbols:
        symbol = str(symbol_value)
        m1_name = dataset.m1_files.get(symbol)
        if m1_name:
            sources[f"{dataset_name}_{symbol}_M1"] = raw_root / str(m1_name)
        for timeframe, by_symbol in dataset.get("timeframe_files", {}).items():
            filename = by_symbol.get(symbol)
            if filename:
                sources[f"{dataset_name}_{symbol}_{str(timeframe).upper()}"] = raw_root / str(
                    filename
                )
        tick_name = dataset.get("tick_files", {}).get(symbol)
        if tick_name:
            sources[f"{dataset_name}_{symbol}_ticks"] = raw_root / str(tick_name)

    schedule = Path(str(data_cfg.session_schedule_file)).expanduser()
    if not schedule.is_absolute():
        schedule = repository_root() / schedule
    sources["configured_session_schedule"] = schedule
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"local provenance inputs are missing: {missing}")
    return sources


def _prepare_inputs(
    cfg: DictConfig,
    *,
    dataset_name: str,
    period_role: str,
    config_path: Path,
    registered_data_bundle_manifest: Path | None = None,
    expected_feature_config_hash: str | None = None,
    stage: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, Any, dict[str, Path]]:
    """Run the configured local data/features path with train-only fitting.

    Raises:
        ValueError: If the period role does not match the configuration, development validation
            lacks an input end,
            the dataset has no M1 bars for the primary symbol, the feature-config hash does not
            match, or no
            TickBook is available.
    """
    repository = repository_root()
    train_end, _ = get_split_config(cfg)
    if period_role == "development_validation":
        if evaluation_period_role(cfg) != period_role:
            raise ValueError("period_role must match evaluation.period_role")
        input_end = evaluation_input_end(cfg)
        if input_end is None:
            raise ValueError("development_validation requires a configured input end")
    else:
        input_end = train_end if period_role == "development" else None
    data = run_pipeline(
        cfg,
        datasets=[dataset_name],
        end_inclusive=input_end,
    )
    primary_symbol = str(cfg.data.primary)
    secondary_symbol = str(cfg.data.secondary)
    if primary_symbol not in data or "M1" not in data[primary_symbol]:
        raise ValueError(f"configured dataset has no M1 bars for {primary_symbol}")
    primary = data[primary_symbol]["M1"]
    secondary = data.get(secondary_symbol, {}).get("M1")
    train_start = get_train_start_config(cfg)
    if input_end is not None:
        data[primary_symbol] = _clip_frames_to_end(data[primary_symbol], end_date=input_end)
        if secondary_symbol in data:
            data[secondary_symbol] = _clip_frames_to_end(data[secondary_symbol], end_date=input_end)
        primary = data[primary_symbol]["M1"]
        secondary = data.get(secondary_symbol, {}).get("M1")
    primary_timeframes = data[primary_symbol]
    secondary_timeframes = data.get(secondary_symbol, {})
    train_mask = make_train_mask(cast(pd.DatetimeIndex, primary.index), train_end, train_start)

    cache_dir = Path(str(cfg.data.cache_dir)).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = repository / cache_dir
    cache_path = feature_cache_path(
        cache_dir,
        primary_symbol,
        cfg,
        primary,
        train_mask=train_mask,
        secondary=secondary,
        timeframe_bars=primary_timeframes,
        secondary_timeframe_bars=secondary_timeframes,
    )
    if expected_feature_config_hash is not None and cache_path.stem != expected_feature_config_hash:
        raise ValueError(
            "rebuilt feature-cache identity differs from the registered data bundle: "
            f"{cache_path.stem} != {expected_feature_config_hash}"
        )
    features = build_features(
        primary,
        secondary=secondary,
        cfg=cfg,
        train_mask=train_mask,
        cache_path=cache_path,
        timeframe_bars=primary_timeframes,
        secondary_timeframe_bars=secondary_timeframes,
    )
    tickbook = build_tick_books(
        cfg,
        symbols=[primary_symbol],
        datasets=[dataset_name],
        end_inclusive=input_end,
    ).get(primary_symbol)
    if tickbook is None:
        raise ValueError("matched local-data setup baseline requires a configured TickBook")
    schedule_path = Path(str(cfg.data.session_schedule_file)).expanduser()
    if not schedule_path.is_absolute():
        schedule_path = repository / schedule_path
    features = attach_policy_market_context(
        primary,
        features,
        tickbook,
        schedule_path=schedule_path,
        session_start=str(cfg.session.start),
        session_end=str(cfg.session.end),
        session_tz=str(cfg.session.tz),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    )
    selected_bars, selected_features = select_period(primary, features, cfg, period_role, stage)
    return (
        selected_bars,
        selected_features,
        tickbook,
        _source_files(
            cfg,
            dataset_name,
            config_path,
            registered_data_bundle_manifest=registered_data_bundle_manifest,
        ),
    )


def main(argv: Sequence[str] | None = None) -> Path:
    """Evaluate matched Tier 0 controls and persist their evidence bundle.

    Args:
        argv: Command-line arguments without the program name. ``None`` parses ``sys.argv[1:]``.

    Returns:
        Path of the written matched-setup baseline bundle.

    Raises:
        FileNotFoundError: If the selected config file is missing.
        TypeError: If the resolved baseline config is not a mapping.
    """
    args = parse_args(argv)
    repo = repository_root()
    os.chdir(repo)
    config_path = args.config.expanduser()
    if not config_path.is_absolute():
        config_path = repo / config_path
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"selected config is missing: {config_path}")
    cfg = load_config(list(args.overrides), config_path=config_path)
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved_config, Mapping):
        raise TypeError("resolved baseline config must be a mapping")
    resolved_config = cast(Mapping[str, Any], resolved_config)
    bundle_path, registered_bundle = _load_registered_data_bundle_manifest(
        args.data_bundle_manifest,
        expected_sha256=args.expected_data_bundle_manifest_sha256,
        resolved_config=resolved_config,
        derived_raw_columns=list(strategy_from_cfg(cfg)[0].raw_columns),
        repository=repo,
    )
    feature_config_hash = (
        str(registered_bundle["config"]["feature_config_hash"])
        if registered_bundle is not None
        else None
    )
    bars, features, tickbook, source_files = _prepare_inputs(
        cfg,
        dataset_name=args.dataset,
        period_role=args.period_role,
        config_path=config_path,
        registered_data_bundle_manifest=bundle_path,
        expected_feature_config_hash=feature_config_hash,
        stage=args.stage,
    )
    outputs = evaluate_tier0_setup_baselines(
        cfg,
        bars,
        features,
        tickbook,
        execution_seed=args.execution_seed,
        random_policy_seed=args.random_policy_seed,
        period_role=args.period_role,
        absolute_risk_budget_usd=args.absolute_risk_budget_usd,
        normalized_risk=args.normalized_risk,
        trade_probability=args.trade_probability,
        tick_fill_slippage_points=args.tick_fill_slippage_points,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        baseline_names=args.baselines,
        additional_policies=_additional_policies(
            cfg,
            include_structure_priority=(
                args.include_structure_priority
                or (args.baselines is not None and "structure_priority" in args.baselines)
            ),
            normalized_risk=args.normalized_risk,
            baseline_names=args.baselines,
            bars=bars,
        ),
    )
    artifact_root = args.artifact_root.expanduser()
    if not artifact_root.is_absolute():
        artifact_root = repo / artifact_root
    artifact_root = artifact_root.resolve()
    regeneration_command = f"cd {shlex.quote(str(repo.resolve()))} && " + shlex.join(
        [
            sys.executable,
            "-m",
            "research_tools.trading.evaluation.run_matched_setup_baselines",
            *(argv or sys.argv[1:]),
        ]
    )
    bundle = write_matched_setup_baseline_bundle(
        outputs,
        cfg,
        bars,
        features,
        tickbook,
        output_root=artifact_root,
        artifact_root=artifact_root,
        source_repository=repo,
        config_path=config_path,
        protocol_path=_DEFAULT_PROTOCOL,
        regeneration_command=regeneration_command,
        symbols=[str(cfg.data.primary)],
        timeframes=[str(timeframe) for timeframe in cfg.data.timeframes],
        source_files=source_files,
    )
    print(f"matched setup baseline bundle: {bundle}")
    return bundle


if __name__ == "__main__":
    main()
