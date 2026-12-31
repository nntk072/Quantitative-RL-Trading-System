"""Reanalyse a PPO checkpoint into a separate, immutable run destination.

Historical holdout reanalysis is opt-in and explicitly labelled as previously
inspected; it must never overwrite the original training or testing artifacts.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from artifacts.atomic import write_json_atomic, write_text_atomic
from artifacts.identity import file_sha256
from configuration.configuration_loader import load_config
from configuration.paths import repository_root
from decisioning.actions import (
    build_action_schema_from_config,
    build_direction_action_schema,
    build_discrete_trading_action_schema,
)
from decisioning.adapters.sb3 import SB3DecisionProvider
from decisioning.observations import OBSERVATION_SCHEMA_REPEATED_PAYOUT, build_observation_schema
from evaluation import account_path_metric_inputs, calculate_metrics, evaluation_periods_per_year
from evaluation.metrics import PerformanceMetrics
from evaluation.reanalysis.behaviour_identity import (
    compare_behaviour,
    recorded_outcomes,
    recorded_windows_from_config,
    select_reference,
    verdict_record,
)
from evaluation.reanalysis.checkpoint import resolve_checkpoint
from evaluation.reanalysis.cli import build_reanalysis_parser
from evaluation.reanalysis.datasets import reconstruct_reanalysis_datasets
from evaluation.reanalysis.provenance import (
    _evaluation_dataset_records,
    _load_run_config,
    _validate_reanalysis_request,
    apply_test_window_override,
    config_differences,
)
from evaluation.reanalysis.sb3_checkpoint_backend import (
    is_sb3_box_model,
    is_sb3_discrete_model,
    load_sb3_checkpoint,
    reapply_run_device_policy,
    seed_global_rngs,
    seed_sb3,
    validate_model_candidate_geometry_observation_schema,
    validate_model_trade_setup_observation_schema,
    validate_sb3_discrete_action_schema,
    validate_sb3_observation_schema,
    validate_sb3_overlay_action_schema,
)
from evaluation.reanalysis.validation import (
    policy_sequence_width,
    resolve_execution_seed,
    resolve_recorded_sequence_schema,
    validate_checkpoint_manifest_hash,
    validate_sequence_input_width,
    validate_stop_candidate_schema,
    validate_train_only_feature_snapshot_request,
)
from evaluation.reporting.account_state_trace_reconciliation import (
    reconcile_account_state_trace,
)
from evaluation.reporting.policy_decision_reconciliation import reconcile_policy_decisions
from evaluation.reporting.run_artifact_writer import save_run
from evaluation.reporting.run_manifest import (
    build_evaluation_provenance,
    build_sequence_feature_schema,
    build_stop_candidate_schema,
    validate_sequence_feature_schema,
)
from evaluation.reporting.run_summary import performance_metrics_payload, ratio_metric_display
from evaluation.rollout.sampled_episodes import (
    episode_eval_settings,
    evaluate_sampled_episodes,
    summarize_episodes,
)
from evaluation.rollout.trained_policy_rollout import (
    BAR_CLOSE_EXPOSURE_MEASURE,
    evaluate_model,
    evaluate_provider,
)
from features import select_legacy_obs_columns, select_obs_columns
from market_data.loading.ticks import ticks_covering
from simulation.environment import (
    build_eval_common,
    strategy_from_cfg,
)
from trading.policy import resolve_trading_policy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

__all__ = [
    "build_reanalysis_parser",
    "evaluate_checkpoint_split",
    "evaluate_train_split",
    "load_checkpoint",
    "main",
    "policy_sequence_width",
    "resolve_checkpoint",
    "resolve_execution_seed",
    "validate_checkpoint_manifest_hash",
    "validate_sequence_input_width",
    "validate_stop_candidate_schema",
    "write_train_only_screen_report",
]


def _round_to_tf32(tensor: Any) -> Any:
    """Round float32 values to TF32 precision (10 mantissa bits), keeping float32 storage.

    The recorded CUDA run enables TF32 for matmul and convolution operands on compute-capability
    8+ devices. CPU kernels cannot run TF32, so the replay rounds the operands the same way.

    Args:
        tensor: Tensor whose float32 values are rounded to nearest-even at 13 dropped bits.

    Returns:
        Float32 tensor with its low 13 mantissa bits rounded away.
    """
    import torch

    if tensor.dtype != torch.float32:
        return tensor
    bits = tensor.contiguous().view(torch.int32)
    lsb = (bits >> 13) & 1
    rounded = (bits + 0x0FFF + lsb) & -8192
    return rounded.view(torch.float32)


def emulate_tf32_policy(model: Any) -> None:
    """Make a float32 policy's linear and convolution layers use TF32 operand rounding.

    Weights are rounded once, in place. Inputs are rounded before each layer runs. Accumulation
    stays in float32, as it does on TF32 hardware. Attention projections held as bare
    parameters, not as Linear modules, are not covered.

    Args:
        model: Loaded SB3 model whose ``policy`` holds the network.
    """
    import torch

    policy = getattr(model, "policy", model)
    for module in policy.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)):
            module.weight.data = _round_to_tf32(module.weight.data)
            module.register_forward_pre_hook(
                lambda _m, inputs: (_round_to_tf32(inputs[0]), *inputs[1:])
            )


def load_checkpoint(path: Path, *, legacy_layout_key: str | None, algo: str = "ppo") -> Any:
    """Compatibility entry point; SB3 checkpoint loading belongs to its adapter.

    Args:
        path: Destination file path.
        legacy_layout_key: Legacy layout key used to load old checkpoints, or ``None``.
        algo: Stable-Baselines3 algorithm recorded for the source checkpoint.

    Returns:
        Loaded checkpoint object, through the checkpoint adapter for ``algo``.
    """
    return load_sb3_checkpoint(path, legacy_layout_key=legacy_layout_key, algo=algo)


def _source_final_evaluation_metadata(run_dir: Path) -> dict[str, Any]:
    """Return the final evaluation metadata saved with the source run.

    Args:
        run_dir: Run directory that holds the run artifacts.

    Returns:
        Final evaluation metadata saved with the source run.
    """
    metadata_path = run_dir / "evaluations" / "test_report_only.json"
    try:
        value = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def resolve_reanalysis_action_mode(run_dir: Path, requested_stochastic: bool | None) -> bool:
    """Use an explicit CLI mode or inherit the source run's final test mode.

    Args:
        run_dir: Run directory that holds the run artifacts.
        requested_stochastic: Whether the caller requested stochastic actions, or ``None``.

    Returns:
        Whether actions are sampled stochastically: the requested mode, or the source run's recorded mode.
    """
    if requested_stochastic is not None:
        return requested_stochastic
    return _source_final_evaluation_metadata(run_dir).get("policy_action_mode") == "stochastic"


def resolve_reanalysis_action_seed(
    run_dir: Path, requested_seed: int | None, *, stochastic: bool
) -> int | None:
    """Use an explicit seed or inherit the source run's sampled-action seed.

    Args:
        run_dir: Run directory that holds the run artifacts.
        requested_seed: Seed requested by the caller, or ``None`` for the recorded seed.
        stochastic: Whether to enable or require the stochastic.

    Returns:
        Seed for sampled actions: the explicit seed, or the source run's recorded seed when none was given.
    """
    if requested_seed is not None:
        return requested_seed
    if not stochastic:
        return None
    value = _source_final_evaluation_metadata(run_dir).get("action_rng_seed")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def validate_train_only_action_mode(
    *, train_only_screen: bool, stochastic: bool, action_rng_seed: int | None
) -> None:
    """Require seeded sampling when a train-only screen uses stochastic actions.

    Args:
        train_only_screen: Whether the requested evaluation is a train-only screen.
        stochastic: Whether policy actions are sampled stochastically.
        action_rng_seed: Recorded or explicitly supplied action-sampling seed.

    Raises:
        ValueError: If a stochastic train-only screen has neither a recorded nor an explicit seed.
    """
    if train_only_screen and stochastic and action_rng_seed is None:
        raise ValueError(
            "--train-only-screen with stochastic policy actions requires a recorded "
            "or explicit seed"
        )


def build_split_bundle_spec(
    cfg: Any,
    *,
    bars: pd.DataFrame,
    feat: pd.DataFrame,
    primary_ticks: Any,
    cache_dir: Path,
    feature_config_hash: str,
    arch: str,
) -> Any:
    """Build the spec of the test bundle environment the training run evaluates through.

    Mirrors ``training/runner/run_assets_stage.py`` so the replay steps the same environment
    the run did; the in-memory path produces different observations and trades.

    Args:
        cfg: Source run configuration.
        bars: Split bars.
        feat: Split feature frame aligned to ``bars``.
        primary_ticks: Primary tick book covering the evaluation window.
        cache_dir: Cache directory for the bundle.
        feature_config_hash: Feature cache stem, as the run passed it.
        arch: Policy architecture recorded in the source run.

    Returns:
        The evaluation spec bound to the split bundle.
    """
    from market_data.loading.ticks import ticks_covering
    from simulation.environment.bundles import build_env_bundle
    from simulation.environment.spec import EnvSpec

    bundle_path = build_env_bundle(
        cache_dir,
        bars,
        feat,
        cfg,
        raw_columns=list(strategy_from_cfg(cfg)[0].raw_columns),
        feature_config_hash=feature_config_hash,
        tickbook=ticks_covering(
            primary_ticks,
            bars,
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        ),
        pre_ny_by_date=None,
    )
    return EnvSpec.from_cfg(
        cfg,
        algo="ppo",
        reward=str(cfg.env.get("reward_mode")),
        arch=arch,
        bundle_dir=str(bundle_path),
        episodic=False,
        evaluation=True,
    )


def build_split_bundle_env(cfg: Any, **kwargs: Any) -> Any:
    """Build the test bundle environment the training run evaluates through.

    Args:
        cfg: Source run configuration.
        **kwargs: Arguments of :func:`build_split_bundle_spec`.

    Returns:
        An evaluation environment bound to the bundle.
    """
    from simulation.environment.worker import make_bundle_env

    return make_bundle_env(build_split_bundle_spec(cfg, **kwargs))


def evaluate_checkpoint_split(provider: Any, *, stochastic: bool, **kwargs: Any) -> dict[str, Any]:
    """Replay one final split using the explicitly selected policy action mode.

    Args:
        provider: Decision provider that maps observations to actions.
        stochastic: Whether to enable or require the stochastic.
        **kwargs: Keyword arguments forwarded to the provider.

    Returns:
        Evaluation output of the final replay of the split.
    """
    if hasattr(provider, "metadata") and hasattr(provider, "predict"):
        return evaluate_provider(provider, deterministic=not stochastic, **kwargs)
    return evaluate_model(provider, deterministic=not stochastic, **kwargs)


def resolve_replay_eod_risk(
    eod_risk: dict[str, Any], *, disable_peak_eod_dd_policy: bool
) -> dict[str, Any]:
    """Copy replay EOD settings, optionally removing the training-only peak-DD policy.

    Args:
        eod_risk: Key-value data used for the eod risk.
        disable_peak_eod_dd_policy: Whether to enable or require the disable peak eod dd policy.

    Returns:
        Copy of the replay end-of-day risk settings.
    """
    resolved = dict(eod_risk)
    if disable_peak_eod_dd_policy:
        resolved["peak_trailing_dd_limit_usd"] = 0.0
    return resolved


def evaluate_train_split(
    provider: Any,
    *,
    stochastic: bool,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    tickbook: Any,
    legacy_sequence_columns: bool,
    eval_common: dict[str, Any],
    initial_balance: float,
    periods_per_year: int,
    sequence_columns_override: tuple[str, ...] | None = None,
    env: Any | None = None,
) -> tuple[dict[str, Any], Any]:
    """Evaluate only the supplied training split and calculate its metrics.

    Args:
        provider: Decision provider that maps observations to actions.
        stochastic: Whether to enable or require the stochastic.
        bars: Market bars to process.
        features: Feature DataFrame indexed by bar timestamp.
        tickbook: Tick-quote book used to fill orders.
        legacy_sequence_columns: Whether to enable or require the legacy sequence columns.
        eval_common: Key-value data used for the eval common.
        initial_balance: Numeric value used for the initial balance.
        periods_per_year: Numeric value used for the periods per year.
        sequence_columns_override: Exact recorded sequence coordinates, when replaying a saved
            schema.
        env: Prebuilt bundle environment; when given, bars, features and tickbook are unused.

    Returns:
        Metrics of the training split and the replay result, as a pair.
    """
    source = (
        {"bars": pd.DataFrame(), "features": pd.DataFrame(), "tickbook": None, "env": env}
        if env is not None
        else {"bars": bars, "features": features, "tickbook": tickbook}
    )
    result = evaluate_checkpoint_split(
        provider,
        stochastic=stochastic,
        legacy_sequence_columns=legacy_sequence_columns,
        sequence_columns_override=sequence_columns_override,
        **source,
        **eval_common,
    )
    result["initial_balance"] = initial_balance
    metrics = calculate_metrics(
        result["equity"],
        trades=result["trades"],
        n_sessions=result.get("n_sessions", 1),
        n_breach_sessions=result.get("n_breach_sessions", 0),
        initial_balance=initial_balance,
        periods_per_year=periods_per_year,
        **account_path_metric_inputs(result),
    )
    return result, metrics


def _replay_ledger_frame(name: str, value: Any) -> pd.DataFrame:
    """Convert one captured replay ledger to a stable tabular artifact.

    Args:
        name: Ledger field name used in errors and tabular conversion.
        value: Captured DataFrame, Series, or list of row records.

    Returns:
        Copy of the ledger as a DataFrame.
    """
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, pd.Series):
        index_name = str(value.index.name or "time")
        return value.to_frame(name="value").rename_axis(index=index_name).reset_index()
    if isinstance(value, list):
        return pd.DataFrame.from_records(value)
    raise TypeError(f"replay ledger {name!r} must be a pandas object or list of records")


def _reconciliation_is_clean(report: Any) -> bool:
    """Accept only a matched report with an explicit integer zero failure count.

    Args:
        report: Reconciliation output to validate.

    Returns:
        Whether it has matched status and a typed zero failure count.
    """
    if not isinstance(report, dict):
        return False
    failure_count = report.get("failure_count")
    return (
        report.get("status") == "matched"
        and isinstance(failure_count, int)
        and not isinstance(failure_count, bool)
        and failure_count == 0
    )


def _write_train_only_replay_ledger(output_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Write full train-split replay ledgers, rejecting incomplete traces.

    Args:
        output_dir: Destination directory for exported replay tables.
        result: Train-only evaluation result containing complete replay ledgers.

    Returns:
        Ledger export metadata keyed by the source result field.
    """
    for field in ("policy_decisions_complete", "account_state_trace_complete"):
        if result.get(field) is not True:
            raise ValueError(f"cannot export replay ledger: {field} is not true")

    ledger_fields = (
        "equity",
        "trades",
        "policy_decisions",
        "account_state_trace",
        "breaches",
        "breach_events",
        "trade_setup_decisions",
        "cycle_events",
        "payout_events",
    )
    required_fields = set(ledger_fields) - {"trade_setup_decisions"}
    missing = sorted(required_fields - result.keys())
    if missing:
        raise ValueError(f"cannot export replay ledger: missing fields {missing}")

    frames = {
        name: _replay_ledger_frame(name, result[name]) for name in ledger_fields if name in result
    }
    if (
        "trade_setup_candidate_id" in frames["policy_decisions"].columns
        and "trade_setup_decisions" not in frames
    ):
        raise ValueError(
            "cannot export replay ledger: setup-aware policy decisions lack trade_setup_decisions"
        )
    n_steps = int(result.get("n_steps", 0))
    for name in ("policy_decisions", "account_state_trace"):
        if len(frames[name]) != n_steps:
            raise ValueError(
                f"cannot export replay ledger: {name} has {len(frames[name])} rows for "
                f"{n_steps} rollout steps"
            )
    account_state_reconciliation = reconcile_account_state_trace(
        frames["account_state_trace"],
        frames["trades"],
        breach_events=result["breach_events"],
    )
    policy_decision_reconciliation = reconcile_policy_decisions(
        frames["policy_decisions"],
        frames["trades"],
        breach_events=result["breach_events"],
    )
    account_state_matched = _reconciliation_is_clean(account_state_reconciliation)
    policy_decisions_matched = _reconciliation_is_clean(policy_decision_reconciliation)
    if not account_state_matched or not policy_decisions_matched:
        diagnostic_artifacts: dict[str, dict[str, Any]] = {}
        for name, frame in frames.items():
            filename = f"diagnostic_replay_{name}.csv"
            payload = (
                ""
                if frame.empty and len(frame.columns) == 0
                else frame.to_csv(index=False, lineterminator="\n", float_format="%.17g")
            )
            path = write_text_atomic(output_dir / filename, payload)
            diagnostic_artifacts[name] = {
                "path": filename,
                "row_count": len(frame),
                "sha256": file_sha256(path),
            }
        write_json_atomic(
            output_dir / "replay_ledger_diagnostic.json",
            {
                "schema_version": "checkpoint_replay_ledger_diagnostic.v1",
                "complete": False,
                "test_split_evaluated": False,
                "n_steps": n_steps,
                "account_state_reconciliation": account_state_reconciliation,
                "policy_decision_reconciliation": policy_decision_reconciliation,
                "artifacts": diagnostic_artifacts,
            },
        )
        raise ValueError(
            "cannot export complete replay ledger: account-state/daily-risk "
            f"reconciliation is {account_state_reconciliation.get('status')} "
            f"({account_state_reconciliation.get('failure_count')} failures; "
            f"{account_state_reconciliation.get('failures', [])[:10]}), "
            "policy-decision/action reconciliation is "
            f"{policy_decision_reconciliation.get('status')} "
            f"({policy_decision_reconciliation.get('failure_count')} failures; "
            f"{policy_decision_reconciliation.get('failures', [])[:10]}). "
            "Diagnostic traces were preserved in replay_ledger_diagnostic.json."
        )

    artifacts: dict[str, dict[str, Any]] = {}
    for name in ledger_fields:
        if name not in frames:
            continue
        frame = frames[name]
        filename = f"replay_{name}.csv"
        payload = (
            ""
            if frame.empty and len(frame.columns) == 0
            else frame.to_csv(index=False, lineterminator="\n", float_format="%.17g")
        )
        path = write_text_atomic(output_dir / filename, payload)
        artifacts[name] = {
            "path": filename,
            "row_count": len(frame),
            "sha256": file_sha256(path),
        }

    return {
        "schema_version": "checkpoint_replay_ledger.v1",
        "complete": True,
        "test_split_evaluated": False,
        "n_steps": n_steps,
        "account_state_reconciliation": account_state_reconciliation,
        "policy_decision_reconciliation": policy_decision_reconciliation,
        "artifacts": artifacts,
    }


def write_train_only_screen_report(
    output_dir: Path,
    report: dict[str, Any],
    *,
    replay_result: dict[str, Any] | None = None,
) -> Path:
    """Write the minimal train-only candidate screen into a new directory.

    Args:
        output_dir: Directory the output files are written to.
        report: Key-value data used for the report.
        replay_result: Optional complete training replay ledgers to export alongside the report.

    Returns:
        Path of the written train-only screen report.
    """
    report["evaluation_provenance"] = build_evaluation_provenance(repository_root(__file__))
    output_dir.mkdir(parents=True, exist_ok=False)
    if replay_result is not None:
        report["replay_ledger"] = _write_train_only_replay_ledger(output_dir, replay_result)
    report_path = output_dir / "train_only_screen.json"
    write_json_atomic(report_path, report)
    return report_path


def main() -> None:
    """Re-evaluate a retained checkpoint against the requested run data.

    Raises:
        SystemExit: If an option combination is invalid, or the run directory does not exist.
        ValueError: If the source run manifest lacks feature-cache or dataset identities, its
            sections have the wrong type, the checkpoint algorithm is unsupported, or a tick-fill
            override is invalid.
    """
    args = build_reanalysis_parser().parse_args()
    development_validation = getattr(args, "development_validation", False)
    verified_input_manifest = getattr(args, "verified_input_manifest", None)
    verified_input_sha256 = getattr(args, "verified_input_sha256", None)
    if args.skip_train_replay and args.train_only_screen:
        raise SystemExit("--skip-train-replay cannot be combined with --train-only-screen")
    if args.export_replay_ledger and not args.train_only_screen:
        raise SystemExit("--export-replay-ledger requires --train-only-screen")
    if args.use_recorded_sequence_schema and args.allow_legacy_sequence_schema:
        raise SystemExit(
            "--use-recorded-sequence-schema cannot be combined with --allow-legacy-sequence-schema"
        )
    try:
        validate_train_only_feature_snapshot_request(
            train_only_screen=bool(args.train_only_screen),
            source_feature_cache=args.source_feature_cache,
            train_only_feature_snapshot=args.train_only_feature_snapshot,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    run_dir = Path(args.run)
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")
    stochastic = resolve_reanalysis_action_mode(run_dir, args.stochastic)
    action_rng_seed = resolve_reanalysis_action_seed(run_dir, args.seed, stochastic=stochastic)
    try:
        validate_train_only_action_mode(
            train_only_screen=args.train_only_screen,
            stochastic=stochastic,
            action_rng_seed=action_rng_seed,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    output_dir = Path(args.output)
    if development_validation and (
        args.test_window is not None or not verified_input_manifest or not verified_input_sha256
    ):
        raise ValueError("development reanalysis requires pinned inputs and the snapshot window")
    if not development_validation and (verified_input_manifest or verified_input_sha256):
        raise ValueError("pinned reanalysis inputs require development validation")
    _validate_reanalysis_request(
        run_dir, output_dir, allow_historical=args.allow_historical or development_validation
    )

    if action_rng_seed is not None:
        log.info("Sampled-action RNG seed: %d", action_rng_seed)
    elif stochastic:
        log.warning(
            "Stochastic policy actions enabled without an action RNG seed; this evaluation "
            "will not reproduce a prior sampled-action replay."
        )
    policy_action_mode = "stochastic" if stochastic else "deterministic"
    log.info("Policy action mode: %s", policy_action_mode)

    def seed_action_rng() -> None:
        """Reset global RNGs to the run's seed, then the action sampler to the recorded seed.

        The training run reseeds numpy, ``random`` and torch before each evaluation; environment
        draws such as fill latency read those globals, so the replay must reseed them too.
        """
        seed_global_rngs(int(source_manifest["seed"]))
        if action_rng_seed is not None:
            random.seed(action_rng_seed)
            np.random.seed(action_rng_seed)
            seed_sb3(action_rng_seed)

    cfg = _load_run_config(run_dir)
    if development_validation:
        from evaluation.period_role import validate_development_reanalysis

        validate_development_reanalysis(cfg)
    source_windows = recorded_windows_from_config(cfg)
    source_role = str(cfg.evaluation.get("period_role", "final_report_only"))
    diffs = config_differences(cfg, load_config())
    if diffs:
        # Informational only: the replay runs the run's own snapshot, so these keys do not change it.
        log.info(
            "Snapshot differs from the current default config (%d key(s) shown; the replay uses "
            "the snapshot):\n  %s",
            len(diffs),
            "\n  ".join(diffs),
        )
    if args.test_window is not None:
        apply_test_window_override(cfg, *args.test_window)
    source_stop_menu = [
        str(value).upper() for value in cfg.risk.get("target_timeframes", ["M5", "M15", "H1"])
    ]
    if args.use_current_stop_menu:
        current_stop_menu = [str(value).upper() for value in load_config().risk.target_timeframes]
        cfg.risk.target_timeframes = current_stop_menu
        log.warning(
            "Changed-policy diagnostic: source stop menu=%s current stop menu=%s",
            source_stop_menu,
            current_stop_menu,
        )
    # The run's own snapshot is authoritative for data, split, and risk settings,
    # but how many charts to draw is a present-day rendering choice. A snapshot
    # written before a config change must not force the slow default back on.
    save_html = (
        bool(getattr(cfg.output, "save_html", False)) if args.save_html is None else args.save_html
    )
    max_order_charts = args.max_charts
    if max_order_charts is None:
        max_order_charts = int(getattr(cfg.output, "max_order_charts", 0) or 0)
    log.info(
        "Chart rendering: save_html=%s max_order_charts=%d (CLI overrides snapshot)",
        save_html,
        max_order_charts,
    )
    ckpt_path = resolve_checkpoint(run_dir, args.checkpoint)
    log.info("Loading model: %s", ckpt_path)
    source_manifest_path = run_dir / "run_manifest.json"
    source_manifest: dict[str, Any] = {}
    if source_manifest_path.is_file():
        manifest_value = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest_value, dict):
            raise ValueError("source run manifest must be a JSON object")
        source_manifest = manifest_value
    source_feature_cache = source_manifest.get("feature_cache")
    source_datasets = source_manifest.get("datasets")
    if (
        source_feature_cache is None or source_datasets is None
    ) and not args.allow_legacy_data_provenance:
        raise ValueError(
            "source run manifest lacks feature-cache or dataset identities; pass "
            "--allow-legacy-data-provenance only for an explicitly unverified legacy replay"
        )
    if not isinstance(source_datasets, dict):
        raise ValueError("source run manifest datasets must be an object")
    checkpoint_hash_disposition = validate_checkpoint_manifest_hash(ckpt_path, source_manifest)
    training_protocol = source_manifest.get("training_protocol", {})
    if not isinstance(training_protocol, dict):
        raise ValueError("source run manifest training_protocol must be an object")
    if development_validation:
        config_record = source_manifest.get("config", {})
        if (
            config_record.get("sha256") != file_sha256(run_dir / "config.yaml")
            or training_protocol.get("verified_input_manifest_sha256") != verified_input_sha256
        ):
            raise ValueError("development reanalysis source identity differs")
    checkpoint_algo = str(training_protocol.get("algorithm", "ppo")).strip().lower()
    if checkpoint_algo not in {"ppo", "sac"}:
        raise ValueError(f"unsupported source checkpoint algorithm: {checkpoint_algo!r}")
    model: Any = load_checkpoint(
        ckpt_path,
        legacy_layout_key=args.legacy_action_layout,
        algo=checkpoint_algo,
    )
    model = reapply_run_device_policy(model, cfg)
    if getattr(args, "emulate_cuda_tf32", False):
        emulate_tf32_policy(model)
    expected_stop_schema = build_stop_candidate_schema(cfg)
    checkpoint_stop_schema = getattr(model, "stop_candidate_schema", None)
    manifest_stop_schema = source_manifest.get("stop_candidate_schema")
    stop_schema_disposition = validate_stop_candidate_schema(
        checkpoint_schema=checkpoint_stop_schema,
        manifest_schema=manifest_stop_schema,
        expected_schema=expected_stop_schema,
        allow_legacy=bool(args.allow_legacy_stop_schema),
        allow_changed_menu=bool(args.use_current_stop_menu),
    )
    policy = resolve_trading_policy(cfg)
    expected_observation_schema = build_observation_schema(
        (
            OBSERVATION_SCHEMA_REPEATED_PAYOUT
            if policy.repeated_payout
            else str(cfg.env.get("observation_schema_version", "account-state-v1"))
        ),
        entry_state_visibility=bool(
            cfg.env.get("entry_state_machine", False)
            and cfg.env.get("entry_state_observation", True)
        ),
        entry_budget_visibility=bool(cfg.env.get("entry_budget_observation", False)),
    )
    validate_sb3_observation_schema(
        model,
        expected_observation_schema,
        allow_legacy_v1=bool(args.allow_legacy_observation_schema),
    )
    canonical_setup = bool(cfg.env.get("trade_setup_actions", False))
    from decisioning.trade_setup import TRADE_SETUP_TIMEFRAMES, trade_setup_observation_schema

    # Mirror the environment factory: the mask depends on the run's candidate timeframes and HTF flag.
    validate_model_trade_setup_observation_schema(
        model,
        trade_setup_observation_schema(
            tuple(cfg.env.get("trade_setup_candidate_timeframes", TRADE_SETUP_TIMEFRAMES)),
            completed_htf_history_enabled=bool(cfg.env.get("completed_htf_history_enabled", True)),
        )
        if canonical_setup
        else None,
    )
    from decisioning.trade_setup import candidate_geometry_observation_schema

    validate_model_candidate_geometry_observation_schema(
        model,
        candidate_geometry_observation_schema()
        if bool(cfg.env.get("candidate_geometry_actions", False))
        else None,
    )
    is_overlay = bool(cfg.env.get("strategy_actions", False))
    if is_overlay:
        if args.legacy_action_layout == "legacy4_no_exit_v1":
            if not args.allow_legacy_action_schema:
                raise ValueError("legacy4_no_exit_v1 requires --allow-legacy-action-schema")
                # Historical 4D policies had no exit coordinate. Pin every optional
                # coordinate off before constructing the current 5D target layout.
            cfg.env.agent_direction_control = False
            cfg.env.allow_agent_sl_mode = False
            cfg.env.allow_agent_tp_mode = False
            cfg.env.allow_multi_tp = False
            cfg.env.allow_simplex = False
        schema = build_action_schema_from_config(cfg.env)
        model = validate_sb3_overlay_action_schema(
            model,
            schema,
            allow_legacy=args.allow_legacy_action_schema,
            legacy_layout_key=args.legacy_action_layout,
        )
    elif is_sb3_box_model(model):
        raise ValueError("Box checkpoint with non-overlay run config: action semantics unclear")
    elif is_sb3_discrete_model(model):
        discrete_schema = (
            build_direction_action_schema()
            if bool(cfg.env.get("direction_only_actions", False))
            else build_discrete_trading_action_schema(int(model.action_space.n))
        )
        source_action_schema = source_manifest.get("action_schema")
        if source_action_schema is not None and not isinstance(source_action_schema, dict):
            raise ValueError("source run manifest action_schema must be an object or null")
        validate_sb3_discrete_action_schema(
            model,
            discrete_schema,
            source_action_schema,
            allow_legacy=bool(args.allow_legacy_action_schema),
            legacy_layout_key=args.legacy_action_layout,
        )

    datasets = reconstruct_reanalysis_datasets(
        args=args,
        run_dir=run_dir,
        cfg=cfg,
        source_manifest=source_manifest,
    )
    primary_ticks = datasets.primary_ticks
    if args.spread_multiplier != 1.0:
        if primary_ticks is None:
            raise ValueError("--spread-multiplier requires tick quotes")
        primary_ticks = primary_ticks.with_spread_multiplier(args.spread_multiplier)
    features = datasets.features
    train_bars = datasets.train_bars
    test_bars = datasets.test_bars
    train_feat = datasets.train_features
    test_feat = datasets.test_features
    train_sec = datasets.train_secondary
    test_sec = datasets.test_secondary
    train_end = datasets.train_end
    test_start = datasets.test_start
    feat_cache = datasets.feature_cache
    feature_cache_disposition = datasets.feature_cache_disposition
    evaluated_feature_cache_hash = datasets.evaluated_feature_cache_hash
    evaluated_feature_cache_file_sha256 = datasets.evaluated_feature_cache_file_sha256
    source_cache_replay_path = datasets.source_cache_replay_path
    evaluated_datasets = datasets.dataset_records
    dataset_parity_disposition = datasets.dataset_parity_disposition
    training_data_source = datasets.training_data_source
    backend_parity_disposition = datasets.backend_parity_disposition
    train_feature_snapshot_path = datasets.train_feature_snapshot_path
    train_tickbook = ticks_covering(primary_ticks, train_bars)

    # Eval CLI does not expose training --algo / --reward flags; PPO replay
    # uses the configuration's saved environment defaults.
    if args.tick_fill_slippage_points < 0:
        raise ValueError("--tick-fill-slippage-points cannot be negative")
    eval_common, eval_strategy, _, _, _ = build_eval_common(
        cfg,
        args=None,
        env_vae=None,
        pre_ny_by_date=None,
        tick_fill_slippage_points=args.tick_fill_slippage_points,
        arch=str(source_manifest["training_architecture"]["arch"]),
    )
    eval_common["eod_risk"] = resolve_replay_eod_risk(
        dict(eval_common["eod_risk"]),
        disable_peak_eod_dd_policy=args.disable_peak_eod_dd_policy,
    )
    if args.tick_fill_slippage_points and not eval_common["tick_execution_required"]:
        raise ValueError("tick-fill slippage override requires tick execution in the saved config")
    execution_seed = resolve_execution_seed(args.seed, source_manifest)
    if eval_common["randomized_fill_latency_ms"] > 0 and execution_seed is None:
        raise ValueError(
            "randomized tick-fill reanalysis requires --seed or a seed in the source run manifest"
        )
    eval_common["execution_seed"] = execution_seed
    sequence_schema_is_legacy = source_manifest.get("sequence_feature_schema") is None
    use_legacy_sequence_columns = bool(
        sequence_schema_is_legacy and args.allow_legacy_sequence_schema
    )
    observation_column_selector = (
        select_legacy_obs_columns if use_legacy_sequence_columns else select_obs_columns
    )
    sequence_columns = [
        str(column)
        for column in observation_column_selector(features, eval_strategy.raw_columns).columns
    ]
    if canonical_setup:
        # Mirror the environment: candidate features are not model history in setup-action runs.
        from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns

        candidate_columns = {name for _, name in trade_setup_candidate_feature_columns()}
        sequence_columns = [
            column for column in sequence_columns if column not in candidate_columns
        ]
    if "reachable_r" not in sequence_columns:
        sequence_columns.append("reachable_r")
    current_sequence_schema = build_sequence_feature_schema(
        sequence_columns,
        include_validity_channels=bool(cfg.env.get("feature_validity_channels", False)),
    )
    sequence_columns_override: tuple[str, ...] | None = None
    if args.use_recorded_sequence_schema:
        generated_columns = {"reachable_r"}
        if bool(cfg.env.get("reachable_r_validity_mask", False)):
            generated_columns.add("reachable_r_valid")
        expected_sequence_schema, sequence_columns_override = resolve_recorded_sequence_schema(
            source_manifest.get("sequence_feature_schema"),
            available_columns={
                str(column) for column in train_feat.select_dtypes(include="number").columns
            },
            generated_columns=generated_columns,
            train_only_screen=bool(args.train_only_screen),
            has_train_only_feature_snapshot=train_feature_snapshot_path is not None,
            mtf_enabled=bool(eval_common.get("mtf", False)),
            feature_validity_channels=bool(cfg.env.get("feature_validity_channels", False)),
        )
        sequence_schema_disposition = "recorded_manifest_schema_opt_in"
    else:
        expected_sequence_schema = current_sequence_schema
        sequence_schema_disposition = validate_sequence_feature_schema(
            source_manifest.get("sequence_feature_schema"),
            expected_sequence_schema,
            allow_legacy=bool(args.allow_legacy_sequence_schema),
        )
    validate_sequence_input_width(
        model,
        policy_sequence_width(
            expected_sequence_schema["columns"],
            mtf=bool(eval_common.get("mtf", False)),
            validity_channels=bool(cfg.env.get("feature_validity_channels", False)),
        ),
    )
    provider = SB3DecisionProvider(
        model,
        input_schema_version=expected_observation_schema.version,
    )

    train_tickbook = ticks_covering(primary_ticks, train_bars)
    if args.train_only_screen:
        seed_action_rng()
        train_result, train_m = evaluate_train_split(
            provider,
            stochastic=stochastic,
            bars=train_bars,
            features=train_feat,
            tickbook=train_tickbook,
            legacy_sequence_columns=use_legacy_sequence_columns,
            eval_common=eval_common,
            initial_balance=float(cfg.account.initial_balance),
            periods_per_year=evaluation_periods_per_year(cfg),
            sequence_columns_override=sequence_columns_override,
        )
        log.info(
            "[train screen] Sharpe=%.3f  MaxDD=%.2f%%  Trades=%d  Return=%.2f%%  fail_time=%s",
            ratio_metric_display(train_m, "sharpe"),
            train_m.max_drawdown * 100,
            train_m.n_trades,
            train_m.total_return_pct,
            train_result.get("fail_time"),
        )
        train_dataset_records = _evaluation_dataset_records(
            train_bars=train_bars,
            train_features=train_feat,
            test_bars=train_bars.iloc[:0],
            test_features=train_feat.iloc[:0],
            train_secondary=train_sec,
            primary_ticks=train_tickbook,
        )
        train_dataset_records = {
            key: value
            for key, value in train_dataset_records.items()
            if key in {"train_bars", "train_features", "train_secondary", "primary_ticks"}
        }
        report_path = write_train_only_screen_report(
            output_dir,
            {
                "artifact_role": (
                    "changed_policy_train_only_diagnostic"
                    if args.use_current_stop_menu
                    else "candidate_screen_train_only"
                ),
                "policy_comparison_disposition": (
                    "current_8_timeframe_stop_menu_changed_policy_diagnostic"
                    if args.use_current_stop_menu
                    else "source_stop_menu_compatibility_replay"
                ),
                "stop_menu_comparison": {
                    "source_timeframes": source_stop_menu,
                    "evaluated_timeframes": list(expected_stop_schema["stop_menu_timeframes"]),
                    "schema_disposition": stop_schema_disposition,
                },
                "test_split_evaluated": False,
                "source_run": str(run_dir.resolve()),
                "source_run_manifest_sha256": (
                    file_sha256(source_manifest_path) if source_manifest_path.is_file() else None
                ),
                "source_config_sha256": (
                    file_sha256(run_dir / "config.yaml")
                    if (run_dir / "config.yaml").is_file()
                    else None
                ),
                "checkpoint": str(ckpt_path.resolve()),
                "checkpoint_sha256": file_sha256(ckpt_path),
                "checkpoint_manifest_hash_disposition": checkpoint_hash_disposition,
                "training_split": {
                    "start": str(train_bars.index.min()),
                    "end": str(train_bars.index.max()),
                    "bar_count": len(train_bars),
                    "metrics": asdict(train_m),
                    "trade_count": train_m.n_trades,
                    "survived_full_period": train_result.get("survived_full_year") is True,
                    "completed_data_split": train_result.get("completed_data_split") is True,
                    "episode_end_reason": train_result.get("episode_end_reason"),
                    "fail_time": (
                        str(train_result["fail_time"])
                        if train_result.get("fail_time") is not None
                        else None
                    ),
                },
                "training_input_identity": train_dataset_records,
                "dataset_parity_disposition": dataset_parity_disposition,
                "tick_identity_scope": {
                    "source_manifest_full_tick_record": (
                        source_datasets.get("primary_ticks")
                        if isinstance(source_datasets, dict)
                        else None
                    ),
                    "replayed_training_tick_record": train_dataset_records.get("primary_ticks"),
                    "full_tick_identity_reloaded": False,
                    "disposition": "training_partition_only",
                },
                "feature_cache": {
                    "identity": feat_cache.name,
                    "path": str(feat_cache.resolve()),
                    "content_hash": evaluated_feature_cache_hash or None,
                    "file_sha256": evaluated_feature_cache_file_sha256,
                    "disposition": feature_cache_disposition,
                    "identity_scope": (
                        "train_features_frame_only"
                        if train_feature_snapshot_path is not None
                        else "feature_cache"
                    ),
                },
                "train_feature_snapshot": (
                    {
                        "path": str(train_feature_snapshot_path),
                        "file_sha256": evaluated_feature_cache_file_sha256,
                        "train_features_sha256": evaluated_datasets["train_features"]["sha256"],
                        "source_run_train_features_sha256": source_datasets["train_features"][
                            "sha256"
                        ],
                        "dataset_identity_verified": True,
                        "scope": "training_split_only; original_full_cache_bytes_not_claimed",
                    }
                    if train_feature_snapshot_path is not None
                    else None
                ),
                "evaluation_protocol": {
                    "policy_action_mode": policy_action_mode,
                    "seed": action_rng_seed,
                    "execution_seed": execution_seed,
                    "training_data_source": training_data_source,
                    "evaluation_backend": "frame",
                    "backend_parity_disposition": backend_parity_disposition,
                    "sequence_feature_schema": expected_sequence_schema,
                    "sequence_feature_schema_disposition": sequence_schema_disposition,
                    "recorded_sequence_schema_opt_in": bool(args.use_recorded_sequence_schema),
                    "current_source_selected_sequence_schema": (
                        current_sequence_schema if args.use_recorded_sequence_schema else None
                    ),
                    "observation_schema": expected_observation_schema.to_dict(),
                },
            },
            replay_result=train_result if args.export_replay_ledger else None,
        )
        log.info("Train-only screen written to %s", report_path)
        return

    seed_action_rng()
    # The run evaluates the test window through its bundle environment unless development_only.
    if cfg.evaluation.get("development_only", False) is not True:
        test_env = build_split_bundle_env(
            cfg,
            bars=test_bars,
            feat=test_feat,
            primary_ticks=primary_ticks,
            cache_dir=Path(str(cfg.data.cache_dir)),
            feature_config_hash=Path(str(source_manifest["feature_cache"]["identity"])).stem,
            arch=str(source_manifest["training_architecture"]["arch"]),
        )
        test_source = {
            "bars": pd.DataFrame(),
            "features": pd.DataFrame(),
            "tickbook": None,
            "env": test_env,
        }
    else:
        test_source = {
            "bars": test_bars,
            "features": test_feat,
            "tickbook": ticks_covering(primary_ticks, test_bars),
        }
    test_result = evaluate_checkpoint_split(
        provider,
        stochastic=stochastic,
        legacy_sequence_columns=use_legacy_sequence_columns,
        **test_source,
        **eval_common,
    )
    test_result["initial_balance"] = cfg.account.initial_balance
    test_m = calculate_metrics(
        test_result["equity"],
        trades=test_result["trades"],
        n_sessions=test_result.get("n_sessions", 1),
        n_breach_sessions=test_result.get("n_breach_sessions", 0),
        initial_balance=float(cfg.account.initial_balance),
        periods_per_year=evaluation_periods_per_year(cfg),
        **account_path_metric_inputs(test_result),
    )
    log.info(
        "[test] Sharpe=%s  MaxDD=%.2f%%  Trades=%d  Return=%.2f%%  fail_time=%s",
        ratio_metric_display(test_m, "sharpe"),
        test_m.max_drawdown * 100,
        test_m.n_trades,
        test_m.total_return_pct,
        test_result.get("fail_time"),
    )
    test_episodes = None
    if args.episode_eval and cfg.evaluation.get("development_only", False) is not True:
        _, episode_seed = episode_eval_settings(cfg)
        test_episodes = evaluate_sampled_episodes(
            provider,
            build_split_bundle_spec(
                cfg,
                bars=test_bars,
                feat=test_feat,
                primary_ticks=primary_ticks,
                cache_dir=Path(str(cfg.data.cache_dir)),
                feature_config_hash=Path(str(source_manifest["feature_cache"]["identity"])).stem,
                arch=str(source_manifest["training_architecture"]["arch"]),
            ),
            n_episodes=int(args.episode_eval),
            base_seed=episode_seed,
            deterministic=not stochastic,
            periods_per_year=evaluation_periods_per_year(cfg),
            eval_kwargs={**eval_common, "legacy_sequence_columns": use_legacy_sequence_columns},
        )
    replay_window = (
        tuple(args.test_window) if args.test_window is not None else source_windows.get(source_role)
    )
    behaviour_reference = (
        select_reference(recorded_outcomes(run_dir, source_windows), *replay_window)
        if replay_window is not None
        else None
    )
    behaviour_check = compare_behaviour(
        behaviour_reference.metrics if behaviour_reference is not None else None,
        asdict(test_m),
    )
    behaviour_identity = verdict_record(behaviour_check, behaviour_reference, replay_window)
    reference_label = (
        behaviour_reference.source if behaviour_reference is not None else "none for window"
    )
    if behaviour_check.status == "changed":
        log.warning(
            "Behaviour identity changed against %s: %s",
            reference_label,
            behaviour_check.differences,
        )
    else:
        log.info("Behaviour identity %s (reference: %s)", behaviour_check.status, reference_label)
    seed_action_rng()
    replayed: tuple[dict[str, Any], PerformanceMetrics] | None = None
    if not args.skip_train_replay:
        train_env = None
        if cfg.evaluation.get("development_only", False) is not True:
            train_env = build_split_bundle_env(
                cfg,
                bars=train_bars,
                feat=train_feat,
                primary_ticks=primary_ticks,
                cache_dir=Path(str(cfg.data.cache_dir)),
                feature_config_hash=Path(str(source_manifest["feature_cache"]["identity"])).stem,
                arch=str(source_manifest["training_architecture"]["arch"]),
            )
        replayed = evaluate_train_split(
            provider,
            stochastic=stochastic,
            bars=train_bars,
            features=train_feat,
            tickbook=train_tickbook,
            legacy_sequence_columns=use_legacy_sequence_columns,
            eval_common=eval_common,
            initial_balance=float(cfg.account.initial_balance),
            periods_per_year=evaluation_periods_per_year(cfg),
            sequence_columns_override=None,
            env=train_env,
        )
        log.info(
            "[train] Sharpe=%s  MaxDD=%.2f%%  Trades=%d  Return=%.2f%%  fail_time=%s",
            ratio_metric_display(replayed[1], "sharpe"),
            replayed[1].max_drawdown * 100,
            replayed[1].n_trades,
            replayed[1].total_return_pct,
            replayed[0].get("fail_time"),
        )
    if test_m.n_trades == 0:
        log.error(
            "INACTIVE: evaluation produced zero completed trades; "
            "metrics are not meaningful until action behavior is diagnosed."
        )

        # Create the new destination exclusively. Even a race or interrupted
        # reanalysis cannot erase source artifacts or reuse an existing output.
    output_dir.mkdir(parents=True, exist_ok=False)
    if test_episodes is not None:
        test_episodes.to_csv(output_dir / "episodes_test.csv", index=False)
    save_run(
        run_dir=output_dir,
        train_result=replayed[0] if replayed else None,
        train_metrics=replayed[1] if replayed else None,
        train_bars=train_bars,
        train_secondary=train_sec,
        train_features=train_feat,
        test_result=test_result,
        test_metrics=test_m,
        test_bars=test_bars,
        test_secondary=test_sec,
        test_features=test_feat,
        cfg=cfg,
        save_plots=getattr(cfg.output, "save_plots", True),
        save_html=save_html,
        save_csv=getattr(cfg.output, "save_csv", True),
        dpi=getattr(cfg.output, "dpi", 150),
        max_order_charts=max_order_charts,
    )

    source_log_path = run_dir / "training_log.json"
    training_log_path = output_dir / "training_log.json"
    training_log = json.loads(source_log_path.read_text()) if source_log_path.exists() else {}
    training_log.update(
        {
            "test_sharpe": performance_metrics_payload(test_m)["sharpe"],
            "test_ratio_availability": performance_metrics_payload(test_m)["metric_availability"],
            "test_ratio_denominators": performance_metrics_payload(test_m)["metric_denominators"],
            "test_ratio_sample_counts": performance_metrics_payload(test_m)["metric_sample_counts"],
            "test_max_dd": float(test_m.max_drawdown),
            "test_trades": test_m.n_trades,
            "test_return": float(test_m.total_return_pct),
            "test_breaches": test_result.get("n_breach_sessions", 0),
            "test_survived_full_year": test_result.get("survived_full_year") is True,
            "test_completed_data_split": test_result.get("completed_data_split") is True,
            "test_episode_end_reason": test_result.get("episode_end_reason"),
            "test_fail_time": (
                str(test_result["fail_time"]) if test_result.get("fail_time") is not None else None
            ),
            "test_episodes": (
                summarize_episodes(test_episodes) if test_episodes is not None else None
            ),
            "eval_checkpoint": ckpt_path.name,
            "eval_timestamp": datetime.now().isoformat(),
            "eval_ftmo": True,
            "eval_policy_action_mode": policy_action_mode,
            "eval_seed": action_rng_seed,
            "eval_execution_seed": execution_seed,
            "eval_tick_fill_slippage_points": args.tick_fill_slippage_points,
            "eval_spread_multiplier": args.spread_multiplier,
            "eval_train_replay_skipped": args.skip_train_replay,
            "sequence_feature_schema": expected_sequence_schema,
            "sequence_feature_schema_disposition": sequence_schema_disposition,
        }
    )
    write_text_atomic(training_log_path, json.dumps(training_log, indent=2))

    manifest = {
        "artifact_role": "development_validation"
        if development_validation
        else "historical_reanalysis",
        "historical_holdout_inspected": not development_validation,
        "evaluation_provenance": build_evaluation_provenance(repository_root(__file__)),
        "source_run": str(run_dir.resolve()),
        "source_config_sha256": (
            file_sha256(run_dir / "config.yaml") if (run_dir / "config.yaml").exists() else None
        ),
        "reanalysis_config_sha256": file_sha256(output_dir / "config.yaml"),
        "checkpoint": str(ckpt_path.resolve()),
        "checkpoint_sha256": file_sha256(ckpt_path),
        "checkpoint_manifest_hash_disposition": checkpoint_hash_disposition,
        "behaviour_identity": behaviour_identity,
        "action_schema_version": getattr(model, "_action_schema_version", None),
        "action_layout_key": getattr(model, "_action_layout_key", None),
        "action_schema": getattr(model, "_action_schema", None),
        "observation_schema": expected_observation_schema.to_dict(),
        "trading_policy": policy.to_dict(),
        "sequence_feature_schema": expected_sequence_schema,
        "sequence_feature_schema_disposition": sequence_schema_disposition,
        "legacy_sequence_columns_used": use_legacy_sequence_columns,
        "legacy_action_schema_opt_in": bool(args.allow_legacy_action_schema),
        "legacy_observation_schema_opt_in": bool(args.allow_legacy_observation_schema),
        "legacy_sequence_schema_opt_in": bool(args.allow_legacy_sequence_schema),
        "legacy_stop_schema_opt_in": bool(args.allow_legacy_stop_schema),
        "legacy_data_provenance_opt_in": bool(args.allow_legacy_data_provenance),
        "stop_schema_disposition": stop_schema_disposition,
        "stop_candidate_schema": checkpoint_stop_schema or manifest_stop_schema,
        "legacy_action_layout_selected": args.legacy_action_layout,
        "feature_cache_identity": feat_cache.name,
        "feature_cache_hash": evaluated_feature_cache_hash or None,
        "feature_cache_file_sha256": evaluated_feature_cache_file_sha256,
        "evaluated_feature_cache_path": str(feat_cache.resolve()),
        "source_feature_cache_replay_path": (
            str(feat_cache) if source_cache_replay_path is not None else None
        ),
        "source_feature_cache": source_feature_cache,
        "feature_cache_disposition": feature_cache_disposition,
        "source_datasets": source_datasets,
        "evaluated_datasets": evaluated_datasets,
        "dataset_parity_disposition": dataset_parity_disposition,
        "training_data_source": training_data_source,
        "evaluation_backend": "frame",
        "backend_parity_disposition": backend_parity_disposition,
        "train_end": train_end,
        "test_start": test_start,
        "evaluation_start": datasets.evaluation_start,
        "seed": action_rng_seed,
        "metrics_protocol": {
            "annualization": {
                "periods_per_year": evaluation_periods_per_year(cfg),
                "convention": str(
                    (cfg.get("evaluation") or {}).get(
                        "annualization_convention",
                        "legacy M1 convention: 252 sessions/year x 390 bars/session",
                    )
                ),
            },
            "initial_balance": float(cfg.account.initial_balance),
            "frequency": "bar_close_equity",
            "exposure_measure": BAR_CLOSE_EXPOSURE_MEASURE,
        },
        "policy_action_mode": policy_action_mode,
        "execution_seed": execution_seed,
        "execution_cost_override": {
            "configured_cost_model_slippage_points": float(
                eval_common["cost_model"].slippage_points
            ),
            "effective_tick_fill_slippage_points": float(args.tick_fill_slippage_points),
            "applies_to": "executed_tick_side_only",
            "spread_multiplier": float(args.spread_multiplier),
            "position_sizing_cost_model_unchanged": True,
            "trigger_quote_unchanged": args.spread_multiplier == 1.0,
            "opposite_quote_side_unchanged": args.spread_multiplier == 1.0,
        },
        "evaluation_risk_overrides": {
            "peak_eod_drawdown_policy_disabled": bool(args.disable_peak_eod_dd_policy),
            "effective_peak_eod_drawdown_limit_usd": float(
                eval_common["eod_risk"].get("peak_trailing_dd_limit_usd", 0.0)
            ),
            # Same USD limits the training callback derives from the account balance.
            "daily_loss_limit_usd": float(cfg.account.initial_balance)
            * float(eval_common["guardrail_kwargs"]["daily_loss_limit_pct"]),
            "maximum_loss_limit_usd": float(cfg.account.initial_balance)
            * float(eval_common["guardrail_kwargs"]["max_loss_limit_initial_pct"]),
        },
        "reanalysis_timestamp": datetime.now().isoformat(),
        "validity_note": "Historical inspected holdout; not pristine OOS evidence.",
    }
    write_text_atomic(output_dir / "reanalysis_manifest.json", json.dumps(manifest, indent=2))
    from evaluation.reporting.evaluation_manifest import write_evaluation_manifest

    source_manifest_hash = (
        file_sha256(source_manifest_path) if source_manifest_path.is_file() else None
    )
    write_evaluation_manifest(
        output_dir,
        lineage={
            "source_run": str(run_dir.resolve()),
            "source_run_manifest_sha256": source_manifest_hash,
            "checkpoint_sha256": file_sha256(ckpt_path),
            "dataset_parity_disposition": dataset_parity_disposition,
            "historical_holdout_inspected": not development_validation,
        },
    )
    log.info("Done. Reanalysis artifacts written to: %s", output_dir)


if __name__ == "__main__":
    main()
