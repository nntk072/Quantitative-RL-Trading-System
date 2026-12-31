"""Unified localhost HTTP server exposing all QRL Studio workspaces and APIs."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib.util
import ipaddress
import json
import logging
import math
import mimetypes
import os
import platform
import re
import sqlite3
import sys
import time
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

import duckdb
import pandas as pd

from artifacts.atomic import exclusive_file_lock
from artifacts.invariants import InvariantViolationError, require, require_present
from experiments.hpo import SearchParamSpec, run_purged_walkforward_hpo
from live.operability.alerts import AlertEvent, AlertSeverity, WebhookAlertDispatcher
from live.operability.drift import DriftMonitor
from live.operability.metrics import Registry
from live.operability.tracing import ExecutionTracer
from market_data.catalog import scan_data_catalog
from market_data.loading.bars import load_bars
from market_data.vendor_reconciliation import reconcile_bar_frames
from trading.orders.execution_algos import iceberg_schedule, twap_schedule, vwap_schedule
from trading.portfolio import (
    PositionMarginSpec,
    StrategyVolatilityProfile,
    allocate_risk_parity,
    evaluate_cross_margin,
)

from .alert_stream import BinanceAlertStream, DemoAlertStream, snapshot_digest
from .alerts import StudioAlertEngine
from .compute_info import detect_compute_resources
from .config_bridge import load_training_config_schema
from .copy_trader import (
    CopyTraderManager,
    migrate_legacy_copy_profiles,
    recover_configured_copy_checkpoint,
)
from .disk_browser import (
    _is_browser_private,
    create_workspace_folder,
    delete_workspace_paths,
    get_linux_disk_summary,
    list_disk_directory,
    preview_disk_file,
    read_workspace_download,
    rename_workspace_path,
    upload_workspace_file,
    write_workspace_file,
)
from .feature_inspector import inspect_candle_features
from .feature_lab import ResearchFeatureStore, evaluate_feature_research, screen_all_features
from .governance import (
    build_action_preview,
    compare_studio_runs,
    inspect_dataset_governance,
    inspect_measured_operations,
    inspect_operations_status,
    inspect_resolved_config,
    inspect_risk_parity,
    inspect_run_governance,
    inspect_studio_preflight,
    list_studio_studies,
    preview_study_dry_run,
    studio_service_readiness,
    verify_checkpoint_eligibility,
)
from .indicators import compute_indicator_bundle
from .instruments import paper_instrument_terms, supports_paper_instrument
from .jobs import AdmittedJob, StudioJobManager
from .live_bridge import check_broker_env_readiness
from .market_feed import (
    get_binance_tick_size,
    get_watchlist_quotes,
    load_news_calendar,
    load_studio_candles,
    save_candles_to_local_archive,
    search_studio_symbols,
    yahoo_symbol_candidate,
)
from .model_trader import ModelChartRunner
from .paper_store import ConfiguredPaperStore, PaperControlStore, StudioPaperControl
from .replay import (
    StudioAccountRegistry,
    StudioPaperSession,
    compute_paper_position_size,
    compute_position_size,
    run_auto_strategy_backtest,
)
from .script_engine import SCRIPT_TEMPLATES, run_qrl_script
from .slurm_bridge import inspect_slurm_inventory, inspect_slurm_jobs, render_slurm_batch_script
from .strategy_builder import (
    NoCodeStrategySpec,
    RuleCondition,
    build_dom_ladder,
    delete_strategy_preset,
    evaluate_custom_strategy,
    list_strategy_presets,
    save_strategy_preset,
    sweep_custom_strategy,
    sweep_dom_order,
    walk_forward_custom_strategy,
)
from .stream import compare_training_runs, format_sse_event
from .tearsheet import (
    build_backtest_tearsheet,
    build_trading_statistics,
    render_printable_tearsheet_html,
    run_monte_carlo_simulation,
    run_parameter_grid_sweep,
)
from .telemetry import (
    list_training_runs,
    load_job_training_diagnostics,
    load_training_run_telemetry,
)
from .tickets import PaperTicketService
from .workspace_tools import WorkspaceDraftConflict

_JSON_TYPE = "application/json; charset=utf-8"
_HTML_TYPE = "text/html; charset=utf-8"
_TEXT_TYPE = "text/plain; charset=utf-8"
_PROM_TYPE = "text/plain; version=0.0.4; charset=utf-8"
_MAX_BODY_BYTES = 36 * 1024 * 1024
_TOKEN_TTL_SECONDS = 8 * 60 * 60
_ALLOWED_FILE_ROOTS = frozenset({"data", "outputs", "logs"})
_STATIC_DIST_DIR = (Path(__file__).resolve().parent / "static" / "dist").resolve()
_CONFIG_FILES = {
    "default": Path("config/base/default.yaml"),
    "variants": Path("config/variant_catalog.yaml"),
}


@dataclass
class StudioState:
    """Shared runtime state backing one QRL Studio HTTP server instance."""

    repo_root: Path
    allow_recovery_workspace: bool = field(default=False, kw_only=True)
    job_manager: StudioJobManager | None = None
    control_plane: StudioPaperControl = field(default_factory=StudioPaperControl)
    metrics_registry: Registry = field(default_factory=Registry)
    tracer: ExecutionTracer = field(default_factory=ExecutionTracer)
    account_registry: StudioAccountRegistry = field(default_factory=StudioAccountRegistry)
    paper_session: StudioPaperSession = field(default_factory=StudioPaperSession)
    active_candles: list[dict[str, Any]] = field(default_factory=list)
    active_symbol: str = "US100.cash"
    active_timeframe: str = "M15"
    active_feed_identity: dict[str, str] | None = None
    demo_alert_stream: DemoAlertStream = field(default_factory=DemoAlertStream)
    market_alert_stream: BinanceAlertStream = field(default_factory=BinanceAlertStream)
    last_backtest_result: dict[str, Any] | None = None
    client_events: list[dict[str, Any]] = field(default_factory=list)
    alert_engine: StudioAlertEngine = field(init=False)
    feature_store: ResearchFeatureStore | None = None
    copy_trader: CopyTraderManager | None = None
    copy_recovery_required: bool = field(default=False, init=False)
    paper_tickets: PaperTicketService = field(default_factory=lambda: PaperTicketService(None))
    paper_store: ConfiguredPaperStore | None = None
    paper_control_store: PaperControlStore | None = None
    model_runner: ModelChartRunner = field(default_factory=ModelChartRunner)
    promoted_checkpoint: str | None = None
    bearer_token: str | None = None
    token_expires_at: float | None = None
    public_origin: str | None = field(
        default_factory=lambda: os.environ.get("QRL_STUDIO_PUBLIC_ORIGIN")
    )
    assistant: Any = field(init=False)
    workspace_lock: Any = field(default_factory=RLock, repr=False)

    def __post_init__(self) -> None:
        """Resolve ``repo_root`` and ensure job manager, DB, and copy trader are attached."""
        self.repo_root = self.repo_root.resolve()
        self.alert_engine = StudioAlertEngine(self.repo_root / "logs/studio/alerts.sqlite3")
        if self.bearer_token and self.token_expires_at is None:
            self.token_expires_at = time.monotonic() + _TOKEN_TTL_SECONDS
        config_path = self.repo_root / _CONFIG_FILES["default"]
        if config_path.is_file():
            from omegaconf import OmegaConf

            config = OmegaConf.load(config_path)
            step = OmegaConf.select(config, "studio.paper_quantity_step")
            self.paper_tickets = PaperTicketService(None if step is None else float(step))
            try:
                self.account_registry.add_configured_policy(config)
            except (ValueError, KeyError, AttributeError) as exc:
                logging.getLogger(__name__).warning("Configured paper policy unavailable: %s", exc)
            else:
                self.paper_store = ConfiguredPaperStore(
                    self.repo_root,
                    config,
                    self.account_registry.active_session(),
                    self.paper_tickets,
                )
        self.paper_session = self.account_registry.active_session()
        from .assistant_routes import make_assistant

        self.assistant = make_assistant(self)
        self.paper_control_store = PaperControlStore(
            self.repo_root, self.control_plane, self.paper_store
        )
        self.control_plane.gate = self.paper_control_store
        self.paper_tickets.control_gate = self.paper_control_store
        self.paper_tickets.control = self.control_plane
        self.paper_tickets.configured_store = self.paper_store
        self.paper_tickets.registry = self.account_registry
        if self.job_manager is None:
            self.job_manager = StudioJobManager(self.repo_root)
        if self.feature_store is None:
            self.feature_store = ResearchFeatureStore(self.repo_root)
        try:
            recover_configured_copy_checkpoint(
                self.feature_store, self.paper_control_store, self.control_plane, self.paper_store
            )
            migrate_legacy_copy_profiles(
                self.feature_store, self.paper_control_store, self.control_plane, self.paper_store
            )
            if self.copy_trader is None:
                self.copy_trader = CopyTraderManager(self.feature_store)
            self.paper_tickets.bind_copy(self.copy_trader)
        except InvariantViolationError:
            if not self.allow_recovery_workspace:
                raise
            # Keep the workspace available without authorizing any paper mutations.
            self.copy_trader = None
            self.paper_tickets.copy_manager = None
            self.copy_recovery_required = True
            logging.getLogger(__name__).exception(
                "Copy ledger requires operator recovery. Paper mutations are unavailable."
            )
        self.control_plane.resume_guard = self.paper_tickets.require_resume_ready
        self.paper_session = self.account_registry.active_session()
        identity = self.paper_session.feed_identity
        if (
            not self.copy_recovery_required
            and not self.active_candles
            and identity
            and identity.get("actual_source") == "demo"
            and (
                self.paper_session.chart_cache
                or self.paper_session.open_position
                or self.paper_session.pending_orders
            )
        ):
            try:
                saved = restore_paper_chart(self)
            except (InvariantViolationError, ValueError, OSError):
                logging.getLogger(__name__).warning("Saved demo chart requires an explicit reload")
            else:
                self.active_candles = list(saved["candles"])
                self.active_symbol = identity["symbol"]
                self.active_timeframe = identity["timeframe"]
                self.active_feed_identity = dict(identity)


def _account_supports_paper_symbol(state: StudioState, source: str, symbol: str) -> bool:
    """Check both market valuation terms and the active account's cost policy.

    Args:
        state: Studio state providing the active feed and alert engine.
        source: Market data provider or source instrument identifier.
        symbol: Instrument identifier in the source provider.

    Returns:
        Whether the active account can value this source and symbol.
    """
    if state.copy_recovery_required or not symbol or not supports_paper_instrument(source, symbol):
        return False
    ledger = state.paper_session.risk_ledger
    if ledger is not None:
        try:
            ledger.instrument_costs(symbol)
        except ValueError:
            return False
    return True


def restore_paper_chart(state: StudioState) -> dict[str, Any]:
    """Read the saved chart through the last verified bar without advancing paper state.

    Args:
        state: Studio runtime containing the configured paper session.

    Returns:
        Saved chart data for display.
    """
    with state.paper_tickets.lock:
        session = state.paper_session
        identity = require_present(session.feed_identity, "saved chart identity is unavailable")
        require(
            all(identity.get(key) for key in ("actual_source", "symbol", "timeframe", "sha256")),
            "Saved chart identity is incomplete. Reload the source explicitly.",
        )
        cache = session.chart_cache
        if cache is None:
            source = identity["actual_source"]
            require(
                source in {"demo", "local_csv"},
                "Saved chart is unavailable. Reload the source explicitly.",
            )
            if source == "local_csv":
                path = (state.repo_root / identity["location"]).resolve()
                require(path.is_relative_to(state.repo_root / "data"), "invalid saved chart path")
            cache = load_studio_candles(
                state.repo_root,
                source=source,
                symbol=identity["symbol"],
                timeframe=identity["timeframe"],
                limit=session.feed_bar_count or max(20, session._last_replay_idx + 1),
                file_path=identity.get("location") or None,
            )
        candles = cache["candles"]
        digest = hashlib.sha256(
            json.dumps(candles, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        require(digest == identity["sha256"], "Saved chart changed. Reload the source explicitly.")
        idx = session._last_replay_idx
        require(
            0 <= idx < len(candles)
            and session._replay_bar(candles[idx]) == session._last_replay_bar,
            "Saved chart anchor is unavailable. Reload the source explicitly.",
        )
        visible = candles[: idx + 1]
        active_demo = (
            identity["actual_source"] == "demo"
            and state.active_feed_identity == identity
            and len(state.active_candles) > idx
            and session._replay_bar(state.active_candles[idx]) == session._last_replay_bar
        )
        return {
            "source": identity["actual_source"],
            "symbol": identity["symbol"],
            "timeframe": identity["timeframe"],
            "candles": visible,
            "price_unit": cache.get("price_unit"),
            "recovery_preview": not active_demo,
            "account_snapshot": session.snapshot(),
        }


def _control_snapshot(state: StudioState) -> dict[str, Any]:
    """Read the shared paper control gate before reporting its status.

    Args:
        state: Resolved state used by the caller.

    Returns:
        Current shared paper control state.
    """
    gate = getattr(state, "paper_control_store", None)
    if gate is None:
        return state.control_plane.status_snapshot()
    with gate.locked(state.control_plane):
        return state.control_plane.status_snapshot()


def _runtime_overview(state: StudioState) -> dict[str, Any]:
    """Collect read-only runtime capability diagnostics without exposing secrets.

    Args:
        state: Active studio state.

    Returns:
        Dictionary summarizing platform, Python, native Rust, CUDA, and jobs.
    """
    qrl_native_available = importlib.util.find_spec("qrl_native") is not None
    cuda_available = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False
    if state.job_manager is None:
        raise InvariantViolationError("studio job manager is not initialized")
    return {
        "platform": platform.platform(),
        "os_name": sys.platform,
        "python_version": platform.python_version(),
        "qrl_native_available": qrl_native_available,
        "cuda_available": cuda_available,
        "repo_root": str(state.repo_root),
        "job_count": len(state.job_manager.list_jobs()),
        "control_plane": _control_snapshot(state),
    }


def _list_repo_files(repo_root: Path, root_name: str, *, max_entries: int = 200) -> dict[str, Any]:
    """List files strictly confined inside an allow-listed repository subdirectory.

    Args:
        repo_root: Resolved repository root path.
        root_name: One of ``data``, ``outputs``, or ``logs``.
        max_entries: Maximum number of file entries returned.

    Returns:
        Dictionary with ``root``, ``exists``, and sorted relative ``entries``.

    Raises:
        InvariantViolationError: If ``root_name`` is outside the allow-list or escapes root.
    """
    require(
        root_name in _ALLOWED_FILE_ROOTS,
        "unsupported file root",
        context={"root": root_name},
    )
    target = (repo_root / root_name).resolve()
    require(
        target.is_relative_to(repo_root),
        "file path escapes repository root",
        context={"root": root_name},
    )
    if not target.exists():
        return {"root": root_name, "exists": False, "entries": []}
    entries: list[str] = []
    visited = 0
    for parent, directories, files in os.walk(target, followlinks=False):
        directories[:] = sorted(
            name for name in directories if not _is_browser_private(repo_root, Path(parent) / name)
        )
        visited += len(directories) + len(files)
        if visited > 5000:
            break
        for name in sorted(files):
            resolved = (Path(parent) / name).resolve()
            if (
                resolved.is_relative_to(repo_root)
                and not _is_browser_private(repo_root, resolved)
                and not (Path(parent) / name).is_symlink()
                and resolved.stat().st_nlink == 1
                and resolved.is_file()
            ):
                entries.append(resolved.relative_to(repo_root).as_posix())
            if len(entries) >= max_entries:
                return {"root": root_name, "exists": True, "entries": entries}
    return {"root": root_name, "exists": True, "entries": entries}


def _bars_from_json(rows: list[dict[str, Any]], label: str) -> pd.DataFrame:
    """Convert JSON OHLC rows into a sorted ``DatetimeIndex`` DataFrame.

    Args:
        rows: Sequence of bar dicts with ``ts``, ``open``, ``high``, ``low``, ``close``.
        label: Label used in validation error messages.

    Returns:
        Normalized OHLC DataFrame indexed by UTC timestamp.
    """
    require(bool(rows), f"{label} must be non-empty")
    frame = pd.DataFrame(rows)
    for col in ("ts", "open", "high", "low", "close"):
        require(col in frame.columns, f"{label} missing column", context={"column": col})
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    return frame.set_index("ts")[["open", "high", "low", "close"]].astype(float).sort_index()


def _handle_reconcile_bars(payload: dict[str, Any]) -> dict[str, Any]:
    """Run real multi-vendor OHLC bar reconciliation from a JSON request body.

    Args:
        payload: Request JSON with primary/reference sources and bar arrays.

    Returns:
        Serialized :class:`BarReconciliationReport`.
    """
    primary_df = _bars_from_json(payload.get("primary_bars", []), "primary_bars")
    reference_df = _bars_from_json(payload.get("reference_bars", []), "reference_bars")
    report = reconcile_bar_frames(
        primary_df,
        reference_df,
        primary_source=str(payload.get("primary_source", "primary")),
        reference_source=str(payload.get("reference_source", "reference")),
    )
    return report.to_dict()


def _handle_hpo_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Preview parameter sampling using a synthetic penalty, without fitting or evaluation.

    Args:
        payload: Request JSON with ``param_space``, ``n_trials``, ``seed``, and ``period_role``.

    Returns:
        Synthetic trial scores and preview identity with selection disabled.
    """
    raw_space = payload.get("param_space", [])
    require(
        isinstance(raw_space, list) and len(raw_space) > 0, "param_space must be a non-empty list"
    )
    space = [
        SearchParamSpec(
            name=str(item["name"]),
            kind=item["kind"],
            low=None if item.get("low") is None else float(item["low"]),
            high=None if item.get("high") is None else float(item["high"]),
            choices=tuple(item.get("choices", ())),
            log=bool(item.get("log", False)),
        )
        for item in raw_space
    ]

    def _deterministic_preview_score(params: Any) -> float:
        """Compute a bounded deterministic preview objective from sampled hyperparameters.

        Args:
            params: Mapping of parameter names to sampled values.

        Returns:
            Finite preview score (replace with a real CV runner for live research studies).
        """
        acc = 0.0
        for val in params.values():
            if isinstance(val, int | float) and math.isfinite(float(val)):
                acc -= abs(math.log1p(abs(float(val))))
        return acc

    n_trials = max(2, min(60, int(payload.get("n_trials", 8))))
    summary = run_purged_walkforward_hpo(
        space,
        _deterministic_preview_score,
        n_trials=n_trials,
        seed=int(payload.get("seed", 42)),
        period_role=str(payload.get("period_role", "development_validation")),
        locked_oos_guard=True,
    )
    trials_out: list[dict[str, Any]] = [
        {
            "trial_index": t.trial_index,
            "params": t.params,
            "score": t.score,
            "period_role": t.period_role,
        }
        for t in summary.trials
    ]
    running_best: float | None = None
    convergence: list[dict[str, float | int]] = []
    for t in sorted(trials_out, key=lambda x: int(x["trial_index"])):
        sc = float(t["score"])
        running_best = sc if running_best is None else max(running_best, sc)
        convergence.append(
            {
                "trial_index": int(t["trial_index"]),
                "score": sc,
                "best_so_far": running_best,
            }
        )
    return {
        "seed": summary.seed,
        "n_trials": summary.n_trials,
        "preview_only": True,
        "selection_allowed": False,
        "sampler": "random",
        "objective": "synthetic_penalty",
        "provenance_sha256": summary.provenance_sha256,
        "best_trial": {
            "trial_index": summary.best_trial.trial_index,
            "params": summary.best_trial.params,
            "score": summary.best_trial.score,
            "period_role": summary.best_trial.period_role,
        },
        "trials": trials_out,
        "convergence": convergence,
    }


def _training_arguments(payload: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Build parser-compatible training arguments from supported Studio fields.

    Args:
        payload: Draft using the Studio form vocabulary.

    Returns:
        CLI argument vector and explicit configuration overrides.
    """
    from configuration import load_config

    cfg = load_config()
    algo = str(payload.get("algorithm", cfg.agent.type)).lower()
    require(algo in {"ppo", "sac"}, "algorithm must be ppo or sac")
    role = payload.get("period_role", "development_validation")
    require(role == "development_validation", "training refused on locked/report or unknown period")
    allowed = {
        "algorithm",
        "variant",
        "arch",
        "symbol",
        "timesteps",
        "learning_rate",
        "batch_size",
        "seed",
        "seeds",
        "n_envs",
        "device",
        "gamma",
        "gae_lambda",
        "clip_range",
        "ent_coef",
        "n_steps",
        "n_epochs",
        "target_kl",
        "period_role",
        "dry_run",
        "study_id",
        "walk_forward",
        "wf_splits",
        "fine_tune_mode",
        "checkpoint_path",
        "freeze_encoder",
        "lr_schedule",
        "lr_multiplier",
        "promoted_features",
        "reward_type",
        "max_grad_norm",
    }
    require(not (payload.keys() - allowed), "unsupported training field")
    require(
        not payload.get("walk_forward")
        and payload.get("fine_tune_mode", "scratch") == "scratch"
        and not payload.get("checkpoint_path")
        and not payload.get("promoted_features")
        and not payload.get("freeze_encoder")
        and payload.get("lr_schedule", "constant") == "constant",
        "walk-forward, fine-tuning and feature binding require verified admission",
    )
    require(payload.get("max_grad_norm") is None, "max_grad_norm is not configurable")
    require(
        payload.get("reward_type", cfg.env.reward_mode) == cfg.env.reward_mode,
        "unsupported reward override",
    )
    require(
        payload.get("symbol", cfg.data.primary) == cfg.data.primary, "unsupported primary symbol"
    )
    args = ["train", "--algo", algo]
    variant = str(payload.get("variant", "default"))
    if variant != "default":
        args.extend(["--variant", variant])
    if payload.get("arch"):
        args.extend(["--arch", str(payload["arch"])])
    raw = str(payload.get("seeds", "")).strip()
    seeds = [token.strip() for token in raw.split(",")] if raw else [str(payload.get("seed", 42))]
    require(all(v.isascii() and v.isdigit() for v in seeds), "seeds must be non-negative integers")
    require(len(set(map(int, seeds))) == len(seeds), "duplicate seeds")
    args.extend(["--seeds" if len(seeds) > 1 else "--seed", *seeds])
    return args, _training_overrides(payload, algo)


def _training_overrides(payload: dict[str, Any], algo: str) -> list[str]:
    """Map form values to the canonical runtime config paths.

    Args:
        payload: Studio training request.
        algo: Selected algorithm.

    Returns:
        Key-value overrides for the training parser.
    """
    paths = {
        "timesteps": "ppo.total_timesteps",
        "n_envs": "env.n_envs",
        "device": "device",
        "learning_rate": f"{algo}.learning_rate",
        "batch_size": f"{algo}.batch_size",
        "gamma": f"{algo}.gamma",
        "ent_coef": f"{algo}.ent_coef",
    }
    if algo == "ppo":
        paths.update(
            {
                key: f"ppo.{key}"
                for key in ("gae_lambda", "clip_range", "n_steps", "n_epochs", "target_kl")
            }
        )
    overrides = []
    for key, path in paths.items():
        value = payload.get(key)
        if value is None:
            continue
        if key in {"timesteps", "batch_size", "n_envs", "n_steps", "n_epochs"}:
            require(type(value) is int and value > 0, f"{key} must be a positive integer")
        elif key == "device":
            require(value in ("cpu", "auto", "cuda", "mps"), "unsupported device")
        else:
            require(type(value) in (float, int) and math.isfinite(value), f"invalid {key}")
        overrides.append(f"{path}={value}")
    return overrides


def _build_training_launch_plan(state: StudioState, payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve the actual CLI draft without launching compute.

    Args:
        state: Studio workspace.
        payload: Training form values.

    Returns:
        Parser-checked command and resolved config identity before hardware scaling.
    """
    import shlex

    from omegaconf import OmegaConf

    from configuration.hashing import config_sha256
    from evaluation.period_role import evaluation_period_role
    from training.cli_arguments import build_train_parser
    from training.configuration.cli import load_merged_config

    args, overrides = _training_arguments(payload)
    args.extend(["--", *overrides])
    try:
        parsed = build_train_parser().parse_args(args[1:])
    except SystemExit as exc:
        raise InvariantViolationError("invalid training arguments") from exc
    cfg = load_merged_config(parsed)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise InvariantViolationError("invalid resolved configuration")
    require(all(isinstance(key, str) for key in resolved), "invalid configuration keys")
    role = evaluation_period_role(cfg)
    blockers = _training_blockers(state.repo_root, payload, parsed, cfg, role)
    return {
        "actual_period_role": role,
        "blocking_reasons": blockers,
        "can_submit": not blockers,
        "args_list": args,
        "overrides": overrides,
        "warnings": ["Draft only. Admission and hardware scaling have not been verified."],
        "effective_learning_rate": float(cfg[parsed.algo].learning_rate),
        "resolved_config_sha256": config_sha256(cast(dict[str, Any], resolved)),
        "effective_algorithm": parsed.algo,
        "effective_arch": parsed.arch or cfg.agent.arch,
        "executed": False,
        "validated": False,
        "command_preview": shlex.join(["python", "-m", "training.cli", *args]),
    }


def _training_blockers(
    root: Path, payload: dict[str, Any], parsed: argparse.Namespace, cfg: Any, role: str
) -> list[str]:
    """Explain why a resolved draft cannot yet run in this workspace.

    Args:
        root: Studio workspace.
        payload: Submitted training draft.
        parsed: Parsed training CLI arguments.
        cfg: Runtime configuration before hardware scaling.
        role: Effective evaluation role.

    Returns:
        Admission blockers, including the absence of an approved executor.
    """
    from configuration import load_config

    from .governance import _load_study_catalog_cached

    study = str(payload.get("study_id", ""))
    catalog = _load_study_catalog_cached(root)
    registered = next((item for item in catalog["studies"] if item["id"] == study), None)
    blockers = []
    if not registered or registered["type"] != "empirical":
        blockers.append("An empirical study registered in this workspace is required.")
    if role != "development_validation":
        blockers.append("Effective configuration uses report-only data.")
    if not (root / "config/base/default.yaml").is_file():
        blockers.append("Workspace configuration is unavailable.")
    else:
        from omegaconf import OmegaConf

        from configuration.configuration_loader import load_config_overlay

        workspace_cfg = load_config_overlay(root / "config/base/default.yaml")
        if OmegaConf.to_container(workspace_cfg, resolve=True) != OmegaConf.to_container(
            load_config(), resolve=True
        ):
            blockers.append("Workspace and runtime defaults differ.")
    raw = (root / str(cfg.data.raw_dir)).resolve()
    if not raw.is_relative_to(root) or not raw.is_dir():
        blockers.append("Configured data directory is unavailable.")
    else:
        from omegaconf import OmegaConf

        files = OmegaConf.to_container(cfg.data.datasets.training, resolve=True)
        if isinstance(files, dict):
            names = list(files.get("m1_files", {}).values())
            if not names or any(not (raw / name).is_file() for name in names):
                blockers.append("Training data files are missing.")
    if cfg.training.get("require_survival_gate_for_portfolio") and not cfg.training.get(
        "survival_gate_manifest"
    ):
        blockers.append("Survival qualification is required.")
    if parsed.variant and not registered:
        blockers.append("The variant is not bound to a registered study.")
    blockers.append("No approved execution context is attached to this Studio session.")
    return blockers


def _registered_action(
    state: StudioState, payload: dict[str, Any]
) -> tuple[dict[str, Any], AdmittedJob, str, str]:
    """Resolve and validate the same operator-registered action for preview and submission.

    Args:
        state: Resolved state used by the caller.
        payload: Validated request or serialized state to process.

    Returns:
        Validated action and its registered execution identity.
    """
    from .admission import resolve_registered_action

    request = {
        key: value for key, value in payload.items() if key not in {"preview_id", "request_id"}
    }
    job, draft_hash, config_hash = resolve_registered_action(state.repo_root, request)
    manager = require_present(state.job_manager, "job manager is unavailable")
    manager.validate_admitted(job, draft_sha256=draft_hash, config_sha256=config_hash)
    from .jobs import admission_preview_id

    preview_id = admission_preview_id(job)
    return (
        {
            "preview_id": preview_id,
            "can_submit": True,
            "validated": True,
            "executed": False,
            "action": request["action"],
            "study_id": request["study_id"],
            "revision": request["revision"],
            "resolved_config_sha256": config_hash,
            "actual_period_role": "development_validation",
            "execution_summary": {
                "resources": job.resource_request,
                "steps_per_seed": job.target_steps,
                "seeds": list(job.target_seeds),
                "outputs": [
                    path.relative_to(state.repo_root).as_posix() for path in job.required_outputs
                ],
                "cost_usd": None,
                "duration_seconds": None,
                "gpu_sample_interval_seconds": job.gpu_sample_interval_seconds,
                "estimate_basis": "No verified rate or runtime measurement is registered.",
            },
        },
        job,
        draft_hash,
        config_hash,
    )


def _parse_strategy_spec(payload: dict[str, Any]) -> NoCodeStrategySpec:
    """Parse a JSON payload into a validated :class:`NoCodeStrategySpec`.

    Args:
        payload: Request JSON describing entry/exit rules and risk settings.

    Returns:
        Validated :class:`NoCodeStrategySpec`.
    """

    def _to_rules(raw: Any) -> tuple[RuleCondition, ...]:
        """Convert raw rule dicts into typed :class:`RuleCondition` tuples.

        Args:
            raw: Sequence of rule dictionaries with ``left``, ``op``, ``right``.

        Returns:
            Tuple of validated rule conditions.
        """
        if not isinstance(raw, list):
            return ()
        return tuple(
            RuleCondition(left=str(r["left"]), op=str(r["op"]), right=r["right"])
            for r in raw
            if isinstance(r, dict) and r.get("left") and r.get("op") and "right" in r
        )

    combine_raw = str(payload.get("combine", "and")).lower()
    session_raw = str(payload.get("session_filter", "all")).lower()
    session_val: Any = session_raw if session_raw in ("all", "london", "ny", "rth") else "all"
    return NoCodeStrategySpec(
        name=str(payload.get("name", "Custom Strategy")),
        long_rules=_to_rules(payload.get("long_rules", [])),
        short_rules=_to_rules(payload.get("short_rules", [])),
        exit_long_rules=_to_rules(payload.get("exit_long_rules", [])),
        exit_short_rules=_to_rules(payload.get("exit_short_rules", [])),
        combine="or" if combine_raw == "or" else "and",
        initial_equity=float(payload.get("initial_equity", 100_000.0)),
        risk_per_trade_pct=float(payload.get("risk_per_trade_pct", 0.01)),
        stop_atr_mult=float(payload.get("stop_atr_mult", 1.5)),
        rr_ratio=float(payload.get("rr_ratio", 2.0)),
        daily_loss_limit_usd=float(payload.get("daily_loss_limit_usd", 2000.0)),
        trailing_max_dd_usd=float(payload.get("trailing_max_dd_usd", 3000.0)),
        session_filter=session_val,
        trailing_stop_atr=float(payload.get("trailing_stop_atr", 0.0)),
        breakeven_r=float(payload.get("breakeven_r", 0.0)),
    )


def _load_any_bars(target: Path) -> pd.DataFrame:
    """Load OHLCV bars from MT5 TSV, standard CSV, or Parquet into a DatetimeIndex frame.

    Args:
        target: Resolved file path under ``data/``.

    Returns:
        Normalized OHLCV DataFrame indexed by timestamp.
    """
    if target.suffix.lower() == ".parquet":
        df = pd.read_parquet(target)
    else:
        try:
            return load_bars(target)
        except Exception:
            df = pd.read_csv(target)
    for col in ("timestamp", "datetime", "time", "date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
            df = df.set_index(col)
            break
    df.columns = [str(c).lower() for c in df.columns]
    return df


def _audit_ohlcv_quality(repo_root: Path, rel_path: str) -> dict[str, Any]:
    """Run read-only quality checks (duplicates, monotonicity, zero-vol, outliers) on a file.

    Args:
        repo_root: Resolved repository root path.
        rel_path: Relative path under ``data/`` (CSV or Parquet).

    Returns:
        Dictionary summarizing bar count, date range, and detected quality issues.
    """
    target = (repo_root / rel_path).resolve()
    require(target.is_relative_to(repo_root / "data"), "quality audit path must be inside data/")
    require(target.is_file(), "dataset file does not exist", context={"path": rel_path})
    df = _load_any_bars(target) if target.suffix.lower() in {".csv", ".parquet"} else pd.DataFrame()
    require(not df.empty, "dataset contains no readable OHLCV bars")
    idx = df.index
    dup_count = int(idx.duplicated().sum())
    monotonic = bool(idx.is_monotonic_increasing)
    zero_vol = int((df["volume"] == 0).sum()) if "volume" in df.columns else 0
    rets = df["close"].astype(float).pct_change().dropna()
    std = float(rets.std()) if len(rets) > 1 else 0.0
    outliers = int((rets.abs() > 5.0 * std).sum()) if std > 0 else 0
    nan_count = int(df.isna().sum().sum())
    return {
        "path": rel_path,
        "bar_count": len(df),
        "start_ts": str(idx[0]),
        "end_ts": str(idx[-1]),
        "duplicate_timestamps": dup_count,
        "is_monotonic": monotonic,
        "zero_volume_bars": zero_vol,
        "outlier_bars_5sigma": outliers,
        "nan_cells": nan_count,
        "passed": dup_count == 0 and monotonic and nan_count == 0,
    }


def _resample_dataset_causal(
    repo_root: Path,
    rel_path: str,
    timeframe: str,
) -> dict[str, Any]:
    """Causally resample an OHLCV dataset (right-closed) and write to ``data/resampled/``.

    Args:
        repo_root: Resolved repository root path.
        rel_path: Source relative path under ``data/``.
        timeframe: Target rule such as ``M5``, ``M15``, ``M30``, ``H1``, ``H4``, ``D1``.

    Returns:
        Dictionary with output path, bar counts, and applied pandas rule.
    """
    rule_map = {"M5": "5min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D"}
    tf_upper = timeframe.strip().upper()
    require(tf_upper in rule_map, "unsupported resample timeframe", context={"timeframe": tf_upper})
    target = (repo_root / rel_path).resolve()
    require(target.is_relative_to(repo_root / "data"), "source path must be inside data/")
    require(target.is_file(), "source file does not exist")
    df = _load_any_bars(target)
    agg_cols = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg_cols["volume"] = "sum"
    resampled = (
        df.resample(rule_map[tf_upper], closed="left", label="left")
        .agg(agg_cols)  # type: ignore[arg-type]
        .dropna(subset=["close"])
    )
    out_dir = (repo_root / "data" / "resampled").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{target.stem}_{tf_upper}.csv"
    resampled.to_csv(out_file)
    return {
        "source_path": rel_path,
        "output_path": out_file.relative_to(repo_root).as_posix(),
        "timeframe": tf_upper,
        "source_bars": len(df),
        "output_bars": len(resampled),
    }


def _compute_feature_diagnostics(state: StudioState) -> dict[str, Any]:
    """Compute pairwise correlation matrix and multi-horizon IC decay on active candles.

    Args:
        state: Active studio state containing candles and feature store.

    Returns:
        Dictionary with ``features``, ``correlation_matrix``, ``horizons``, and ``ic_decay``.
    """
    candles = state.active_candles
    if len(candles) < 70:
        return {
            "features": [],
            "correlation_matrix": [],
            "horizons": [1, 5, 15, 30, 60],
            "ic_decay": [],
        }
    bundle = compute_indicator_bundle(candles)
    selected: dict[str, pd.Series] = {}
    for k in ("ema_fast", "ema_slow", "rsi14", "atr14", "macd"):
        vals = bundle.get(k)
        if vals and len(vals) == len(candles):
            selected[k] = pd.Series(vals, dtype=float)
    if state.feature_store is not None:
        custom = state.feature_store.compute_custom_indicators(candles)
        for k, vals in list(custom.items())[:6]:
            if len(vals) == len(candles):
                selected[k] = pd.Series(vals, dtype=float)
    frame = pd.DataFrame(selected).replace([math.inf, -math.inf], float("nan")).dropna()
    names = list(frame.columns)
    corr_df = frame.corr().fillna(0.0) if len(names) >= 2 else pd.DataFrame()
    corr_matrix = (
        [
            [round(float(corr_df.iat[i, j]), 3) for j in range(len(names))]  # type: ignore[arg-type]
            for i in range(len(names))
        ]
        if not corr_df.empty
        else []
    )
    close_s = pd.Series([float(c["close"]) for c in candles], dtype=float)
    horizons = [1, 5, 15, 30, 60]
    ic_decay: list[dict[str, Any]] = []
    for name in names:
        series = pd.Series(
            bundle[name]
            if name in bundle
            else state.feature_store.compute_custom_indicators(candles)[name]
            if state.feature_store is not None
            else [],
            dtype=float,
        )
        row_ics: list[float | None] = []
        for h in horizons:
            fwd = close_s.shift(-h) / close_s - 1.0
            valid = (
                pd.concat([series, fwd], axis=1)
                .replace([math.inf, -math.inf], float("nan"))
                .dropna()
            )
            if (
                len(valid) < 10
                or float(valid.iloc[:, 0].std()) == 0
                or float(valid.iloc[:, 1].std()) == 0
            ):
                row_ics.append(None)
            else:
                row_ics.append(round(float(valid.iloc[:, 0].corr(valid.iloc[:, 1])), 4))
        ic_decay.append({"feature": name, "values": row_ics})
    return {
        "features": names,
        "correlation_matrix": corr_matrix,
        "horizons": horizons,
        "ic_decay": ic_decay,
    }


def _handle_portfolio_evaluate(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute risk-parity weights and cross-margin health from a JSON request.

    Args:
        payload: Request JSON with ``profiles``, ``positions``, ``equity_usd``, etc.

    Returns:
        Dictionary containing ``weights`` and ``cross_margin`` report fields.
    """
    profiles = [
        StrategyVolatilityProfile(
            strategy_id=str(item["strategy_id"]),
            symbol=str(item["symbol"]),
            annualized_vol=float(item["annualized_vol"]),
            target_risk_budget=float(item.get("target_risk_budget", 1.0)),
            max_weight=float(item.get("max_weight", 1.0)),
        )
        for item in payload.get("profiles", [])
    ]
    positions = [
        PositionMarginSpec(
            symbol=str(item["symbol"]),
            notional_usd=float(item["notional_usd"]),
            initial_margin_rate=float(item["initial_margin_rate"]),
            maintenance_margin_rate=float(item["maintenance_margin_rate"]),
            daily_financing_rate=float(item.get("daily_financing_rate", 0.0)),
        )
        for item in payload.get("positions", [])
    ]
    weights = allocate_risk_parity(
        profiles,
        max_gross_leverage=float(payload.get("max_gross_leverage", 1.0)),
    )
    margin = evaluate_cross_margin(
        float(payload.get("equity_usd", 100_000.0)),
        positions,
        overnight_days=int(payload.get("overnight_days", 0)),
    )
    return {
        "weights": weights,
        "cross_margin": {
            "equity_usd": margin.equity_usd,
            "gross_notional_usd": margin.gross_notional_usd,
            "initial_margin_usd": margin.initial_margin_usd,
            "maintenance_margin_usd": margin.maintenance_margin_usd,
            "free_margin_usd": margin.free_margin_usd,
            "financing_cost_usd": margin.financing_cost_usd,
            "margin_ratio": None if math.isinf(margin.margin_ratio) else margin.margin_ratio,
            "liquidation_triggered": margin.liquidation_triggered,
        },
    }


def _handle_execution_schedule(payload: dict[str, Any]) -> dict[str, Any]:
    """Generate a TWAP, VWAP, or Iceberg execution slice schedule from JSON.

    Args:
        payload: Request JSON specifying ``algo``, ``total_qty``, and algorithm parameters.

    Returns:
        Dictionary containing the ordered child slices.
    """
    algo = str(payload.get("algo", "twap")).lower()
    total_qty = float(payload.get("total_qty", 10.0))
    start_ns = int(payload.get("start_ns", 0))
    interval_ns = int(payload.get("interval_ns", 60_000_000_000))
    if algo == "twap":
        slices = twap_schedule(
            total_qty,
            int(payload.get("slices", 4)),
            start_ns=start_ns,
            interval_ns=interval_ns,
        )
    elif algo == "vwap":
        profile = [float(x) for x in payload.get("volume_profile", [1.0, 2.0, 1.0])]
        slices = vwap_schedule(total_qty, profile, start_ns=start_ns, interval_ns=interval_ns)
    elif algo == "iceberg":
        slices = iceberg_schedule(
            total_qty,
            float(payload.get("display_qty", 2.0)),
            start_ns=start_ns,
            min_slice_qty=float(payload.get("min_slice_qty", 0.0)),
        )
    else:
        raise ValueError(f"unsupported execution algo {algo!r}; expected twap, vwap, or iceberg")
    return {
        "algo": algo,
        "total_qty": total_qty,
        "slices": [
            {
                "index": s.index,
                "release_time_ns": s.release_time_ns,
                "quantity": s.quantity,
                "display_quantity": s.display_quantity,
            }
            for s in slices
        ],
    }


def _handle_drift_assess(payload: dict[str, Any]) -> dict[str, Any]:
    """Run online drift and adaptive kill-switch evaluation from JSON inputs.

    Args:
        payload: Request JSON with ``baseline_returns``, ``live_returns``, and ``live_slippage``.

    Returns:
        Serialized :class:`DriftAssessment`.
    """
    baseline = [float(x) for x in payload.get("baseline_returns", [])]
    live_returns = [float(x) for x in payload.get("live_returns", [])]
    live_slippage = [float(x) for x in payload.get("live_slippage", [])]
    monitor = DriftMonitor(baseline_returns=baseline, window=max(5, len(live_returns)))
    for idx, ret in enumerate(live_returns):
        slip = live_slippage[idx] if idx < len(live_slippage) else None
        monitor.record(return_value=ret, slippage_value=slip)
    result = monitor.assess()
    return {
        "psi": result.psi,
        "slippage_zscore": result.slippage_zscore,
        "rolling_sharpe": result.rolling_sharpe,
        "size_multiplier": result.size_multiplier,
        "kill_switch_triggered": result.kill_switch_triggered,
        "reasons": list(result.reasons),
    }


def _handle_alert_dry_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Format a dry-run alert payload without making any outbound network request.

    Args:
        payload: Request JSON with ``title``, ``message``, ``severity``, and ``provider``.

    Returns:
        Dictionary with ``delivered`` and the formatted ``payload``.
    """
    provider = str(payload.get("provider", "generic")).lower()
    require(provider in {"generic", "slack", "telegram"}, "unsupported alert provider")
    severity = AlertSeverity(str(payload.get("severity", "info")).lower())
    dispatcher = WebhookAlertDispatcher(
        "https://dry-run.invalid/webhook",
        provider=provider,  # type: ignore[arg-type]
        telegram_chat_id="dry-run-chat" if provider == "telegram" else None,
        dry_run=True,
    )
    event = AlertEvent(
        title=str(payload.get("title", "QRL Studio Alert")),
        message=str(payload.get("message", "Dry-run notification")),
        severity=severity,
        source="qrl_studio",
    )
    delivered = dispatcher.send(event)
    return {"delivered": delivered, "dry_run": True, "payload": dispatcher.sent_payloads[0]}


def _reject_json_constant(value: str) -> Any:
    """Reject non-finite constants in incoming JSON.

    Args:
        value: Input value to parse, hash, or redact.

    Returns:
        No value. Non-finite JSON constants raise ValueError.
    """
    raise ValueError("non-finite JSON value")


def _safe_request_error(exc: Exception) -> str:
    """Return a request error without disclosing sensitive details.

    Args:
        exc: Exception raised while handling the request.

    Returns:
        Safe message suitable for the response.
    """
    message = str(exc)
    if not isinstance(exc, InvariantViolationError) or re.search(
        r"[/\\]|bearer|token|password|credential|secret|[\x00-\x1f]",
        message.replace("locked/report", "locked report"),
        re.IGNORECASE,
    ):
        return "request failed"
    return message[:200]


def _is_loopback_host(host: str) -> bool:
    """Recognize loopback addresses and the local host name.

    Args:
        host: Host name or IP address to validate.

    Returns:
        Whether the host resolves to a loopback address literal or localhost.
    """
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _parse_public_origin(origin: str | None) -> str | None:
    """Validate and normalize the configured public browser origin.

    Args:
        origin: Configured public browser origin.

    Returns:
        Normalized public origin, or None when unset.
    """
    if not origin:
        return None
    parsed = urlparse(origin)
    if (
        parsed.scheme not in {"https", "http"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Invalid Studio public origin")
    _ = parsed.port
    return f"{parsed.scheme}://{parsed.netloc.lower()}"


def make_studio_handler(state: StudioState) -> type[BaseHTTPRequestHandler]:
    """Create the HTTP request handler serving QRL Studio UI and JSON APIs.

    Args:
        state: Shared runtime state backing every route.

    Returns:
        Configured ``BaseHTTPRequestHandler`` subclass.
    """

    class StudioHandler(BaseHTTPRequestHandler):
        """HTTP handler for the unified QRL Studio localhost platform."""

        _paper_commit: Callable[[int], None] | None = None

        def setup(self) -> None:
            """Initialize the request handler with a bounded socket timeout."""
            super().setup()
            self.connection.settimeout(15)

        def _is_authorized(self) -> bool:
            """Check optional Bearer token authentication using constant-time comparison.

            Returns:
                ``True`` when auth is disabled or the supplied header matches.
            """
            if not state.bearer_token:
                return True
            expires_at = getattr(state, "token_expires_at", None)
            if expires_at is None or time.monotonic() >= expires_at:
                return False
            if len(self.headers.get_all("Authorization", [])) != 1:
                return False
            supplied = self.headers.get("Authorization", "")
            return hmac.compare_digest(supplied.encode(), f"Bearer {state.bearer_token}".encode())

        def _is_allowed_origin(self) -> bool:
            """Validate the request authority and any browser origin.

            Returns:
                Whether the request authority and browser origin are permitted.
            """
            hosts = self.headers.get_all("Host", [])
            origins = self.headers.get_all("Origin", [])
            if len(hosts) != 1 or len(origins) > 1:
                return False
            authority = hosts[0].lower()
            public = _parse_public_origin(getattr(state, "public_origin", None))
            try:
                parsed = urlparse(f"http://{authority}")
                port = parsed.port or 80
                valid_local = (
                    bool(parsed.hostname)
                    and _is_loopback_host(parsed.hostname or "")
                    and port == getattr(self.server, "server_port", None)
                    and parsed.username is None
                    and parsed.netloc == authority
                    and not (parsed.path or parsed.query or parsed.fragment)
                )
                valid_public = bool(public and authority == urlparse(public).netloc)
                if not (valid_local or valid_public):
                    return False
                if not origins:
                    return True
                expected = public if valid_public else f"http://{authority}"
                return origins[0].lower() == expected
            except ValueError:
                return False

        def _check_transport(self) -> bool:
            """Reject requests with an invalid authority or browser origin.

            Returns:
                Whether the request passed transport checks.
            """
            if (
                not self.path.startswith("/")
                or self.path.startswith("//")
                or not self._is_allowed_origin()
            ):
                self._send_json(403, {"error": "forbidden_origin"})
                return False
            return True

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            """Send an HTTP response with explicit status, MIME type, and content length.

            Args:
                status: HTTP status code.
                content_type: MIME content-type header.
                body: Encoded response bytes.
            """
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def _send_json(self, status: int, payload: Any) -> None:
            """Serialize ``payload`` as UTF-8 JSON and send it.

            Args:
                status: HTTP status code.
                payload: JSON-serializable response payload.
            """
            flatten_status = getattr(self, "_flatten_status", None)
            if status >= 400 and flatten_status is not None:
                payload = {**payload, **flatten_status, "flatten_deferred": True}
            commit = getattr(self, "_paper_commit", None)
            if commit is not None:
                self._paper_commit = None
                try:
                    commit(status)
                except Exception as exc:
                    raise RuntimeError(
                        "configured paper ledger commit failed; operator recovery required"
                    ) from exc
            self._send_bytes(status, _JSON_TYPE, json.dumps(payload).encode("utf-8"))

        def _read_json_body(self) -> dict[str, Any]:
            """Parse the HTTP request body as a JSON object.

            Returns:
                Decoded JSON dictionary (empty dict when body length is zero).
            """
            if hasattr(self, "_request_payload"):
                return self._request_payload
            if self.headers.get("Transfer-Encoding") is not None:
                raise ValueError("unsupported request framing")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
                raise ValueError("invalid request length")
            length = int(lengths[0])
            if length > _MAX_BODY_BYTES:
                raise OverflowError("request too large")
            if length == 0:
                return {}
            if self.headers.get_content_type() != "application/json":
                raise ValueError("JSON content type required")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete request")
            decoded = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
            if not isinstance(decoded, dict):
                raise InvariantViolationError("JSON request body must be an object")
            return decoded

        def do_GET(self) -> None:
            """Serve Studio HTML, health/metrics probes, and read-only API routes."""
            if not self._check_transport():
                return
            parsed = urlparse(self.path)
            route = parsed.path
            query = parse_qs(parsed.query)
            if route == "/":
                dist_index = (_STATIC_DIST_DIR / "index.html").resolve()
                if dist_index.is_relative_to(_STATIC_DIST_DIR) and dist_index.is_file():
                    self._send_bytes(200, _HTML_TYPE, dist_index.read_bytes())
                else:
                    self._send_json(
                        503, {"error": "Studio bundle is missing. Build the Studio frontend."}
                    )
                return
            if route.startswith("/assets/") or route.startswith("/static/"):
                rel_asset = (
                    route.removeprefix("/static/")
                    if route.startswith("/static/")
                    else route.removeprefix("/")
                )
                asset_path = (_STATIC_DIST_DIR / rel_asset).resolve()
                if asset_path.is_relative_to(_STATIC_DIST_DIR) and asset_path.is_file():
                    ctype = mimetypes.guess_type(str(asset_path))[0] or "application/octet-stream"
                    if asset_path.suffix == ".js":
                        ctype = "application/javascript; charset=utf-8"
                    elif asset_path.suffix == ".css":
                        ctype = "text/css; charset=utf-8"
                    self._send_bytes(200, ctype, asset_path.read_bytes())
                else:
                    self._send_json(404, {"error": "asset_not_found"})
                return
            if route == "/healthz":
                self._send_json(200, {"status": "ok"})
                return
            if route == "/readyz":
                ready = (
                    state.job_manager is not None
                    and getattr(state, "feature_store", None) is not None
                    and not state.copy_recovery_required
                )
                result = studio_service_readiness(
                    state.repo_root,
                    state.job_manager.list_jobs()
                    if state.job_manager is not None and ready
                    else (),
                )
                if not ready:
                    result["status"] = "unavailable"
                self._send_json(200 if ready else 503, result)
                return
            if route == "/api/actions/registry":
                from .admission import list_registered_actions

                try:
                    self._send_json(200, {"actions": list_registered_actions(state.repo_root)})
                except (OSError, ValueError, InvariantViolationError):
                    self._send_json(409, {"error": "Local admission registry is unavailable."})
                return
            if route == "/api/auth/status":
                self._send_json(
                    200,
                    {
                        "auth_required": bool(state.bearer_token),
                        "authenticated": self._is_authorized() if state.bearer_token else True,
                    },
                )
                return
            if not self._is_authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            if route == "/metrics":
                self._send_bytes(200, _PROM_TYPE, state.metrics_registry.render().encode("utf-8"))
                return
            try:
                if state.job_manager is None:
                    raise InvariantViolationError("studio job manager is not initialized")
                if route == "/api/assistant":
                    from .assistant_routes import assistant_get

                    with state.workspace_lock:
                        if (
                            self.headers.get("X-Studio-Workspace")
                            != state.account_registry.active_account_id
                        ):
                            self._send_json(
                                409, {"error": "Workspace changed. Reopen workspace tools."}
                            )
                            return
                        self._send_json(200, assistant_get(state, query))
                elif route == "/api/studio/recovery":
                    self._send_json(200, {"copy_recovery_required": state.copy_recovery_required})
                elif route == "/api/studio/instrument-capabilities":
                    symbol = query.get("symbol", [""])[0]
                    source = query.get("source", [""])[0]
                    session = state.paper_session
                    supported = _account_supports_paper_symbol(state, source, symbol)
                    demo_supported = bool(symbol) and supports_paper_instrument(source, symbol)
                    terms = paper_instrument_terms(
                        source, symbol, state.paper_tickets.quantity_step or 0.01
                    )
                    self._send_json(
                        200,
                        {
                            "paper_supported": supported and not state.copy_recovery_required,
                            "demo_supported": demo_supported and not state.copy_recovery_required,
                            "live_supported": False,
                            "point_value": terms.point_value
                            if session.risk_ledger is None
                            else session.risk_ledger.point_value,
                            "tick_size": get_binance_tick_size(symbol)
                            if source == "binance" and demo_supported
                            else terms.tick_size,
                            "quantity_step": terms.quantity_step
                            if session.risk_ledger is None
                            else state.paper_tickets.quantity_step,
                        },
                    )
                elif route == "/api/studio/chart-selection":
                    session = state.paper_session
                    feed = session.feed_identity
                    selection = None
                    if feed and (
                        session.chart_cache or session.open_position or session.pending_orders
                    ):
                        selection = {
                            "source": feed["actual_source"],
                            "symbol": feed["symbol"],
                            "timeframe": feed["timeframe"],
                            "file_path": feed.get("location") or None,
                            "limit": session.feed_bar_count
                            or max(20, session._last_replay_idx + 1),
                        }
                    self._send_json(
                        200,
                        {
                            "selection": selection,
                            "has_exposure": bool(session.open_position or session.pending_orders),
                        },
                    )
                elif route == "/api/overview":
                    self._send_json(200, _runtime_overview(state))
                elif route == "/api/stats/report.html":
                    src = query.get("source", ["paper"])[0].lower()
                    require(src in {"paper", "backtest"}, "unknown statistics source")
                    if src == "backtest" and state.last_backtest_result is None:
                        self._send_json(409, {"error": "No backtest result. Run a backtest first."})
                        return
                    if src == "backtest" and state.last_backtest_result is not None:
                        bt = state.last_backtest_result
                        stats_payload = build_trading_statistics(
                            bt["initial_equity"],
                            bt["equity_curve"],
                            bt["trades"],
                        )
                    else:
                        snap = state.paper_session.snapshot()
                        stats_payload = build_trading_statistics(
                            float(state.paper_session.initial_equity),
                            list(snap["equity_curve"]),
                            list(snap["trades"]),
                            account=snap,
                        )
                    html = render_printable_tearsheet_html(stats_payload)
                    self._send_bytes(200, _HTML_TYPE, html.encode("utf-8"))
                elif route == "/api/debug/state":
                    snap = state.paper_session.snapshot()
                    self._send_json(
                        200,
                        {
                            "active_candle_count": len(state.active_candles),
                            "cursor_idx": state.paper_session.cursor_idx,
                            "open_position": snap["open_position"],
                            "trade_count": len(snap["trades"]),
                            "job_count": len(state.job_manager.list_jobs()),
                            "control_plane": _control_snapshot(state),
                            "client_events": list(state.client_events[-50:]),
                        },
                    )
                elif route == "/api/files":
                    root_name = query.get("root", ["data"])[0]
                    self._send_json(200, _list_repo_files(state.repo_root, root_name))
                elif route == "/api/config":
                    name = query.get("name", ["default"])[0]
                    rel = _CONFIG_FILES.get(name)
                    if rel is None:
                        raise InvariantViolationError(f"unknown config name (name={name!r})")
                    cfg_path = (state.repo_root / rel).resolve()
                    require(cfg_path.is_relative_to(state.repo_root), "config path escapes root")
                    text = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
                    self._send_bytes(200, _TEXT_TYPE, text.encode("utf-8"))
                elif route == "/api/jobs":
                    self._send_json(200, {"jobs": state.job_manager.list_jobs()})
                elif route.startswith("/api/jobs/") and route.endswith("/diagnostics"):
                    job_id = (
                        route.removeprefix("/api/jobs/").removesuffix("/diagnostics").strip("/")
                    )
                    job = state.job_manager.get_job(job_id)
                    if job is None:
                        self._send_json(404, {"error": "job_not_found"})
                    else:
                        self._send_json(200, load_job_training_diagnostics(state.repo_root, job))
                elif route.startswith("/api/jobs/") and route.endswith("/metrics"):
                    job_id = route.removeprefix("/api/jobs/").removesuffix("/metrics").strip("/")
                    metrics_out = state.job_manager.parse_job_metrics(job_id)
                    if metrics_out is None:
                        self._send_json(404, {"error": "job_not_found"})
                    else:
                        self._send_json(200, metrics_out)
                elif route.startswith("/api/jobs/"):
                    job_id = route.removeprefix("/api/jobs/").strip("/")
                    job = state.job_manager.get_job(job_id)
                    if job is None:
                        self._send_json(404, {"error": "job_not_found"})
                    else:
                        self._send_json(200, job)
                elif route == "/api/copilot/status":
                    self._send_json(
                        200,
                        {
                            "promoted_checkpoint": state.promoted_checkpoint,
                            "model_runner": state.model_runner.status(),
                        },
                    )
                elif route == "/api/control/status":
                    self._send_json(200, _control_snapshot(state))
                elif route == "/api/traces":
                    self._send_json(200, {"spans": state.tracer.export_otlp()})
                elif route == "/api/runs":
                    self._send_json(200, {"runs": list_training_runs(state.repo_root)})
                elif route == "/api/runs/detail":
                    rel_path = query.get("path", [""])[0]
                    self._send_json(200, load_training_run_telemetry(state.repo_root, rel_path))
                elif route == "/api/runs/compare":
                    raw_paths = query.get("paths", [""])[0]
                    paths = [p.strip() for p in raw_paths.split(",") if p.strip()]
                    self._send_json(200, compare_training_runs(state.repo_root, paths))
                elif route == "/api/compute/resources":
                    self._send_json(200, detect_compute_resources(state.repo_root))
                elif route == "/api/config/schema":
                    self._send_json(200, load_training_config_schema(state.repo_root))
                elif route == "/api/symbols/search":
                    q = query.get("q", [""])[0]
                    symbols = search_studio_symbols(state.repo_root, q)
                    self._send_json(
                        200,
                        {
                            "symbols": [
                                {
                                    **s,
                                    "paper_supported": _account_supports_paper_symbol(
                                        state, str(s["source"]), str(s["ticker"])
                                    ),
                                    "demo_supported": supports_paper_instrument(
                                        str(s["source"]), str(s["ticker"])
                                    )
                                    and not state.copy_recovery_required,
                                }
                                for s in symbols
                            ]
                        },
                    )
                elif route == "/api/watchlist/quotes":
                    raw_symbols = query.get("symbols", [""])[0].strip()
                    selected: list[dict[str, Any]] | None = None
                    if raw_symbols:
                        wanted = list(
                            dict.fromkeys(
                                s.strip().upper() for s in raw_symbols.split(",") if s.strip()
                            )
                        )[:24]
                        all_syms = search_studio_symbols(state.repo_root, "")
                        by_ticker = {
                            str(s["ticker"]).upper(): s
                            for s in all_syms
                            if s.get("source") in {"yfinance", "binance", "demo"}
                        }
                        selected = [
                            by_ticker.get(
                                sym,
                                yahoo_symbol_candidate(sym)
                                or {
                                    "ticker": sym,
                                    "name": sym,
                                    "exchange": "CUSTOM",
                                    "market": "stocks",
                                    "source": "unavailable",
                                    "price_precision": 2,
                                },
                            )
                            for sym in wanted
                        ]
                    quotes = get_watchlist_quotes(
                        state.repo_root,
                        symbols=selected,
                        refresh_remote=query.get("refresh", ["0"])[0] == "1",
                    )
                    for quote in quotes:
                        quote["paper_supported"] = _account_supports_paper_symbol(
                            state, str(quote["source"]), str(quote["ticker"])
                        )
                    self._send_json(200, {"quotes": quotes})
                elif route == "/api/drawings":
                    if state.feature_store is None:
                        raise InvariantViolationError("feature store is not initialized")
                    sym = query.get("symbol", [state.active_symbol])[0]
                    self._send_json(200, state.feature_store.load_drawings(symbol=sym))
                elif route == "/api/scripts":
                    if state.feature_store is None:
                        raise InvariantViolationError("feature store is not initialized")
                    self._send_json(
                        200,
                        {
                            "templates": list(SCRIPT_TEMPLATES),
                            "saved": state.feature_store.list_scripts(),
                        },
                    )
                elif route == "/api/copy-trader/status":
                    if state.copy_trader is None:
                        from .copy_trader import read_copy_recovery_snapshot

                        store = require_present(state.feature_store, "feature store is required")
                        self._send_json(200, read_copy_recovery_snapshot(store))
                    else:
                        self._send_json(200, state.copy_trader.status())
                elif route == "/api/disk/summary":
                    self._send_json(200, get_linux_disk_summary(state.repo_root))
                elif route == "/api/disk/list":
                    rel_p = query.get("path", [""])[0]
                    scope = query.get("scope", ["workspace"])[0]
                    self._send_json(
                        200, list_disk_directory(state.repo_root, rel_p, root_scope=scope)
                    )
                elif route == "/api/disk/preview":
                    rel_p = query.get("path", [""])[0]
                    scope = query.get("scope", ["workspace"])[0]
                    self._send_json(
                        200, preview_disk_file(state.repo_root, rel_p, root_scope=scope)
                    )
                elif route == "/api/disk/download":
                    rel_p = query.get("path", [""])[0]
                    scope = query.get("scope", ["workspace"])[0]
                    fname, raw_bytes = read_workspace_download(
                        state.repo_root, rel_p, root_scope=scope
                    )
                    safe_fname = fname.replace('"', "").replace("\n", "").replace("\r", "")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", f'attachment; filename="{safe_fname}"')
                    self.send_header("Content-Length", str(len(raw_bytes)))
                    self.end_headers()
                    self.wfile.write(raw_bytes)
                elif route == "/api/governance/overview":
                    self._send_json(
                        200,
                        {
                            "runs": list_training_runs(state.repo_root),
                            "preflight": inspect_studio_preflight(state.repo_root),
                            "operations": inspect_operations_status(
                                state.repo_root, state.job_manager.list_jobs()
                            ),
                        },
                    )
                elif route == "/api/governance/preflight":
                    self._send_json(200, inspect_studio_preflight(state.repo_root))
                elif route == "/api/governance/study-workspace":
                    from .study_workspace import StudyWorkspace

                    self._send_json(200, {"revisions": StudyWorkspace(state.repo_root).list()})
                elif route == "/api/governance/studies":
                    self._send_json(
                        200,
                        list_studio_studies(
                            state.repo_root,
                            query=query.get("q", [""])[0],
                            module=query.get("module", [""])[0],
                            page=int(query.get("page", ["1"])[0]),
                            page_size=int(query.get("page_size", ["20"])[0]),
                        ),
                    )
                elif route == "/api/governance/datasets":
                    self._send_json(200, inspect_dataset_governance(state.repo_root))
                elif route == "/api/governance/risk":
                    self._send_json(200, inspect_risk_parity(state.repo_root))
                elif route == "/api/governance/operations":
                    self._send_json(
                        200,
                        inspect_operations_status(state.repo_root, state.job_manager.list_jobs()),
                    )
                elif route == "/api/governance/measurements":
                    self._send_json(
                        200,
                        inspect_measured_operations(state.repo_root, state.job_manager.list_jobs()),
                    )
                elif route == "/api/governance/run-detail":
                    rel_run = query.get("path", [""])[0]
                    self._send_json(200, inspect_run_governance(state.repo_root, rel_run))
                elif route == "/api/alerts/rules":
                    self._send_json(200, {"rules": state.alert_engine.list_rules()})
                elif route == "/api/alerts/notifications":
                    self._send_json(200, {"notifications": state.alert_engine.notifications()})
                elif route == "/api/news/calendar":
                    import hashlib

                    events = load_news_calendar(state.repo_root)
                    self._send_json(
                        200,
                        {
                            "events": [
                                {
                                    **e,
                                    "event_hash": hashlib.sha256(
                                        json.dumps(e, sort_keys=True).encode()
                                    ).hexdigest(),
                                }
                                for e in events
                            ]
                        },
                    )
                elif route == "/api/model-trader/status":
                    self._send_json(200, state.model_runner.status())
                elif route == "/api/journal":
                    if state.feature_store is None:
                        raise InvariantViolationError("feature store is not initialized")
                    self._send_json(200, {"entries": state.feature_store.list_journal_entries()})
                elif route == "/api/templates":
                    if state.feature_store is None:
                        raise InvariantViolationError("feature store is not initialized")
                    self._send_json(200, {"templates": state.feature_store.list_templates()})
                elif route == "/api/research/features":
                    if state.feature_store is None:
                        raise InvariantViolationError("feature store is not initialized")
                    features = state.feature_store.list_features()
                    promoted = [f["name"] for f in features if f.get("promoted_to_rl")]
                    self._send_json(
                        200,
                        {
                            "features": features,
                            "promoted_features": promoted,
                            "runs": state.feature_store.list_research_runs(limit=30),
                            "db_path": state.feature_store.db_path.relative_to(
                                state.repo_root
                            ).as_posix(),
                        },
                    )
                elif route == "/api/compute/slurm/inventory":
                    self._send_json(200, inspect_slurm_inventory())
                elif route == "/api/compute/slurm/jobs":
                    self._send_json(200, inspect_slurm_jobs())
                elif route == "/api/data/files":
                    listed = _list_repo_files(state.repo_root, "data", max_entries=300)
                    files = [
                        p
                        for p in listed["entries"]
                        if p.lower().endswith((".csv", ".parquet"))
                        and not p.lower().startswith("data/news/")
                    ]
                    self._send_json(200, {"files": files})
                elif route == "/api/features/diagnostics":
                    self._send_json(200, _compute_feature_diagnostics(state))
                elif route == "/api/catalog":
                    data_dir = query.get("dir", ["data"])[0]
                    entries = scan_data_catalog(state.repo_root, data_dir=data_dir)
                    self._send_json(200, {"entries": [e.to_dict() for e in entries]})
                elif route == "/api/strategy/presets":
                    self._send_json(200, {"presets": list_strategy_presets(state.repo_root)})
                elif route == "/api/live/brokers":
                    self._send_json(200, {"brokers": check_broker_env_readiness()})
                elif route == "/api/stream/status":
                    snapshot = {
                        "control_plane": _control_snapshot(state),
                        "jobs": state.job_manager.list_jobs(),
                    }
                    frame = format_sse_event("status", snapshot)
                    self._send_bytes(200, "text/event-stream; charset=utf-8", frame)
                elif route == "/api/market/depth":
                    from .market_feed import binance_depth_snapshot

                    require(query.get("source", [""])[0] == "binance", "depth source unavailable")
                    self._send_json(200, binance_depth_snapshot(query.get("symbol", [""])[0]))
                elif route == "/api/dom":
                    mid_raw = query.get("mid", [None])[0]
                    if mid_raw is not None:
                        mid = float(mid_raw)
                    elif state.active_candles:
                        idx = max(
                            0,
                            min(state.paper_session.cursor_idx, len(state.active_candles) - 1),
                        )
                        mid = float(state.active_candles[idx]["close"])
                    else:
                        mid = 21000.0
                    self._send_json(200, build_dom_ladder(mid))
                elif route == "/api/trade/account":
                    snap = state.paper_session.snapshot()
                    snap["paper_quantity_step"] = state.paper_tickets.quantity_step
                    self._send_json(200, snap)
                elif route == "/api/accounts":
                    self._send_json(200, state.account_registry.list_accounts())
                elif route == "/api/stats/performance":
                    src = query.get("source", ["paper"])[0].strip().lower()
                    paper_snap = state.paper_session.snapshot()
                    paper_trades = paper_snap["trades"]
                    require(src in {"paper", "backtest"}, "unknown statistics source")
                    if src == "backtest":
                        if state.last_backtest_result is None:
                            self._send_json(
                                409, {"error": "No backtest result. Run a backtest first."}
                            )
                            return
                        bt_init = float(state.last_backtest_result["initial_equity"])
                        bt_eq = state.last_backtest_result["equity_curve"]
                        bt_trades = state.last_backtest_result["trades"]
                        stats = build_trading_statistics(
                            bt_init,
                            bt_eq,
                            bt_trades,
                            account=paper_snap.get("account"),
                            journal_entries=(
                                state.feature_store.list_journal_entries(limit=50)
                                if state.feature_store is not None
                                else []
                            ),
                        )
                        stats["source_used"] = "backtest"
                    else:
                        stats = build_trading_statistics(
                            state.paper_session.initial_equity,
                            paper_snap["equity_curve"],
                            paper_trades,
                            account=paper_snap.get("account"),
                            journal_entries=(
                                state.feature_store.list_journal_entries(limit=50)
                                if state.feature_store is not None
                                else []
                            ),
                        )
                        stats["source_used"] = "paper"
                    stats["paper_trade_count"] = len(paper_trades)
                    self._send_json(200, stats)
                else:
                    self._send_json(404, {"error": "not_found"})
            except (InvariantViolationError, ValueError, KeyError, OSError) as exc:
                self._send_json(400, {"error": _safe_request_error(exc)})

        def do_POST(self) -> None:
            """Journal paper mutations before responding, including across server processes."""
            route = urlparse(self.path).path
            paper = route.startswith(
                ("/api/trade/", "/api/accounts", "/api/control/", "/api/copy-trader/")
            ) or route in {"/api/chart/load", "/api/chart/refresh", "/api/model-trader/step"}
            store = getattr(state, "paper_store", None)
            gate = getattr(state, "paper_control_store", None)
            if (
                not paper
                or gate is None
                or not self._check_transport()
                or not self._is_authorized()
            ):
                self._handle_post()
                return
            if state.copy_recovery_required and route != "/api/control/pause":
                if route == "/api/chart/load":
                    # The handler serves a read-only preview without changing paper state.
                    self._handle_post()
                    return
                self._send_json(
                    409,
                    {
                        "error": "Copy ledger requires operator recovery. Paper mutations are unavailable."
                    },
                )
                return
            pause_status = None
            self._flatten_status = None
            try:
                from contextlib import ExitStack

                with (
                    state.paper_tickets.lock,
                    gate.locked(state.control_plane),
                    ExitStack() as stack,
                ):
                    route = urlparse(self.path).path
                    if route == "/api/control/pause":
                        # Close the durable entry gate before accessing either ledger.
                        status = state.control_plane.pause()
                        gate.publish(state.control_plane)
                        pause_status = status
                    elif route == "/api/control/flatten":
                        gate.close_for_action(state.control_plane, "flatten")
                        self._flatten_status = state.control_plane.status_snapshot()
                    copy_commit = None
                    copy_trader = require_present(
                        state.copy_trader, "Studio copy manager is required"
                    )
                    copy_ready = True
                    try:
                        copy_trader._check_revision()
                    except InvariantViolationError:
                        if route != "/api/control/pause":
                            raise
                        copy_ready = False
                    if not copy_ready:
                        self._send_json(
                            200, {**(pause_status or {}), "pending_cancellation_deferred": True}
                        )
                        return
                    journal_ready = False
                    if store is not None:
                        stack.enter_context(exclusive_file_lock(store.lock_path, non_blocking=True))
                        try:
                            store.begin(**copy_trader.publication_identity())
                            journal_ready = True
                            stack.callback(store.end_scope)
                        except InvariantViolationError:
                            if route != "/api/control/pause":
                                raise
                            copy_ready = False
                    if not copy_ready:
                        self._send_json(
                            200, {**(pause_status or {}), "pending_cancellation_deferred": True}
                        )
                        return
                    self._skip_pause_cancellation = route == "/api/control/pause" and not copy_ready
                    self._pause_status = pause_status
                    stack.callback(
                        lambda: setattr(
                            state, "paper_session", state.account_registry.active_session()
                        )
                    )
                    if copy_ready:
                        copy_commit = stack.enter_context(state.paper_tickets._copy_transaction())
                    if not self._skip_pause_cancellation and (
                        _control_snapshot(state)["paused"] or _control_snapshot(state)["flattened"]
                    ):
                        for session in state.account_registry.sessions():
                            session.cancel_all_pending_orders()
                    paper_committed = False

                    def commit_paper(status: int) -> None:
                        """Commit the paper transaction only after a successful response.

                        Args:
                            status: HTTP response status for the paper transaction.
                        """
                        nonlocal paper_committed
                        if status >= 400:
                            if journal_ready and store is not None:
                                store.abort()
                            gate.restore_published(state.control_plane)
                            return
                        try:
                            if copy_commit is not None:
                                copy_commit()
                        except Exception:
                            if journal_ready and store is not None and store.active:
                                copy_trader._check_revision()
                                store.abort()
                            raise
                        if journal_ready and store is not None:
                            store.commit()
                        gate.publish(
                            state.control_plane,
                            allow_open=getattr(self, "_allow_control_open", False),
                            allow_flatten_complete=route == "/api/control/flatten",
                        )
                        paper_committed = True

                    self._paper_commit = commit_paper
                    try:
                        self._handle_post()
                    finally:
                        if not paper_committed:
                            gate.restore_published(state.control_plane)
            except (InvariantViolationError, OSError, ValueError, TypeError, RuntimeError) as exc:
                self._paper_commit = None
                if pause_status is not None:
                    self._send_json(200, {**pause_status, "pending_cancellation_deferred": True})
                else:
                    self._send_json(409, {"error": _safe_request_error(exc)})

        def _handle_post(self) -> None:
            """Handle authenticated Studio mutations and interactive compute endpoints."""
            if not self._check_transport():
                return
            if not self._is_authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            try:
                self._request_payload = self._read_json_body()
            except OverflowError:
                self._send_json(413, {"error": "request_too_large"})
                return
            except (ValueError, UnicodeError, OSError, InvariantViolationError):
                self._send_json(400, {"error": "invalid_request"})
                return
            route = urlparse(self.path).path
            try:
                if state.job_manager is None:
                    raise InvariantViolationError("studio job manager is not initialized")
                with state.tracer.span(f"studio:{route}"):
                    if route == "/api/assistant":
                        from .assistant_routes import assistant_post

                        payload = self._read_json_body()
                        with state.workspace_lock:
                            if (
                                self.headers.get("X-Studio-Workspace")
                                != state.account_registry.active_account_id
                            ):
                                self._send_json(
                                    409, {"error": "Workspace changed. Reopen workspace tools."}
                                )
                                return
                            self._send_json(200, assistant_post(state, payload))
                    elif route == "/api/trade/ticket":
                        payload = self._read_json_body()
                        with state.paper_tickets.lock:
                            control = _control_snapshot(state)
                            snap = state.paper_tickets.execute(
                                payload,
                                registry=state.account_registry,
                                symbol=state.active_symbol,
                                candles=state.active_candles,
                                copy=state.copy_trader,
                                entries_allowed=not (control["paused"] or control["flattened"]),
                            )
                        self._send_json(200, snap)
                    elif route in {
                        "/api/trade/manual",
                        "/api/trade/pending",
                        "/api/trade/pending/cancel",
                        "/api/trade/pending/cancel-all",
                        "/api/trade/pending/move",
                        "/api/trade/brackets",
                        "/api/trade/reverse",
                        "/api/trade/breakeven",
                        "/api/trade/partial-close",
                    }:
                        self._send_json(409, {"error": "Use a scoped paper ticket."})
                    elif route == "/api/control/pause":
                        with state.paper_tickets.lock:
                            status = (
                                getattr(self, "_pause_status", None) or state.control_plane.pause()
                            )
                            if not getattr(self, "_skip_pause_cancellation", False):
                                for session in state.account_registry.sessions():
                                    session.cancel_all_pending_orders()
                            self._send_json(200, status)
                    elif route == "/api/debug/client-events":
                        payload = self._read_json_body()
                        kind = payload.get("kind")
                        record: dict[str, Any] = {
                            "timestamp_utc": datetime.now(UTC).isoformat(),
                            "kind": kind
                            if kind in ("window_error", "unhandled_rejection")
                            else "error",
                            "message": "Client error",
                        }
                        state.client_events.append(record)
                        if len(state.client_events) > 100:
                            del state.client_events[:-100]
                        self._send_json(200, {"recorded": True, "count": len(state.client_events)})
                    elif route == "/api/control/resume":
                        with state.paper_tickets.lock:
                            status = state.control_plane.resume()
                            self._allow_control_open = True
                            self._send_json(200, status)
                    elif route == "/api/control/flatten":
                        with state.paper_tickets.lock:
                            sessions = state.account_registry.sessions()
                            require(
                                all(
                                    not s.open_position
                                    or s.instrument_symbol == state.active_symbol
                                    for s in sessions
                                ),
                                "close positions on other symbols before flattening",
                            )
                            require(
                                not any(s.open_position for s in sessions)
                                or bool(state.active_candles),
                                "current chart quote is required",
                            )
                            require(
                                all(
                                    not s.open_position
                                    or 0 <= s.cursor_idx < len(state.active_candles)
                                    for s in sessions
                                ),
                                "current chart quote is required",
                            )
                            for session in sessions:
                                if session.open_position:
                                    bar = state.active_candles[session.cursor_idx]
                                    quote_bar = session._replay_bar(bar)
                                    require(
                                        (
                                            session._last_replay_bar is None
                                            or session._last_replay_bar == quote_bar
                                        )
                                        and (
                                            session.feed_identity is None
                                            or session.feed_identity == state.active_feed_identity
                                        ),
                                        "current chart quote does not match the paper feed",
                                    )
                                    stamp, _, _, _, price = quote_bar
                                    require(
                                        math.isfinite(price) and price > 0 and stamp > 0,
                                        "current chart quote is required",
                                    )
                            status = state.control_plane.flatten()
                            for session in sessions:
                                session.cancel_all_pending_orders()
                                if session.open_position:
                                    idx = session.cursor_idx
                                    require(
                                        0 <= idx < len(state.active_candles),
                                        "current chart quote is required",
                                    )
                                    bar = state.active_candles[idx]
                                    previous = session.open_position.trade_id
                                    session.close_open_position(
                                        bar_idx=idx,
                                        exit_time=int(bar["time"]),
                                        exit_price=float(bar["close"]),
                                    )
                                    state.paper_tickets.mirror_position(
                                        session,
                                        state.copy_trader,
                                        symbol=state.active_symbol,
                                        request_id=f"flatten:{session.account_id}:{previous}",
                                        previous_trade_id=previous,
                                    )
                            state.paper_tickets.complete_flatten()
                            status["flatten_pending"] = False
                            self._send_json(200, status)
                    elif route.startswith("/api/jobs/") and route.endswith("/cancel"):
                        job_id = route.removeprefix("/api/jobs/").removesuffix("/cancel").strip("/")
                        canceled = state.job_manager.cancel_job(job_id)
                        self._send_json(200 if canceled else 404, {"canceled": canceled})
                    elif route == "/api/jobs":
                        payload = self._read_json_body()
                        kind = payload.get("kind")
                        if kind in {"train", "evaluate", "resume"}:
                            if not all(
                                key in payload
                                for key in ("study_id", "revision", "preview_id", "request_id")
                            ):
                                self._send_json(
                                    409, {"error": "Use a validated action with an approved scope."}
                                )
                                return
                            require(
                                set(payload)
                                == {"kind", "study_id", "revision", "preview_id", "request_id"},
                                "invalid registered job request",
                            )
                            job = state.job_manager.launch_registered(
                                {
                                    "action": kind,
                                    "study_id": payload["study_id"],
                                    "revision": payload["revision"],
                                },
                                preview_id=payload["preview_id"],
                                request_id=payload["request_id"],
                            )
                            self._send_json(202, job.to_dict(include_logs=True))
                            return
                        if kind in {"pytest", "mt5_history"}:
                            self._send_json(
                                409, {"error": "Use a validated action with an approved scope."}
                            )
                            return
                        require(not payload.get("args"), "unexpected job arguments")
                        job = state.job_manager.launch(
                            str(payload.get("kind", "")),
                            payload.get("args", ()),
                            request_id=payload.get("request_id"),
                        )
                        self._send_json(202, job.to_dict(include_logs=True))
                    elif route == "/api/reconcile/bars":
                        self._send_json(200, _handle_reconcile_bars(self._read_json_body()))
                    elif route == "/api/governance/datasets/coverage":
                        from .coverage import inspect_coverage, verified_coverage_fit
                        from .governance import _load_default_yaml

                        payload = self._read_json_body()
                        path = str(payload["path"])
                        metadata = inspect_dataset_governance(state.repo_root)
                        item = next(
                            (f for f in metadata["measured"]["files"] if f["path"] == path), None
                        )
                        item = require_present(item, "select a configured dataset")
                        from .admission import _registry

                        contracts = [
                            r
                            for r in _registry(state.repo_root).get("hpo_studies", [])
                            if r.get("data_path") == path
                        ]
                        contract = contracts[0] if len(contracts) == 1 else None
                        coverage = inspect_coverage(
                            state.repo_root,
                            path,
                            timeframe=item["timeframe"],
                            data=_load_default_yaml(state.repo_root)["data"],
                            fold_contract=contract,
                        )
                        coverage["fit_state"] = verified_coverage_fit(state.repo_root, path)
                        self._send_json(200, coverage)
                    elif route == "/api/train/plan":
                        from .training_plan import preview_training_plan

                        self._send_json(
                            200, preview_training_plan(state.repo_root, self._read_json_body())
                        )
                    elif route == "/api/results/replay":
                        from .historical_results import (
                            TradeReviews,
                            historical_decision,
                            trade_review_identity,
                        )

                        payload = self._read_json_body()
                        evidence = historical_decision(
                            state.repo_root,
                            str(payload["run"]),
                            str(payload["position_id"]),
                            replay_step=payload.get("replay_step", 0),
                        )
                        with state.workspace_lock:
                            account = state.account_registry.active_account_id
                            identity = trade_review_identity(account, evidence)
                            evidence["review"] = TradeReviews(state.repo_root).read(identity)
                            evidence["review_account"] = account
                        self._send_json(200, evidence)
                    elif route == "/api/results/calendar":
                        from .historical_results import historical_calendar

                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            historical_calendar(
                                state.repo_root,
                                str(payload["run"]),
                                str(payload.get("day", "")),
                                int(payload.get("offset", 0)),
                            ),
                        )
                    elif route == "/api/results/review":
                        from .historical_results import save_trade_review

                        payload = self._read_json_body()
                        with state.workspace_lock:
                            account = state.account_registry.active_account_id
                            require(payload.get("account") == account, "workspace changed")
                            review = save_trade_review(state.repo_root, account, payload)
                        self._send_json(201, review)
                    elif route == "/api/results/pairs":
                        from .ledger_results import compare_seed_pairs

                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            compare_seed_pairs(state.repo_root, payload["left"], payload["right"]),
                        )
                    elif route == "/api/results/ledger":
                        from .ledger_results import ledger_results

                        payload = self._read_json_body()
                        self._send_json(200, ledger_results(state.repo_root, str(payload["run"])))
                    elif route == "/api/results/export":
                        import base64

                        from .reproduction import build_reproduction, verify_reproduction

                        payload = self._read_json_body()
                        bundle = build_reproduction(state.repo_root, str(payload["run"]))
                        self._send_json(
                            200,
                            {
                                "archive_base64": base64.b64encode(bundle).decode(),
                                "verification": verify_reproduction(bundle),
                            },
                        )
                    elif route == "/api/hpo/development":
                        from .development_hpo import run_development_hpo

                        payload = self._read_json_body()
                        self._send_json(
                            200, run_development_hpo(state.repo_root, str(payload["study_id"]))
                        )
                    elif route == "/api/hpo/run":
                        self._send_json(200, _handle_hpo_run(self._read_json_body()))
                    elif route == "/api/portfolio/evaluate":
                        self._send_json(200, _handle_portfolio_evaluate(self._read_json_body()))
                    elif route == "/api/execution/schedule":
                        self._send_json(200, _handle_execution_schedule(self._read_json_body()))
                    elif route == "/api/drift/assess":
                        self._send_json(200, _handle_drift_assess(self._read_json_body()))
                    elif route == "/api/alerts/dry-run":
                        self._send_json(200, _handle_alert_dry_run(self._read_json_body()))
                    elif route == "/api/chart/restore":
                        require(
                            not self._read_json_body(), "saved chart parameters are server owned"
                        )
                        require(not state.copy_recovery_required, "paper recovery is required")
                        self._send_json(200, restore_paper_chart(state))
                    elif route == "/api/chart/preview" or (
                        route == "/api/chart/load" and state.copy_recovery_required
                    ):
                        payload = self._read_json_body()
                        source = str(payload.get("source", "demo"))
                        if state.copy_recovery_required:
                            require(
                                source in {"demo", "local_csv"},
                                "Only local chart previews are available during recovery",
                            )
                        if source == "local_csv":
                            require(bool(payload.get("file_path")), "local chart path is required")
                            chart_path = (state.repo_root / str(payload["file_path"])).resolve()
                            require(
                                chart_path.is_relative_to(state.repo_root / "data"),
                                "chart must be under data",
                            )
                        preview = load_studio_candles(
                            state.repo_root,
                            source=source,
                            symbol=str(payload.get("symbol", "US100.cash")),
                            timeframe=str(payload.get("timeframe", "M15")),
                            limit=int(payload.get("limit", 180)),
                            file_path=payload.get("file_path"),
                            end_date=payload.get("end_date"),
                        )
                        if state.copy_recovery_required:
                            preview["recovery_preview"] = True
                        self._send_json(200, preview)
                    elif route in {"/api/chart/load", "/api/chart/refresh"}:
                        payload = self._read_json_body()
                        if route == "/api/chart/refresh":
                            identity = require_present(
                                state.active_feed_identity or state.paper_session.feed_identity,
                                "paper feed is unavailable",
                            )
                            require(
                                (
                                    str(payload.get("source", "")).lower(),
                                    payload.get("symbol"),
                                    payload.get("timeframe"),
                                )
                                == (
                                    identity["actual_source"],
                                    identity["symbol"],
                                    identity["timeframe"],
                                ),
                                "paper feed changed",
                            )
                        require(
                            payload.get("account_id") is None
                            or payload["account_id"] == state.account_registry.active_account_id,
                            "active account changed",
                        )
                        if (
                            state.paper_session.risk_ledger is not None
                            and str(payload.get("source", "demo")).strip().lower() == "local_csv"
                        ):
                            require(bool(payload.get("file_path")), "local chart path is required")
                            local = (state.repo_root / str(payload["file_path"])).resolve()
                            require(
                                local.is_relative_to(state.repo_root / "data"),
                                "configured paper data must be under data",
                            )
                        require(
                            not payload.get("reset_session"),
                            "chart loading cannot reset an account",
                        )
                        chart_source = str(payload.get("source", "demo")).strip().lower()
                        feed = load_studio_candles(
                            state.repo_root,
                            source=chart_source,
                            symbol=str(payload.get("symbol", "US100.cash")),
                            timeframe=str(payload.get("timeframe", "M15")),
                            limit=int(payload.get("limit", 240)),
                            file_path=payload.get("file_path"),
                            closed_only=chart_source in {"yfinance", "binance"}
                            or bool(payload.get("closed_only", False)),
                        )
                        require(
                            not (
                                state.paper_session.open_position
                                or state.paper_session.pending_orders
                            )
                            or state.paper_session.instrument_symbol == feed["symbol"],
                            "close paper positions before changing symbol",
                        )
                        feed_identity = {
                            key: str(feed[key])
                            for key in ("actual_source", "symbol", "timeframe", "sha256")
                        }
                        feed_identity["location"] = (
                            str(
                                (state.repo_root / str(payload["file_path"]))
                                .resolve()
                                .relative_to(state.repo_root)
                            )
                            if feed["actual_source"] == "local_csv"
                            else ""
                        )
                        if state.paper_session.open_position or state.paper_session.pending_orders:

                            def mirror_step(previous: int | None, idx: int) -> None:
                                """Mirror the changed principal position at this verified feed step.

                                Args:
                                    previous: Principal trade identifier before the replay step.
                                    idx: Index of the selected closed chart bar.
                                """
                                state.paper_tickets.mirror_position(
                                    state.paper_session,
                                    state.copy_trader,
                                    symbol=str(feed["symbol"]),
                                    request_id=f"feed:{idx}",
                                    previous_trade_id=previous,
                                )

                            state.paper_session.advance_verified_feed(
                                feed["candles"], feed_identity, mirror_step
                            )
                        else:
                            if feed["candles"]:
                                state.paper_session.anchor_replay(
                                    feed["candles"], len(feed["candles"]) - 1
                                )
                            state.paper_session.bind_feed(feed_identity)
                        state.active_candles = list(feed["candles"])
                        state.active_symbol = str(feed["symbol"])
                        state.active_timeframe = str(feed["timeframe"])
                        state.active_feed_identity = feed_identity
                        state.demo_alert_stream.reset()
                        state.market_alert_stream.reset()
                        state.paper_session.feed_bar_count = len(feed["candles"])
                        state.paper_session.chart_cache = {
                            key: feed[key] for key in ("candles", "sha256", "price_unit")
                        }
                        if state.active_candles:
                            state.paper_session.last_price = float(
                                state.active_candles[-1]["close"]
                            )
                        feed["indicators"] = compute_indicator_bundle(state.active_candles)
                        feed["account_snapshot"] = state.paper_session.snapshot()
                        self._send_json(200, feed)
                    elif route == "/api/chart/demo-step":
                        payload = self._read_json_body()
                        require(not payload, "demo tick parameters are server owned")
                        self._send_json(200, state.demo_alert_stream.step(state))
                    elif route == "/api/chart/market-alerts":
                        payload = self._read_json_body()
                        require(not payload, "market observations are server owned")
                        result = state.market_alert_stream.poll(state)
                        market_identity = require_present(
                            state.active_feed_identity, "market feed identity unavailable"
                        )
                        result["news"] = state.alert_engine.evaluate_news(
                            load_news_calendar(state.repo_root),
                            symbol=market_identity["symbol"],
                            source="binance",
                            scope="live",
                            timeframe=market_identity["timeframe"],
                            stream_id=market_identity.get("location", ""),
                            as_of=datetime.now(UTC).isoformat(),
                            feed_identity={
                                **market_identity,
                                "bar_count": len(state.active_candles),
                                "simulation": state.market_alert_stream.bars,
                                "simulation_sha256": snapshot_digest(
                                    state.market_alert_stream.bars
                                ),
                            },
                        )
                        self._send_json(200, result)
                    elif route == "/api/alerts/rules":
                        payload = self._read_json_body()
                        if payload.get("scope") == "live" and payload.get("source") in {
                            "yfinance",
                            "binance",
                        }:
                            symbol = str(payload.get("symbol", "")).upper()
                            require(
                                bool(yahoo_symbol_candidate(symbol))
                                if payload["source"] == "yfinance"
                                else bool(re.fullmatch(r"[A-Z0-9]{4,20}", symbol)),
                                "invalid market alert symbol",
                            )
                            require(
                                payload.get("observation", "close") == "close"
                                and payload.get("timeframe", "M15")
                                in {"M1", "M5", "M15", "M30", "H1"},
                                "market alerts require a supported closed bar",
                            )
                            streams = {
                                (r["source"], r["symbol"], r["timeframe"])
                                for r in state.alert_engine.list_rules()
                                if r["active"]
                                and r["scope"] == "live"
                                and r["observation"] == "close"
                                and r["source"] in {"yfinance", "binance"}
                            }
                            streams.add(
                                (
                                    str(payload["source"]),
                                    str(payload["symbol"]).upper(),
                                    str(payload.get("timeframe", "M15")),
                                )
                            )
                            require(len(streams) <= 12, "too many market alert streams")
                        rule = state.alert_engine.create_rule(
                            symbol=str(payload.get("symbol", state.active_symbol)),
                            condition=str(payload.get("condition", "crosses_above")),
                            target_price=float(payload["target_price"]),
                            message=str(payload.get("message", "")),
                            once=bool(payload.get("once", True)),
                            source=str(payload.get("source", "demo")),
                            scope=str(payload.get("scope", "replay")),
                            observation=str(payload.get("observation", "close")),
                            timeframe=str(payload.get("timeframe", "M15")),
                            max_age_seconds=float(payload.get("max_age_seconds", 60)),
                            stream_id=str(payload.get("stream_id", "")),
                        )
                        self._send_json(201, rule)
                    elif route == "/api/alerts/market-poll":
                        from .alert_stream import poll_market_alerts

                        require(
                            not self._read_json_body(), "market alert parameters are server owned"
                        )
                        self._send_json(200, poll_market_alerts(state))
                    elif route == "/api/alerts/rules/delete":
                        payload = self._read_json_body()
                        deleted = state.alert_engine.delete_rule(str(payload.get("alert_id", "")))
                        self._send_json(200 if deleted else 404, {"deleted": deleted})
                    elif route == "/api/alerts/news/watch":
                        import hashlib

                        payload = self._read_json_body()
                        event = next(
                            (
                                e
                                for e in load_news_calendar(state.repo_root)
                                if hashlib.sha256(
                                    json.dumps(e, sort_keys=True).encode()
                                ).hexdigest()
                                == payload.get("event_hash")
                            ),
                            None,
                        )
                        event = require_present(event, "calendar event unavailable")
                        self._send_json(
                            201,
                            state.alert_engine.watch_news(
                                event,
                                symbol=str(payload["symbol"]),
                                source=str(payload["source"]),
                                scope=str(payload["scope"]),
                                timeframe=str(payload["timeframe"]),
                                stream_id=str(payload.get("stream_id", "")),
                            ),
                        )
                    elif route == "/api/alerts/news/evaluate":
                        payload = self._read_json_body()
                        from .alert_stream import closed_observation

                        require(
                            set(payload) == {"event_id"}, "only a server chart event ID is accepted"
                        )
                        if (
                            state.active_feed_identity
                            and state.active_feed_identity["actual_source"] == "demo"
                        ):
                            event = state.demo_alert_stream.news_observation(
                                state, str(payload["event_id"])
                            )
                        else:
                            event = closed_observation(state, str(payload["event_id"]))
                        notices = state.alert_engine.evaluate_news(
                            load_news_calendar(state.repo_root),
                            **{
                                k: event[k]
                                for k in (
                                    "symbol",
                                    "source",
                                    "scope",
                                    "timeframe",
                                    "as_of",
                                    "stream_id",
                                    "feed_identity",
                                )
                            },
                        )
                        self._send_json(200, {"notifications": notices})
                    elif route == "/api/alerts/rules/mute":
                        payload = self._read_json_body()
                        ok = state.alert_engine.mute_rule(
                            str(payload.get("alert_id", "")), bool(payload.get("muted", True))
                        )
                        self._send_json(200 if ok else 404, {"updated": ok})
                    elif route == "/api/alerts/notifications/hide":
                        payload = self._read_json_body()
                        ok = state.alert_engine.hide_notification(str(payload.get("id", "")))
                        self._send_json(200 if ok else 404, {"hidden": ok})
                    elif route == "/api/alerts/event-view":
                        from datetime import datetime as event_datetime

                        payload = self._read_json_body()
                        notice = require_present(
                            state.alert_engine.notification(str(payload["id"])),
                            "notification unavailable",
                        )
                        notice_identity = notice.get("feed_identity")
                        if not isinstance(notice_identity, dict):
                            raise InvariantViolationError(
                                "notification source identity was not recorded"
                            )
                        source = notice["source"]
                        require(
                            source in {"demo", "local_csv", "binance"},
                            "notification has no archived chart source",
                        )
                        require(
                            notice_identity.get("actual_source") == source
                            and str(notice_identity.get("symbol", "")).upper()
                            == str(notice["symbol"]).upper()
                            and notice_identity.get("timeframe") == notice["timeframe"],
                            "notification source identity differs",
                        )
                        notice_path = notice.get("stream_id") or None
                        if source == "local_csv":
                            require(bool(notice_path), "local notification source unavailable")
                            local = (state.repo_root / str(notice_path)).resolve()
                            require(
                                local.is_relative_to(state.repo_root / "data")
                                and local.is_file()
                                and local.stat().st_size <= 8 * 1024 * 1024,
                                "local notification source unavailable",
                            )
                        event_time = event_datetime.fromisoformat(
                            notice["event_time"].replace("Z", "+00:00")
                        ).timestamp()
                        if source == "binance":
                            require("simulation" in notice_identity, "market snapshot unavailable")
                            feed = {"candles": notice_identity["simulation"]}
                        else:
                            feed = load_studio_candles(
                                state.repo_root,
                                source=source,
                                symbol=notice_identity["symbol"],
                                timeframe=notice["timeframe"],
                                limit=int(notice_identity["bar_count"]),
                                file_path=notice_path,
                            )
                            require(
                                feed["sha256"] == notice_identity["sha256"],
                                "notification source identity changed",
                            )
                        if "simulation" in notice_identity:
                            require(
                                source in {"demo", "binance"}
                                and snapshot_digest(notice_identity["simulation"])
                                == notice_identity.get("simulation_sha256"),
                                "simulation snapshot differs",
                            )
                            feed["candles"] = notice_identity["simulation"]
                        seconds = {
                            "S1": 1,
                            "S5": 5,
                            "S15": 15,
                            "S30": 30,
                            "M1": 60,
                            "M5": 300,
                            "M15": 900,
                            "M30": 1800,
                            "H1": 3600,
                            "H4": 14400,
                            "D1": 86400,
                        }
                        duration = seconds.get(notice["timeframe"], 0)
                        require(
                            duration > 0
                            or all(b.get("close_time") is not None for b in feed["candles"]),
                            "notification timeframe unavailable",
                        )

                        def bar_close(bar: dict[str, Any]) -> int:
                            """Resolve the bar close timestamp using the feed duration.

                            Args:
                                bar: Current chart bar or normalized OHLC record.

                            Returns:
                                Close price for the selected chart bar.
                            """
                            return (
                                int(bar["close_time"])
                                if bar.get("close_time") is not None
                                else int(bar["time"]) + duration
                            )

                        bars = [b for b in feed["candles"] if bar_close(b) <= event_time]
                        if notice.get("observation") == "tick" and "simulation" in notice_identity:
                            bars = [b for b in feed["candles"] if int(b["time"]) <= event_time]
                        require(
                            bool(bars) and event_time <= bar_close(feed["candles"][-1]),
                            "notification event lies outside available chart history",
                        )
                        self._send_json(
                            200,
                            {
                                "notification": notice,
                                "candles": bars[-100:],
                                "resolution": "closed bars from current source",
                            },
                        )
                    elif route == "/api/alerts/evaluate":
                        payload = self._read_json_body()
                        from .alert_stream import closed_observation

                        require(
                            set(payload) == {"event_id"}, "only a server chart event ID is accepted"
                        )
                        event = closed_observation(state, str(payload["event_id"]))
                        triggered = state.alert_engine.evaluate_price(**event, observation="close")
                        self._send_json(200, {"triggered": triggered})
                    elif route == "/api/research/features/register":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        saved = state.feature_store.register_feature(
                            name=str(payload.get("name", "")),
                            expression=str(payload.get("expression", "")),
                            pane=str(payload.get("pane", "sub")),
                            description=str(payload.get("description", "")),
                            promoted_to_rl=bool(payload.get("promoted_to_rl", False)),
                        )
                        self._send_json(201, saved)
                    elif route == "/api/research/features/evaluate":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        if payload.get("study_id"):
                            from .feature_evidence import evaluate_registered_feature

                            audit = evaluate_registered_feature(
                                state.repo_root,
                                str(payload["study_id"]),
                                name=str(payload.get("name", "")),
                                expression=str(payload.get("expression", "")),
                                pane=str(payload.get("pane", "sub")),
                            )
                        else:
                            audit = evaluate_feature_research(
                                candles,
                                name=str(payload.get("name", "custom_feature")),
                                expression=str(payload.get("expression", "")),
                                pane=str(payload.get("pane", "sub")),
                            )
                        run_id = state.feature_store.record_research_run(
                            audit,
                            symbol=str(payload.get("symbol", state.active_symbol)),
                            timeframe=str(payload.get("timeframe", state.active_timeframe)),
                        )
                        audit["run_id"] = run_id
                        self._send_json(200, audit)
                    elif route == "/api/research/features/delete":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        deleted = state.feature_store.delete_feature(str(payload.get("name", "")))
                        self._send_json(200 if deleted else 404, {"deleted": deleted})
                    elif route == "/api/data/quality":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            _audit_ohlcv_quality(state.repo_root, str(payload.get("path", ""))),
                        )
                    elif route == "/api/data/resample":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            _resample_dataset_causal(
                                state.repo_root,
                                str(payload.get("path", "")),
                                str(payload.get("timeframe", "M15")),
                            ),
                        )
                    elif route == "/api/research/features/promote":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        res = state.feature_store.promote_feature(
                            name=str(payload.get("name", "")),
                            promoted=bool(payload.get("promoted", True)),
                            study_id=payload.get("study_id"),
                        )
                        self._send_json(200, res)
                    elif route == "/api/research/features/screen":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        ranked = screen_all_features(
                            candles,
                            state.feature_store,
                            symbol=str(payload.get("symbol", state.active_symbol)),
                            timeframe=str(payload.get("timeframe", state.active_timeframe)),
                        )
                        self._send_json(200, {"results": ranked})
                    elif route == "/api/research/sql":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            state.feature_store.query_readonly_sql(
                                str(payload.get("sql", "")),
                                limit=int(payload.get("limit", 100)),
                            ),
                        )
                    elif route == "/api/journal":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        linked = next(
                            (
                                t
                                for t in state.paper_session.trades
                                if t.decision_id and t.decision_id == payload.get("decision_id")
                            ),
                            None,
                        )
                        if payload.get("decision_id"):
                            require(
                                linked is not None and linked.trade_id == int(payload["trade_id"]),
                                "journal trade identity differs",
                            )
                        context = (
                            {
                                "decision_id": linked.decision_id,
                                "feed_identity": linked.feed_identity,
                                "entry_time": linked.entry_time,
                                "exit_time": linked.exit_time,
                                "resolution": "bars",
                            }
                            if linked
                            else None
                        )
                        entry = state.feature_store.save_journal_entry(
                            trade_id=int(payload.get("trade_id", 0)),
                            symbol=linked.feed_identity["symbol"]
                            if linked and linked.feed_identity
                            else str(payload.get("symbol", state.active_symbol)),
                            side=linked.side if linked else str(payload.get("side", "long")),
                            pnl_usd=linked.pnl_usd
                            if linked
                            else float(payload.get("pnl_usd", 0.0)),
                            tags=str(payload.get("tags", "")),
                            note=str(payload.get("note", "")),
                            context=context,
                        )
                        self._send_json(201, entry)
                    elif route == "/api/templates":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        saved = state.feature_store.save_template(
                            name=str(payload.get("name", "")),
                            payload=payload.get("payload", {}),
                        )
                        self._send_json(201, saved)
                    elif route == "/api/drawings":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        sym = str(payload.get("symbol", state.active_symbol))
                        raw_drawings = payload.get("drawings", [])
                        require(isinstance(raw_drawings, list), "drawings must be a list")
                        saved = state.feature_store.save_drawings(
                            symbol=sym,
                            drawings=raw_drawings,
                        )
                        self._send_json(200, saved)
                    elif route == "/api/scripts/save":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        saved = state.feature_store.save_script(
                            name=str(payload.get("name", "")),
                            code=str(payload.get("code", "")),
                        )
                        self._send_json(201, saved)
                    elif route == "/api/scripts/delete":
                        if state.feature_store is None:
                            raise InvariantViolationError("feature store is not initialized")
                        payload = self._read_json_body()
                        deleted = state.feature_store.delete_script(str(payload.get("name", "")))
                        self._send_json(200 if deleted else 404, {"deleted": deleted})
                    elif route == "/api/scripts/run":
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        result = run_qrl_script(
                            candles,
                            str(payload.get("code", "")),
                            initial_equity=float(payload.get("initial_equity", 100_000.0)),
                        )
                        state.last_backtest_result = {
                            "initial_equity": float(payload.get("initial_equity", 100_000.0)),
                            "equity_curve": list(result.get("equity_curve", [])),
                            "trades": list(result.get("trades", [])),
                        }
                        self._send_json(200, result)
                    elif route == "/api/copy-trader/accounts":
                        if state.copy_trader is None:
                            raise InvariantViolationError("copy trader is not initialized")
                        payload = self._read_json_body()
                        self._send_json(201, state.copy_trader.upsert_account(payload))
                    elif route == "/api/copy-trader/accounts/delete":
                        if state.copy_trader is None:
                            raise InvariantViolationError("copy trader is not initialized")
                        payload = self._read_json_body()
                        deleted = state.copy_trader.delete_account(
                            str(payload.get("account_id", ""))
                        )
                        self._send_json(200 if deleted else 404, {"deleted": deleted})
                    elif route == "/api/copy-trader/fanout":
                        principal_copy = require_present(
                            state.copy_trader, "copy trader is not initialized"
                        )
                        payload = self._read_json_body()
                        with state.paper_tickets.lock:
                            control = _control_snapshot(state)
                            receipt = state.paper_tickets.copy_principal(
                                payload,
                                registry=state.account_registry,
                                symbol=state.active_symbol,
                                copy=principal_copy,
                                entries_allowed=not (control["paused"] or control["flattened"]),
                            )
                        self._send_json(200, receipt)
                    elif route == "/api/copy-trader/settings":
                        if state.copy_trader is None:
                            raise InvariantViolationError("copy trader is not initialized")
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            state.copy_trader.set_auto_mirror(
                                bool(payload.get("auto_mirror_enabled", False))
                            ),
                        )
                    elif route == "/api/copy-trader/group-preset":
                        if state.copy_trader is None:
                            raise InvariantViolationError("copy trader is not initialized")
                        payload = self._read_json_body()
                        self._send_json(
                            201,
                            state.copy_trader.apply_group_preset(str(payload.get("preset_id", ""))),
                        )
                    elif route == "/api/copy-trader/flatten":
                        if state.copy_trader is None:
                            raise InvariantViolationError("copy trader is not initialized")
                        with state.paper_tickets.lock:
                            idx = max(
                                0,
                                min(state.paper_session.cursor_idx, len(state.active_candles) - 1),
                            )
                            flatten_price = (
                                state.active_candles[idx]["close"] if state.active_candles else None
                            )
                            self._send_json(
                                200,
                                state.copy_trader.flatten_all(
                                    price=flatten_price, symbol=state.active_symbol
                                ),
                            )
                    elif route == "/api/disk/mkdir":
                        payload = self._read_json_body()
                        self._send_json(
                            201,
                            create_workspace_folder(
                                state.repo_root,
                                str(payload.get("rel_path", "")),
                            ),
                        )
                    elif route == "/api/disk/write":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            write_workspace_file(
                                state.repo_root,
                                str(payload.get("rel_path", "")),
                                str(payload.get("content", "")),
                            ),
                        )
                    elif route == "/api/disk/upload":
                        payload = self._read_json_body()
                        self._send_json(
                            201,
                            upload_workspace_file(
                                state.repo_root,
                                str(payload.get("dest_dir", "")),
                                str(payload.get("filename", "")),
                                str(payload.get("content_base64", "")),
                            ),
                        )
                    elif route == "/api/disk/delete":
                        payload = self._read_json_body()
                        raw_paths = payload.get("paths", [])
                        require(isinstance(raw_paths, list), "paths must be a list")
                        self._send_json(
                            200,
                            delete_workspace_paths(
                                state.repo_root,
                                [str(p) for p in raw_paths],
                            ),
                        )
                    elif route == "/api/disk/rename":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            rename_workspace_path(
                                state.repo_root,
                                str(payload.get("rel_path", "")),
                                str(payload.get("new_name", "")),
                            ),
                        )
                    elif route == "/api/governance/study-workspace":
                        from .study_workspace import StudyWorkspace

                        payload = self._read_json_body()
                        saved = StudyWorkspace(state.repo_root).save(
                            study_id=str(payload["study_id"]),
                            design=payload["design"],
                            stage=str(payload["stage"]),
                            parent=payload.get("parent"),
                        )
                        self._send_json(201, saved)
                    elif route == "/api/governance/studies/dry-run":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            preview_study_dry_run(
                                state.repo_root, str(payload.get("study_id", ""))
                            ),
                        )
                    elif route == "/api/governance/config":
                        payload = self._read_json_body()
                        raw_ov = payload.get("overrides", [])
                        overrides = raw_ov if isinstance(raw_ov, list) else []
                        self._send_json(
                            200,
                            inspect_resolved_config(
                                state.repo_root, overrides=[str(x) for x in overrides]
                            ),
                        )
                    elif route == "/api/governance/checkpoint-verify":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            verify_checkpoint_eligibility(
                                state.repo_root,
                                str(payload.get("run_path", "")),
                                str(payload.get("checkpoint_rel", "")),
                            ),
                        )
                    elif route == "/api/governance/compare":
                        payload = self._read_json_body()
                        raw_paths = payload.get("run_paths", [])
                        paths = raw_paths if isinstance(raw_paths, list) else []
                        self._send_json(
                            200,
                            compare_studio_runs(state.repo_root, [str(x) for x in paths]),
                        )
                    elif route == "/api/governance/preview-action":
                        payload = self._read_json_body()
                        self._send_json(200, build_action_preview(state.repo_root, payload))
                    elif route == "/api/data/download-local":
                        payload = self._read_json_body()
                        archived = save_candles_to_local_archive(
                            state.repo_root,
                            source=str(payload.get("source", "demo")),
                            symbol=str(payload.get("symbol", state.active_symbol)),
                            timeframe=str(payload.get("timeframe", state.active_timeframe)),
                            limit=int(payload.get("limit", 500)),
                        )
                        self._send_json(201, archived)
                    elif route == "/api/model-trader/attach":
                        payload = self._read_json_body()
                        status = state.model_runner.attach(
                            repo_root=state.repo_root,
                            mode=str(payload.get("mode", "signal_only")),
                            source=str(payload.get("source", "auto_strategy")),
                            strategy_name=str(payload.get("strategy_name", "ema_fvg")),
                            checkpoint_path=payload.get("checkpoint_path"),
                            symbol=str(payload.get("symbol", state.active_symbol)),
                            risk_per_trade_pct=float(payload.get("risk_per_trade_pct", 0.01)),
                            rr_ratio=float(payload.get("rr_ratio", 2.0)),
                        )
                        self._send_json(200, status)
                    elif route == "/api/model-trader/detach":
                        self._send_json(200, state.model_runner.detach())
                    elif route == "/api/model-trader/step":
                        payload = self._read_json_body()
                        bar_idx = int(payload.get("bar_idx", state.paper_session.cursor_idx))

                        def execute_model_ticket(order: dict[str, Any]) -> Any:
                            """Submit the model order through the bounded paper ticket service.

                            Args:
                                order: Validated model order to submit to the paper service.

                            Returns:
                                Outcome of the bounded paper ticket submission.
                            """
                            from decimal import ROUND_DOWN, Decimal

                            require(
                                state.model_runner.symbol == state.active_symbol,
                                "model symbol changed",
                            )
                            step = state.paper_tickets.quantity_step
                            require(
                                step is not None and step > 0, "paper quantity step is unavailable"
                            )
                            qty = (
                                Decimal(str(order["qty"])) / Decimal(str(step))
                            ).to_integral_value(rounding=ROUND_DOWN) * Decimal(str(step))
                            control = _control_snapshot(state)
                            ticket = {
                                **order,
                                "qty": float(qty),
                                "action": "open",
                                "account_id": state.paper_session.account_id,
                                "symbol": state.active_symbol,
                                "quote_price": order["entry_price"],
                                "request_id": f"model:{state.paper_session.execution_namespace}:{bar_idx}",
                            }
                            return state.paper_tickets.execute(
                                ticket,
                                registry=state.account_registry,
                                symbol=state.active_symbol,
                                candles=state.active_candles,
                                copy=state.copy_trader,
                                entries_allowed=not (control["paused"] or control["flattened"]),
                            )

                        self._send_json(
                            200,
                            state.model_runner.step_bar(
                                candles=state.active_candles,
                                bar_idx=bar_idx,
                                paper_session=state.paper_session,
                                control_plane=state.control_plane,
                                paper_executor=execute_model_ticket,
                            ),
                        )
                    elif route == "/api/trade/tick":
                        self._send_json(
                            409,
                            {
                                "error": "Client ticks cannot execute paper orders. Use server replay bars."
                            },
                        )
                    elif route == "/api/trade/account/configure":
                        payload = self._read_json_body()
                        eq_raw = payload.get("initial_equity")
                        dll_raw = payload.get("daily_loss_limit_usd")
                        mll_raw = payload.get("trailing_max_dd_usd")
                        tgt_raw = payload.get("profit_target_usd")
                        lock_tgt_raw = payload.get("lock_on_profit_target")
                        snap = state.paper_session.configure_account(
                            account_name=(
                                str(payload["account_name"])
                                if payload.get("account_name") is not None
                                else None
                            ),
                            account_preset=(
                                str(payload["account_preset"])
                                if payload.get("account_preset") is not None
                                else None
                            ),
                            initial_equity=None if eq_raw is None else float(eq_raw),
                            daily_loss_limit_usd=None if dll_raw is None else float(dll_raw),
                            trailing_max_dd_usd=None if mll_raw is None else float(mll_raw),
                            profit_target_usd=None if tgt_raw is None else float(tgt_raw),
                            lock_on_profit_target=(
                                None if lock_tgt_raw is None else bool(lock_tgt_raw)
                            ),
                            reset_session=bool(payload.get("reset_session", False)),
                        )
                        self._send_json(200, snap)
                    elif route == "/api/accounts":
                        payload = self._read_json_body()
                        self._send_json(201, state.account_registry.create_account(payload))
                    elif route == "/api/accounts/switch":
                        payload = self._read_json_body()
                        with state.workspace_lock, state.paper_tickets.lock:
                            target = state.account_registry.session(
                                str(payload.get("account_id", ""))
                            )
                            if state.active_candles and not (
                                target.open_position or target.pending_orders
                            ):
                                target.anchor_replay(
                                    state.active_candles, len(state.active_candles) - 1
                                )
                                target.bind_feed(state.active_feed_identity)
                            res = state.account_registry.switch_account(
                                str(payload.get("account_id", ""))
                            )
                            state.paper_session = state.account_registry.active_session()
                            if state.active_candles:
                                if not (
                                    state.paper_session.open_position
                                    or state.paper_session.pending_orders
                                ):
                                    state.paper_session.last_price = float(
                                        state.active_candles[-1]["close"]
                                    )
                                res["snapshot"] = state.paper_session.snapshot()
                        self._send_json(200, res)
                    elif route == "/api/accounts/update":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            state.account_registry.update_account(
                                str(payload.get("account_id", "")),
                                payload,
                            ),
                        )
                    elif route == "/api/accounts/delete":
                        payload = self._read_json_body()
                        with state.workspace_lock, state.paper_tickets.lock:
                            listed = state.account_registry.delete_account(
                                str(payload.get("account_id", ""))
                            )
                            state.paper_session = state.account_registry.active_session()
                        self._send_json(200, listed)
                    elif route == "/api/trade/account/risk-rules":
                        payload = self._read_json_body()
                        snap = state.paper_session.configure_risk_rules(
                            max_position_size=(
                                None
                                if payload.get("max_position_size") is None
                                else float(payload["max_position_size"])
                            ),
                            blocked_symbols=payload.get("blocked_symbols"),
                            dll_action=payload.get("dll_action"),
                            allowed_hours_utc=payload.get("allowed_hours_utc"),
                            timed_lockout_minutes=(
                                None
                                if payload.get("timed_lockout_minutes") is None
                                else int(payload["timed_lockout_minutes"])
                            ),
                            daily_loss_limit_usd=(
                                None
                                if payload.get("daily_loss_limit_usd") is None
                                else float(payload["daily_loss_limit_usd"])
                            ),
                            profit_target_usd=(
                                None
                                if payload.get("profit_target_usd") is None
                                else float(payload["profit_target_usd"])
                            ),
                            lock_on_profit_target=(
                                None
                                if payload.get("lock_on_profit_target") is None
                                else bool(payload["lock_on_profit_target"])
                            ),
                        )
                        self._send_json(200, snap)
                    elif route == "/api/trade/account/lockout":
                        payload = self._read_json_body()
                        snap = state.paper_session.set_lockout(
                            bool(payload.get("locked", True)),
                            reason=str(payload.get("reason", "manual_lockout")),
                        )
                        self._send_json(200, snap)
                    elif route == "/api/trade/cost-model":
                        payload = self._read_json_body()
                        self._send_json(
                            200,
                            state.paper_session.set_cost_model(
                                commission_per_unit=float(payload.get("commission_per_unit", 0.0)),
                                spread_points=float(payload.get("spread_points", 0.0)),
                                slippage_points=float(payload.get("slippage_points", 0.0)),
                            ),
                        )
                    elif route == "/api/trade/size-calc":
                        payload = self._read_json_body()
                        if "mode" in payload:
                            session = state.paper_session
                            identity = require_present(
                                session.feed_identity, "enable paper trading before sizing"
                            )
                            require(
                                (
                                    str(payload.get("source", "")).lower(),
                                    str(payload.get("symbol", "")),
                                )
                                == (identity["actual_source"], identity["symbol"]),
                                "paper sizing requires the active execution instrument",
                            )
                            snapshot = session.snapshot()["account"]
                            terms = paper_instrument_terms(
                                str(payload.get("source", "")),
                                str(payload.get("symbol", "")),
                                state.paper_tickets.quantity_step or 0.01,
                            )
                            require(
                                state.paper_tickets.quantity_step is not None,
                                "paper quantity step is unavailable",
                            )
                            self._send_json(
                                200,
                                compute_paper_position_size(
                                    mode=str(payload["mode"]),
                                    amount=float(payload["amount"]),
                                    equity=float(snapshot["equity"]),
                                    entry_price=float(payload["entry_price"]),
                                    stop_price=float(payload["stop_price"]),
                                    point_value=terms.point_value
                                    if session.risk_ledger is None
                                    else session.risk_ledger.point_value,
                                    quantity_step=terms.quantity_step
                                    if session.risk_ledger is None
                                    else float(state.paper_tickets.quantity_step or 0),
                                    max_quantity=session.max_position_size,
                                ),
                            )
                            return
                        self._send_json(
                            200,
                            compute_position_size(
                                equity=float(payload.get("equity", state.paper_session.balance)),
                                risk_pct=float(payload.get("risk_pct", 1.0)),
                                entry_price=float(payload["entry_price"]),
                                stop_price=float(payload["stop_price"]),
                                point_value=float(payload.get("point_value", 1.0)),
                            ),
                        )
                    elif route == "/api/backtest/monte-carlo":
                        payload = self._read_json_body()
                        trades = payload.get("trades") or state.paper_session.snapshot()["trades"]
                        init_eq = float(
                            payload.get("initial_equity", state.paper_session.initial_equity)
                        )
                        self._send_json(
                            200,
                            run_monte_carlo_simulation(
                                init_eq,
                                trades,
                                iterations=int(payload.get("iterations", 200)),
                                seed=int(payload.get("seed", 42)),
                            ),
                        )
                    elif route == "/api/backtest/sweep":
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        self._send_json(
                            200,
                            run_parameter_grid_sweep(
                                candles,
                                strategy=str(payload.get("strategy", "ema_fvg")),
                                risk_pcts=payload.get("risk_pcts", (0.005, 0.01, 0.02)),
                                rr_ratios=payload.get("rr_ratios", (1.5, 2.0, 3.0)),
                                initial_equity=float(payload.get("initial_equity", 100_000.0)),
                            ),
                        )
                    elif route == "/api/strategy/backtest":
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        spec = _parse_strategy_spec(payload)
                        extra_inds = (
                            state.feature_store.compute_custom_indicators(candles)
                            if state.feature_store is not None
                            else None
                        )
                        result = evaluate_custom_strategy(
                            candles,
                            spec,
                            extra_indicators=extra_inds,
                        )
                        result["tearsheet"] = build_backtest_tearsheet(
                            spec.initial_equity,
                            result["equity_curve"],
                            result["trades"],
                        )
                        state.last_backtest_result = {
                            "initial_equity": spec.initial_equity,
                            "equity_curve": list(result["equity_curve"]),
                            "trades": list(result["trades"]),
                        }
                        self._send_json(200, result)
                    elif route == "/api/strategy/baseline":
                        payload = self._read_json_body()
                        seed = payload.get("seed")
                        require(type(seed) is int, "a random baseline seed is required")
                        spec = _parse_strategy_spec(payload["spec"])
                        candles = payload.get("candles") or state.active_candles
                        require(5 <= len(candles) <= 2000, "bounded chart data is required")
                        rule = evaluate_custom_strategy(candles, spec)
                        random = evaluate_custom_strategy(
                            candles, spec, signal_mode="random_sanity", seed=seed
                        )
                        self._send_json(
                            200,
                            {
                                "status": "chart_diagnostic",
                                "source": state.active_feed_identity,
                                "rule": {
                                    "kind": rule["baseline_kind"],
                                    "valuation": rule["valuation"],
                                    "sha256": rule["strategy_sha256"],
                                },
                                "random": {
                                    "kind": random["baseline_kind"],
                                    "seed": seed,
                                    "valuation": random["valuation"],
                                    "sha256": random["strategy_sha256"],
                                },
                                "trained_policy": "Use a separately admitted and verified run",
                            },
                        )
                    elif route == "/api/strategy/sweep":
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        spec = _parse_strategy_spec(payload.get("spec") or payload)
                        extra_inds = (
                            state.feature_store.compute_custom_indicators(candles)
                            if state.feature_store is not None
                            else None
                        )
                        sweep_out = sweep_custom_strategy(
                            candles,
                            spec,
                            x_param=str(payload.get("x_param", "risk_per_trade_pct")),
                            x_values=[
                                float(v) for v in payload.get("x_values", (0.005, 0.01, 0.02))
                            ],
                            y_param=str(payload.get("y_param", "rr_ratio")),
                            y_values=[float(v) for v in payload.get("y_values", (1.5, 2.0, 3.0))],
                            extra_indicators=extra_inds,
                        )
                        self._send_json(200, sweep_out)
                    elif route == "/api/strategy/walk-forward":
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        spec = _parse_strategy_spec(payload.get("spec") or payload)
                        extra_inds = (
                            state.feature_store.compute_custom_indicators(candles)
                            if state.feature_store is not None
                            else None
                        )
                        wf_out = walk_forward_custom_strategy(
                            candles,
                            spec,
                            is_fraction=float(payload.get("is_fraction", 0.7)),
                            extra_indicators=extra_inds,
                        )
                        self._send_json(200, wf_out)
                    elif route == "/api/strategy/presets/delete":
                        payload = self._read_json_body()
                        deleted = delete_strategy_preset(
                            state.repo_root, str(payload.get("name", ""))
                        )
                        self._send_json(200 if deleted else 404, {"deleted": deleted})
                    elif route == "/api/strategy/presets":
                        payload = self._read_json_body()
                        saved = save_strategy_preset(
                            state.repo_root,
                            str(payload.get("name", "")),
                            payload.get("spec", {}),
                        )
                        self._send_json(201, saved)
                    elif route == "/api/features/inspect":
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        self._send_json(200, inspect_candle_features(candles))
                    elif route == "/api/reconcile/files":
                        payload = self._read_json_body()
                        p_rel = str(payload.get("primary_path", "")).strip()
                        r_rel = str(payload.get("reference_path", "")).strip()
                        p_path = (state.repo_root / p_rel).resolve()
                        r_path = (state.repo_root / r_rel).resolve()
                        require(
                            p_path.is_relative_to(state.repo_root) and p_path.is_file(),
                            "invalid primary_path",
                        )
                        require(
                            r_path.is_relative_to(state.repo_root) and r_path.is_file(),
                            "invalid reference_path",
                        )
                        report = reconcile_bar_frames(
                            load_bars(p_path),
                            load_bars(r_path),
                            primary_source=p_rel,
                            reference_source=r_rel,
                        )
                        self._send_json(200, report.to_dict())
                    elif route == "/api/dom/sweep":
                        payload = self._read_json_body()
                        mid = float(payload.get("mid_price", 21000.0))
                        if "mid_price" not in payload and state.active_candles:
                            idx = max(
                                0,
                                min(state.paper_session.cursor_idx, len(state.active_candles) - 1),
                            )
                            mid = float(state.active_candles[idx]["close"])
                        res = sweep_dom_order(
                            mid,
                            is_buy=bool(payload.get("is_buy", True)),
                            qty=float(payload.get("qty", 5.0)),
                            tick_size=float(payload.get("tick_size", 0.25)),
                            levels=int(payload.get("levels", 8)),
                        )
                        self._send_json(200, res)
                    elif route == "/api/compute/slurm/script":
                        payload = self._read_json_body()
                        script = render_slurm_batch_script(
                            job_name=str(payload.get("job_name", "qrl-train")),
                            partition=str(payload.get("partition", "gpu-h200-141g-short")),
                            gpus=int(payload.get("gpus", 1)),
                            cpus=int(payload.get("cpus", 8)),
                            mem_gb=int(payload.get("mem_gb", 32)),
                            time_limit=str(payload.get("time_limit", "04:00:00")),
                            command=str(payload.get("command", "qrl-study validate")),
                        )
                        self._send_json(200, {"script": script})
                    elif route == "/api/backtest/run":
                        payload = self._read_json_body()
                        candles = payload.get("candles") or state.active_candles
                        init_eq = float(payload.get("initial_equity", 100_000.0))
                        result = run_auto_strategy_backtest(
                            candles,
                            strategy=str(payload.get("strategy", "ema_fvg")),
                            initial_equity=init_eq,
                            risk_per_trade_pct=float(payload.get("risk_per_trade_pct", 0.01)),
                            rr_ratio=float(payload.get("rr_ratio", 2.0)),
                        )
                        result["tearsheet"] = build_backtest_tearsheet(
                            init_eq,
                            result["equity_curve"],
                            result["trades"],
                        )
                        state.last_backtest_result = {
                            "initial_equity": init_eq,
                            "equity_curve": list(result["equity_curve"]),
                            "trades": list(result["trades"]),
                        }
                        self._send_json(200, result)
                    elif route == "/api/trade/replay-view":
                        from dataclasses import asdict

                        payload = self._read_json_body()
                        trade = next(
                            (
                                t
                                for t in state.paper_session.trades
                                if t.trade_id == int(payload["trade_id"])
                            ),
                            None,
                        )
                        trade = require_present(trade, "historical source is unavailable")
                        require(
                            bool(trade.feed_identity)
                            and bool(trade.feed_bar_count)
                            and trade.decision_id == payload.get("decision_id"),
                            "historical source is unavailable",
                        )
                        trade_identity = require_present(
                            trade.feed_identity, "historical source is unavailable"
                        )
                        source = trade_identity["actual_source"]
                        require(
                            source in {"demo", "local_csv"},
                            "historical feed requires an archived local source",
                        )
                        feed = load_studio_candles(
                            state.repo_root,
                            source=source,
                            symbol=trade_identity["symbol"],
                            timeframe=trade_identity["timeframe"],
                            limit=require_present(
                                trade.feed_bar_count, "historical source is unavailable"
                            ),
                            file_path=trade_identity.get("location") or None,
                        )
                        require(
                            feed["sha256"] == trade_identity["sha256"],
                            "historical feed identity changed",
                        )
                        as_of = trade.exit_time if payload.get("at_exit") else trade.entry_time
                        seconds = {
                            "S1": 1,
                            "S5": 5,
                            "S15": 15,
                            "S30": 30,
                            "M1": 60,
                            "M5": 300,
                            "M15": 900,
                            "M30": 1800,
                            "H1": 3600,
                            "H4": 14400,
                            "D1": 86400,
                        }
                        trade_duration = require_present(
                            seconds.get(trade_identity["timeframe"]),
                            "historical bar close time is unknown",
                        )
                        bars = [
                            bar
                            for bar in feed["candles"]
                            if int(bar["time"]) + trade_duration <= as_of
                        ]
                        self._send_json(
                            200,
                            {
                                "trade": asdict(trade),
                                "identity": trade_identity,
                                "as_of": as_of,
                                "resolution": "closed bars",
                                "candles": bars[-200:],
                            },
                        )
                    elif route == "/api/trade/replay-step":
                        payload = self._read_json_body()
                        target_idx = int(payload.get("bar_idx", state.paper_session.cursor_idx + 1))
                        with state.paper_tickets.lock:
                            require(
                                not (
                                    state.paper_session.open_position
                                    or state.paper_session.pending_orders
                                )
                                or state.paper_session.instrument_symbol == state.active_symbol,
                                "paper positions belong to another symbol",
                            )
                            pos = state.paper_session.open_position
                            replay_previous = pos.trade_id if pos else None
                            previous_price = state.paper_session.last_price
                            backward = target_idx < state.paper_session._last_replay_idx
                            snap = state.paper_session.step_to(state.active_candles, target_idx)
                            if backward and state.copy_trader is not None:
                                snap["copy_receipt"] = {
                                    "close": state.copy_trader.close_source(
                                        state.paper_session.account_id, price=previous_price
                                    )
                                }
                            elif not backward:
                                mirror_receipt = state.paper_tickets.mirror_position(
                                    state.paper_session,
                                    state.copy_trader,
                                    symbol=state.active_symbol,
                                    request_id=f"replay:{state.paper_session.account_id}:{target_idx}:{replay_previous}",
                                    previous_trade_id=replay_previous,
                                )
                                if mirror_receipt:
                                    snap["copy_receipt"] = mirror_receipt
                        self._send_json(200, snap)
                    elif route == "/api/trade/reset":
                        payload = self._read_json_body()
                        state.paper_session.reset(
                            initial_equity=float(
                                payload.get("initial_equity", state.paper_session.initial_equity)
                            )
                        )
                        self._send_json(200, state.paper_session.snapshot())
                    elif route == "/api/copilot/promote":
                        self._send_json(
                            409, {"error": "Checkpoint promotion requires verified provenance."}
                        )
                    elif route in {
                        "/api/actions/preview",
                        "/api/actions/submit",
                        "/api/train/resume",
                    } or (
                        route in {"/api/train/launch", "/api/train/evaluate"}
                        and "revision" in (payload := self._read_json_body())
                    ):
                        if route not in {"/api/train/launch", "/api/train/evaluate"}:
                            payload = self._read_json_body()
                        expected_action = {
                            "/api/train/launch": "train",
                            "/api/train/evaluate": "evaluate",
                            "/api/train/resume": "resume",
                        }.get(route)
                        require(
                            expected_action is None or payload.get("action") == expected_action,
                            "action mismatch",
                        )
                        plan, admitted_job, digest, config_hash = _registered_action(state, payload)
                        if route == "/api/actions/preview":
                            require(
                                all(not path.exists() for path in admitted_job.required_outputs),
                                "output already exists",
                            )
                            self._send_json(200, plan)
                        else:
                            require(
                                payload.get("preview_id") == plan["preview_id"],
                                "registered preview changed",
                            )
                            action_manager = require_present(
                                state.job_manager, "job manager is unavailable"
                            )
                            request = {
                                key: value
                                for key, value in payload.items()
                                if key not in {"preview_id", "request_id"}
                            }
                            action_receipt = action_manager.launch_registered(
                                request,
                                preview_id=payload["preview_id"],
                                request_id=payload.get("request_id"),
                            )
                            self._send_json(202, action_receipt.to_dict())
                    elif route == "/api/train/preview":
                        payload = self._read_json_body()
                        plan = {**_build_training_launch_plan(state, payload), "preview_id": None}
                        self._send_json(200, plan)
                    elif route == "/api/train/evaluate":
                        self._send_json(
                            409, {"error": "Evaluation requires an admitted run and output."}
                        )
                    elif route == "/api/train/launch":
                        plan = _build_training_launch_plan(state, payload)
                        if payload.get("dry_run", True) is not True:
                            self._send_json(
                                409, {"error": "Select a registered action and verify its preview."}
                            )
                            return
                        self._send_json(
                            200, {**plan, "executed": False, "validated": False, "dry_run": True}
                        )
                    else:
                        self._send_json(404, {"error": "not_found"})
            except WorkspaceDraftConflict:
                self._send_json(409, {"error": "Workspace draft changed in another window."})
            except (InvariantViolationError, ValueError, TypeError, KeyError, OSError) as exc:
                self._send_json(400, {"error": _safe_request_error(exc)})

        def log_message(self, format: str, *args: object) -> None:
            """Suppress default request logging so bearer tokens are never echoed.

            Args:
                format: Unused format string.
                *args: Unused format arguments.
            """
            return

    return StudioHandler


def serve_studio(
    state: StudioState,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create (without starting) a bound QRL Studio HTTP server.

    Args:
        state: Shared runtime state backing the platform.
        host: Bind address (defaults to loopback ``127.0.0.1``).
        port: Bind port (``0`` picks an ephemeral port).

    Returns:
        Bound ``ThreadingHTTPServer`` instance.
    """
    public = _parse_public_origin(getattr(state, "public_origin", None))
    if state.bearer_token is not None and (
        not state.bearer_token
        or any(char.isspace() or ord(char) < 33 for char in state.bearer_token)
    ):
        raise ValueError("Studio token must be nonempty and contain no whitespace")
    if not _is_loopback_host(host) or public:
        if not state.bearer_token or len(state.bearer_token) < 32 or not public:
            raise ValueError(
                "Non-loopback Studio requires a token of at least 32 characters and a public origin"
            )
        origin = urlparse(public)
        if origin.scheme != "https" and not _is_loopback_host(origin.hostname or ""):
            raise ValueError("Non-loopback Studio requires an HTTPS public origin")
    return ThreadingHTTPServer((host, port), make_studio_handler(state))


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the QRL Studio localhost server from the CLI.

    Args:
        argv: Optional CLI argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Zero on clean shutdown.
    """
    parser = argparse.ArgumentParser(
        prog="qrl studio",
        description="Launch the unified localhost QRL Studio web platform.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("QRL_STUDIO_HOST") or "127.0.0.1",
        help="Bind host (default: QRL_STUDIO_HOST or 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=os.environ.get("QRL_STUDIO_PORT") or "8080",
        help="Bind port (default: QRL_STUDIO_PORT or 8080).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Bearer token (prefer QRL_STUDIO_API_TOKEN to avoid process-list exposure).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Open the localhost URL in the default browser.",
    )
    parser.add_argument(
        "--allow-recovery-workspace",
        action="store_true",
        help="Open the workspace with paper mutations disabled if copy recovery is required.",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("Studio port must be between 0 and 65535")
    api_token = os.environ.get("QRL_STUDIO_API_TOKEN")
    legacy_token = os.environ.get("QRL_STUDIO_TOKEN")
    if api_token and legacy_token and api_token != legacy_token:
        parser.error("Studio token environment variables disagree")
    env_token = api_token or legacy_token
    if args.token and env_token and args.token != env_token:
        parser.error("CLI and environment Studio tokens disagree")
    from .bundle import verify_bundle

    try:
        verify_bundle(_STATIC_DIST_DIR)
        state = StudioState(
            repo_root=Path.cwd(),
            bearer_token=env_token or args.token,
            allow_recovery_workspace=args.allow_recovery_workspace,
        )
        server = serve_studio(state, host=args.host, port=args.port)
    except duckdb.Error as exc:
        parser.error(
            f"Studio database could not be opened or migrated ({exc}). "
            "Check database permissions and whether another Studio process holds the database. "
            "Preserve the database and its backup before retrying"
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(f"{exc}. Check the Studio database permissions or select an available port.")
    url = f"http://{args.host}:{server.server_address[1]}/"
    sys.stdout.write(f"QRL Studio listening on {url}\n")
    sys.stdout.flush()
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0
