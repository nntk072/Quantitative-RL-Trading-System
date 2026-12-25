#!/usr/bin/env python3
"""Train, calibrate, freeze, and replay B/C-matched supervised meta-labeling controls.

Uses immutable raw inputs / verified read-only feature caches, constructs fixed-
management candidate labels in memory, purges training labels by outcome end,
applies inverse-overlap uniqueness weights, tunes and calibrates strictly on
chronological development slices, and evaluates frozen controls on development
and exposed report-only splits through the shared ``TradingEnv`` rollout path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from research_tools.simulation.evaluation.replay_candidate_proposal_outcomes import (
    resolve_registered_horizon_mapping,
    resolve_registered_label_criterion,
)

from artifacts.atomic import write_bytes_atomic, write_json_atomic
from artifacts.blobs import BlobStore
from artifacts.identity import file_sha256
from configuration.configuration_loader import apply_overrides, load_config
from configuration.paths import repository_root
from decisioning.actions import build_action_schema_from_config
from decisioning.trade_setup import (
    NO_TRADE_ID,
    TRADE_SETUP_CANDIDATES,
    TRADE_SETUP_CATEGORY_COUNT,
    TRADE_SETUP_IDEAS,
    TRADE_SETUP_TIMEFRAMES,
    TradeSetupActionSchema,
    trade_setup_center,
)
from evaluation.candidate_execution import replay_candidate_proposal
from evaluation.candidate_expectancy import candidate_geometry
from evaluation.candidate_outcomes import (
    CandidateConditionalOutcome,
    CandidateEpisodeSelectionRecord,
    CandidateLabelCriterion,
    CandidateOutcomeHorizonMapping,
    candidate_interval_uniqueness_weights,
    candidate_supervised_label,
    partition_candidate_labels,
    summarize_common_replay_selection,
)
from evaluation.candidate_proposals import (
    CandidateProposal,
    CandidateProposalGeometry,
    build_decision_proposals,
)
from evaluation.ledger import EpisodeLedgerSpec, write_episode_ledger
from evaluation.rollout.matched_setup_baselines import (
    ExistingPolicyArm,
    evaluate_tier0_setup_baselines,
)
from evaluation.supervised_controls import (
    LightGBMBinaryClassifier,
    PlattCalibrator,
    WeightedLogisticRegression,
    compute_binary_classification_metrics,
    export_lightgbm_inference_bundle,
    export_logistic_inference_bundle,
    fit_chronological_meta_model,
    load_lightgbm_inference_bundle,
    load_logistic_inference_bundle,
)
from experiments.registry.projection import open_registry
from experiments.registry.publish import (
    EvaluationLedgerInput,
    attempt_rows,
    attempt_with_evaluation_ledgers_rows,
    publish_rows,
)
from experiments.registry.queries import registered_run_identity
from experiments.registry.records import RegistryLayout
from experiments.registry.run_completion import (
    record_run_attempt_started,
    record_run_attempt_terminal,
)
from features import feature_cache_path
from features.context.policy_market import attach_policy_market_context
from features.context.reachability import max_tp_distance
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from features.pipeline.schema import select_obs_columns
from market_data.loading import build_tick_books, run_pipeline
from market_data.splits.definitions import get_split_config, get_train_start_config, make_train_mask
from simulation.environment.trading_environment_factory import configured_min_sl_points
from training.configuration.variant_registry import RunIdentity
from training.configuration.variant_resolution import resolve_variant
from training.setup.environments import strategy_from_cfg

ROOT = repository_root(__file__)
HTF_PREFIXES = ("M3_", "M5_", "M10_", "M15_", "M30_", "H1_", "H4_", "D1_")
CANDIDATE_META_FEATURE_NAMES = (
    "candidate_meta.candidate_id",
    "candidate_meta.direction",
    "candidate_meta.idea_index",
    "candidate_meta.timeframe_index",
)


@dataclass(slots=True)
class _FailureProgress:
    """In-memory supervised outputs available to the registered failure handler."""

    config_bytes: bytes | None = None
    committed_evaluations: list[EvaluationLedgerInput] = field(default_factory=list)
    code_identity: str | None = None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _write_registered_episode_ledger(directory: Path, payload: dict[str, Any]) -> Path:
    """Commit an episode ledger from the exact shared evaluator output.

    Args:
        directory: New per-arm ledger directory.
        payload: One matched-baseline rollout payload.

    Returns:
        The committed ledger manifest path.

    Raises:
        ValueError: If evaluator evidence required by the ledger contract is absent.
    """
    evaluation = payload.get("evaluation")
    equity = payload.get("equity")
    trades = payload.get("trade_fill_event_ledger")
    if not isinstance(evaluation, dict):
        raise ValueError("rollout did not return evaluation provenance")
    if not isinstance(equity, pd.Series) or not isinstance(trades, pd.DataFrame):
        raise ValueError("rollout did not return exact equity and trade-event rows")
    account_trace = evaluation.get("account_state_trace")
    trace_complete = evaluation.get("account_state_trace_complete")
    breach_events = evaluation.get("breach_events")
    if not isinstance(account_trace, pd.DataFrame) or not isinstance(trace_complete, bool):
        raise ValueError("rollout did not return account-state trace and completeness")
    if not isinstance(breach_events, list):
        raise ValueError("rollout did not return recorded breach events")
    equity_rows = [None if pd.isna(value) else float(value) for value in equity.to_list()]
    trade_rows = cast(list[dict[str, Any]], trades.to_dict(orient="records"))
    for row in trade_rows:
        completion = row.get("position_complete")
        missing = pd.isna(completion)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            row["position_complete"] = None
    return write_episode_ledger(
        directory,
        EpisodeLedgerSpec(
            initial_balance=float(evaluation["initial_balance"]),
            periods_per_year=int(evaluation["periods_per_year"]),
            n_sessions=int(evaluation["n_sessions"]),
            n_breach_sessions=int(evaluation["n_breach_sessions"]),
            breach_count=len(breach_events),
            completed_data_split=evaluation.get("completed_data_split"),
            account_state_trace_complete=trace_complete,
        ),
        equity=equity_rows,
        trades=trade_rows,
        account_state=cast(list[dict[str, Any]], account_trace.to_dict(orient="records")),
        breach_events=breach_events,
        trades_completion_marker_recorded="position_complete" in trades.columns,
    )


def _stage_registered_evaluation(
    *,
    registry_blobs: BlobStore,
    evaluation_input: EvaluationLedgerInput,
    payload: dict[str, Any],
    model_path: Path,
    expected_model_sha256: str,
    failure_progress: _FailureProgress | None,
) -> None:
    """Stage one model and ledger before exposing it to failure retention."""
    if file_sha256(model_path) != expected_model_sha256:
        raise ValueError("model artifact changed before registry staging")
    _write_registered_episode_ledger(evaluation_input.ledger_dir, payload)
    model_ref = registry_blobs.put_file(
        model_path, media_type=evaluation_input.model_artifact_media_type
    )
    if model_ref.sha256 != expected_model_sha256:
        raise ValueError("model artifact changed while registry staging")
    if failure_progress is not None:
        failure_progress.committed_evaluations.append(evaluation_input)


def _registered_evaluation_input(
    split_role: str,
    arm_id: str,
    arm_directory: Path,
    payload: dict[str, Any],
    model_artifacts: dict[str, tuple[Path, str]],
) -> EvaluationLedgerInput | None:
    """Build a registry input only for a development arm with a real model bundle."""
    if split_role == "exposed_report_only":
        return None
    if split_role != "development_validation":
        raise ValueError(f"unsupported supervised evaluation split role: {split_role}")
    if arm_id not in model_artifacts:
        raise ValueError(f"development arm {arm_id} has no registered model artifact")
    ledger_dir = arm_directory / "episode_ledger"
    _model_path, model_sha = model_artifacts[arm_id]
    return EvaluationLedgerInput(
        ledger_dir=ledger_dir,
        window=f"development_validation/{arm_id}",
        model_artifact_sha256=model_sha,
        model_artifact_media_type="application/json",
    )


def _to_utc_iso(ts: pd.Timestamp) -> str:
    stamp = pd.Timestamp(ts)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.isoformat()


def _candidate_model_feature_names(feature_columns: tuple[str, ...]) -> tuple[str, ...]:
    """Return the exact ordered feature names consumed by candidate estimators."""
    return (*feature_columns, *CANDIDATE_META_FEATURE_NAMES)


def _export_reload_native_logistic_bundle(
    *,
    output_path: Path,
    model: WeightedLogisticRegression,
    calibrator: PlattCalibrator,
    threshold: float,
    feature_columns: tuple[str, ...],
    dataset_id: str,
    dataset_sha256: str,
    config_sha256: str,
) -> tuple[WeightedLogisticRegression, PlattCalibrator, float]:
    """Persist and reload a registered native-logistic candidate inference bundle."""
    feature_names = _candidate_model_feature_names(feature_columns)
    bundle = export_logistic_inference_bundle(
        model,
        calibrator,
        threshold,
        feature_names=feature_names,
        dataset_id=dataset_id,
        dataset_sha256=dataset_sha256,
        config_sha256=config_sha256,
    )
    write_bytes_atomic(output_path, bundle)
    return load_logistic_inference_bundle(
        output_path.read_bytes(),
        feature_names=feature_names,
        dataset_id=dataset_id,
        dataset_sha256=dataset_sha256,
        config_sha256=config_sha256,
    )


def _export_reload_native_lightgbm_bundle(
    *,
    output_path: Path,
    model: LightGBMBinaryClassifier,
    calibrator: PlattCalibrator,
    threshold: float,
    feature_columns: tuple[str, ...],
    dataset_id: str,
    dataset_sha256: str,
    config_sha256: str,
) -> tuple[LightGBMBinaryClassifier, PlattCalibrator, float]:
    """Persist and reload a registered native-LightGBM candidate bundle."""
    feature_names = _candidate_model_feature_names(feature_columns)
    bundle = export_lightgbm_inference_bundle(
        model,
        calibrator,
        threshold,
        feature_names=feature_names,
        dataset_id=dataset_id,
        dataset_sha256=dataset_sha256,
        config_sha256=config_sha256,
    )
    write_bytes_atomic(output_path, bundle)
    return load_lightgbm_inference_bundle(
        output_path.read_bytes(),
        feature_names=feature_names,
        dataset_id=dataset_id,
        dataset_sha256=dataset_sha256,
        config_sha256=config_sha256,
    )


class SupervisedCandidateRolloutPolicy:
    """Deterministic policy selecting the highest-calibrated-probability candidate."""

    def __init__(
        self,
        *,
        action_schema: TradeSetupActionSchema,
        model: WeightedLogisticRegression | LightGBMBinaryClassifier,
        calibrator: PlattCalibrator,
        threshold: float,
        feature_columns: tuple[str, ...],
        features_frame: pd.DataFrame,
        ny_bar_indices: NDArray[np.int64],
        normalized_risk: float = 0.5,
    ) -> None:
        self.action_schema = action_schema
        self.model = model
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.feature_columns = feature_columns
        self._bar_feature_matrix = (
            features_frame.reindex(columns=list(feature_columns))
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        self._ny_bar_indices = np.asarray(ny_bar_indices, dtype=np.int64)
        self._cursor = 0
        self._setup_index = action_schema.names.index("trade_setup")
        self._risk_index = action_schema.names.index("risk")
        self._base_action = np.zeros(action_schema.width, dtype=np.float32)
        self._base_action[self._risk_index] = np.float32(2.0 * normalized_risk - 1.0)
        if action_schema.has_entry_execution:
            self._base_action[action_schema.indices["entry_execution"]] = np.float32(-0.5)
            self._base_action[action_schema.indices["limit_offset_atr"]] = np.float32(-1.0)
            self._base_action[action_schema.indices["limit_ttl_bars"]] = np.float32(-1.0)
        self._candidate_meta = {c.candidate_id: c for c in TRADE_SETUP_CANDIDATES}
        self._idea_to_idx = {name: float(i) for i, name in enumerate(TRADE_SETUP_IDEAS)}
        self._tf_to_idx = {name: float(i) for i, name in enumerate(TRADE_SETUP_TIMEFRAMES)}

    @property
    def policy(self) -> SupervisedCandidateRolloutPolicy:
        """Return self to match SB3 rollout provider interface.

        Returns:
            This policy instance, which exposes the ``predict`` method the rollout loop calls.
        """
        return self

    def _encode_candidate_row(self, bar_idx: int, candidate_id: int) -> NDArray[np.float64]:
        cand = self._candidate_meta[candidate_id]
        base = self._bar_feature_matrix[bar_idx]
        meta = np.asarray(
            [
                float(candidate_id),
                float(cand.direction),
                self._idea_to_idx.get(str(cand.idea), -1.0),
                self._tf_to_idx.get(str(cand.setup_timeframe).upper(), -1.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate([base, meta])

    def predict(
        self, observation: dict[str, Any], *, deterministic: bool = True
    ) -> tuple[NDArray[np.float32], None]:
        """Choose the eligible candidate with highest calibrated P(win) >= threshold.

        Each call advances an internal cursor by one. The cursor selects the NY bar index
        used to encode the candidate features for that step.

        Args:
            observation: Observation dict. Its ``trade_setup_mask`` entry marks each
                candidate as eligible when the value is greater than zero. The no-trade
                candidate is never eligible.
            deterministic: Accepted for the SB3 interface. It is not read; the choice is
                always the argmax of calibrated probabilities.

        Returns:
            A tuple of the action array and ``None``. The action is a copy of the base
            action with the trade-setup slot set to the selected candidate's center, or
            to the no-trade center when no eligible candidate reaches ``threshold``. The
            second element is ``None`` because the policy keeps no recurrent state.
        """
        del deterministic
        mask = np.asarray(observation["trade_setup_mask"], dtype=np.float32).reshape(-1)
        eligible = [int(cid) for cid in np.flatnonzero(mask > 0.0) if int(cid) != NO_TRADE_ID]
        pos = min(self._cursor, max(len(self._ny_bar_indices) - 1, 0))
        bar_idx = int(self._ny_bar_indices[pos]) if len(self._ny_bar_indices) > 0 else 0
        self._cursor += 1
        selected_id = NO_TRADE_ID
        if eligible:
            x_cand = np.vstack([self._encode_candidate_row(bar_idx, cid) for cid in eligible])
            raw_p = self.model.predict_proba(x_cand)
            cal_p = self.calibrator.transform(raw_p)
            best_local = int(np.argmax(cal_p))
            if float(cal_p[best_local]) >= self.threshold:
                selected_id = eligible[best_local]
        action = self._base_action.copy()
        action[self._setup_index] = np.float32(trade_setup_center(selected_id))
        return action, None


def _build_candidate_samples(
    *,
    cfg: DictConfig,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    tickbook: Any,
    b_columns: tuple[str, ...],
    c_columns: tuple[str, ...],
    label_criterion: CandidateLabelCriterion | None = None,
    horizon_mapping_resolver: Callable[[CandidateProposal], CandidateOutcomeHorizonMapping]
    | None = None,
    bar_grid: pd.DatetimeIndex | None = None,
    max_samples_per_split: int = 8000,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct in-memory candidate proposals, outcomes, and B/C matrices.

    Raises:
        ValueError: If no caller-supplied registered label criterion is provided.
    """
    if label_criterion is None:
        raise ValueError("a registered candidate-label criterion must be supplied")
    if horizon_mapping_resolver is None or bar_grid is None:
        raise ValueError("registered horizon mapping and complete M1 bar grid are required")
    strat, _, _ = strategy_from_cfg(cfg)
    point_inc = float(cfg.costs.point_size)
    max_wait_ms = int(cfg.execution.get("max_tick_quote_wait_ms", 5000))
    max_wait_s = float(max_wait_ms) / 1000.0
    rr_values = tuple(float(v) for v in cfg.risk.get("rr_range", (1.0, 5.0)))
    rr_bounds = (rr_values[0], rr_values[1])
    target_tfs = tuple(str(v) for v in cfg.risk.get("target_timeframes", ("M5", "M15", "H1")))

    candidate_cols = dict(trade_setup_candidate_feature_columns())
    idea_to_idx = {name: float(i) for i, name in enumerate(TRADE_SETUP_IDEAS)}
    tf_to_idx = {name: float(i) for i, name in enumerate(TRADE_SETUP_TIMEFRAMES)}
    cand_map = {c.candidate_id: c for c in TRADE_SETUP_CANDIDATES if not c.is_no_trade}
    atr_series = (
        pd.to_numeric(features["atr_5"], errors="coerce")
        if "atr_5" in features.columns
        else pd.Series(np.nan, index=features.index, dtype=np.float64)
    )
    reachable_series = max_tp_distance(
        bars,
        atr_series,
        session_tz=cfg.data.get("session_timezone"),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    )

    active_matrix = np.zeros((len(features), TRADE_SETUP_CATEGORY_COUNT), dtype=bool)
    for cid in cand_map:
        col = candidate_cols.get(cid)
        if col and col in features.columns:
            vals = pd.to_numeric(features[col], errors="coerce").to_numpy(dtype=np.float64)
            active_matrix[:, cid] = np.isfinite(vals) & (vals > 0.0)

    ny_session = (
        bars["session"].astype(str).str.lower().eq("ny").to_numpy()
        if "session" in bars.columns
        else np.ones(len(bars), dtype=bool)
    )
    eligible_bars = np.flatnonzero(ny_session & np.any(active_matrix[:, 1:], axis=1))

    train_start = pd.Timestamp(str(cfg.data.split.train_start)).tz_localize("UTC")
    train_end = pd.Timestamp(str(cfg.data.split.train_end)).tz_localize("UTC") + pd.Timedelta(
        days=1
    )
    dev_start = pd.Timestamp(str(cfg.evaluation.development_start)).tz_localize("UTC")
    dev_end = pd.Timestamp(str(cfg.evaluation.development_end)).tz_localize("UTC") + pd.Timedelta(
        days=1
    )
    rep_start = pd.Timestamp(str(cfg.data.split.test_start)).tz_localize("UTC")
    rep_end = pd.Timestamp(str(cfg.data.split.test_end)).tz_localize("UTC") + pd.Timedelta(days=1)

    b_mat = (
        features.reindex(columns=list(b_columns))
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    c_mat = (
        features.reindex(columns=list(c_columns))
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    last_tick_iso = (
        _to_utc_iso(pd.Timestamp(int(tickbook._ts[-1]), unit="ns", tz="UTC"))
        if len(tickbook) > 0
        else _to_utc_iso(pd.Timestamp(bars.index[-1]))
    )

    records: list[dict[str, Any]] = []
    b_rows: list[NDArray[np.float64]] = []
    c_rows: list[NDArray[np.float64]] = []
    seen_events: set[tuple[str, int, str]] = set()
    split_counts = {"train": 0, "dev": 0, "report": 0}

    bar_idx_dt = pd.DatetimeIndex(bars.index)
    bars_utc = (
        bar_idx_dt.tz_localize("UTC") if bar_idx_dt.tz is None else bar_idx_dt.tz_convert("UTC")
    )
    for bar_idx in eligible_bars:
        if bar_idx + 1 >= len(bars):
            continue
        ts = bars_utc[bar_idx]
        if train_start <= ts < train_end:
            split_tag = "train"
        elif dev_start <= ts < dev_end:
            split_tag = "dev"
        elif rep_start <= ts < rep_end:
            split_tag = "report"
        else:
            continue
        if split_counts[split_tag] >= max_samples_per_split:
            continue

        row_bar = bars.iloc[bar_idx]
        row_feat = features.iloc[bar_idx]
        fill_ts = bars_utc[bar_idx + 1]
        quote_ev = tickbook.execution_quote_event_at(fill_ts)
        if quote_ev is None:
            continue
        quote_ts, bid, ask = quote_ev
        if (quote_ts - fill_ts).total_seconds() * 1000.0 > float(max_wait_ms):
            continue
        valid_ts = max(fill_ts, quote_ts)
        decision_iso = _to_utc_iso(ts)
        valid_iso = _to_utc_iso(valid_ts)
        expires_iso = _to_utc_iso(valid_ts + pd.Timedelta(seconds=max_wait_s))
        quote_iso = _to_utc_iso(quote_ts)

        atr_val = pd.to_numeric(pd.Series([row_feat.get("atr_5", np.nan)]), errors="coerce").iloc[0]
        atr = float(atr_val) if np.isfinite(atr_val) and atr_val > 0.0 else 0.0
        min_dist = max(
            configured_min_sl_points(cfg),
            float(cfg.risk.get("min_sl_atr_mult", 0.5)) * atr,
        )

        active_cids = [
            int(cid) for cid in np.flatnonzero(active_matrix[bar_idx]) if cid != NO_TRADE_ID
        ]
        for cid in active_cids:
            cand = cand_map[cid]
            ev_key = (str(cand.idea), int(cand.direction), f"{cand.setup_timeframe}:{bar_idx // 5}")
            if ev_key in seen_events:
                continue
            raw_reach = reachable_series.iloc[bar_idx]
            reachable = (
                float(raw_reach)
                if np.isfinite(raw_reach) and float(raw_reach) > 0.0
                else float("inf")
            )

            def _geom(
                entry_price: float,
                _cand: Any = cand,
                _reach: float = reachable,
                _row_feat: pd.Series = row_feat,
                _min_dist: float = min_dist,
            ) -> CandidateProposalGeometry | None:
                return candidate_geometry(
                    strat,
                    _cand,
                    entry_price,
                    _row_feat,
                    min_dist=_min_dist,
                    buffer_pts=float(cfg.env.get("sl_buffer_pts", 0.0)),
                    max_tp_distance=_reach,
                    rr_bounds=rr_bounds,
                    target_timeframes=target_tfs,
                    price_increment=point_inc,
                    target_front_run_pts=float(cfg.risk.get("target_front_run_pts", 0.0)),
                )

            proposals = build_decision_proposals(
                cand,
                source_event_id=f"{cand.idea}:{cand.setup_timeframe}:{bar_idx}",
                signal_confirmed_at=decision_iso,
                quote_observed_at=quote_iso,
                valid_from=valid_iso,
                expires_at=expires_iso,
                bid=float(bid),
                ask=float(ask),
                price_increment=point_inc,
                max_wait_seconds=max_wait_s,
                geometry_for_entry=_geom,
                include_market=True,
                current_session=str(row_bar.get("session", "ny")),
            )
            if not proposals:
                continue
            prop = proposals[0]
            assert prop.selected_stop_choice is not None and prop.selected_target_choice is not None
            outcome: CandidateConditionalOutcome = replay_candidate_proposal(
                prop,
                tickbook,
                stop_choice=str(prop.selected_stop_choice[0]),
                target_choice=str(prop.selected_target_choice[0]),
                observed_until=last_tick_iso,
                horizon_mapping=horizon_mapping_resolver(prop),
                bar_grid=bar_grid,
                max_quote_wait_ms=max_wait_ms,
                tick_fill_slippage_points=float(cfg.costs.slippage_points),
                commission_per_lot=float(cfg.costs.commission_per_lot),
                contract_size=float(cfg.account.contract_size),
                execution_seed=seed,
            )
            seen_events.add(ev_key)
            label = candidate_supervised_label(prop, outcome, label_criterion)
            meta = np.asarray(
                [
                    float(cid),
                    float(cand.direction),
                    idea_to_idx.get(str(cand.idea), -1.0),
                    tf_to_idx.get(str(cand.setup_timeframe).upper(), -1.0),
                ],
                dtype=np.float64,
            )
            b_rows.append(np.concatenate([b_mat[bar_idx], meta]))
            c_rows.append(np.concatenate([c_mat[bar_idx], meta]))
            records.append(
                {
                    "split_tag": split_tag,
                    "proposal_id": prop.proposal_id,
                    "candidate_id": cid,
                    "setup_family": str(cand.idea),
                    "source_timeframe": str(cand.setup_timeframe),
                    "direction": int(cand.direction),
                    "source_event_id": prop.source_event_id,
                    "decision_at": prop.valid_from,
                    "outcome_end_at": outcome.exit_time,
                    "outcome_status": outcome.status,
                    "net_r": outcome.net_r,
                    "target": None if label is None else int(label.target),
                    "label": label,
                }
            )
            split_counts[split_tag] += 1
            if split_counts[split_tag] >= max_samples_per_split:
                break

    return {
        "records": records,
        "b_matrix": np.vstack(b_rows)
        if b_rows
        else np.empty((0, len(b_columns) + 4), dtype=np.float64),
        "c_matrix": np.vstack(c_rows)
        if c_rows
        else np.empty((0, len(c_columns) + 4), dtype=np.float64),
        "b_columns": b_columns,
        "c_columns": c_columns,
    }


def _main_impl(
    argv: list[str] | None = None,
    *,
    label_criterion: CandidateLabelCriterion | None = None,
    horizon_mapping_resolver: Callable[[CandidateProposal], CandidateOutcomeHorizonMapping]
    | None = None,
    failure_progress: _FailureProgress | None = None,
) -> int:
    """Run B/C-matched supervised meta-labeling controls and export their artifacts.

    Args:
        argv: Command-line arguments without the program name. ``None`` reads
            ``sys.argv``.
        label_criterion: Caller-supplied criterion resolved by the study registry.
        horizon_mapping_resolver: Registry lookup returning a proposal-bound horizon mapping.
        failure_progress: Mutable record of frozen config and fully staged registered evaluations.

    Returns:
        ``0`` after the controls and their artifacts are exported.

    Raises:
        FileNotFoundError: If the feature file is missing.
        RuntimeError: If the TickBook for the primary symbol is unavailable.
        ValueError: If no caller-supplied registered label criterion is provided.
    """
    parser = argparse.ArgumentParser(description="Run E04 supervised candidate controls.")
    parser.add_argument("--config", type=Path, required=True, help="Base config YAML")
    parser.add_argument("--variant", default="setup_mtf_completed_history", help="C variant name")
    parser.add_argument("--output-dir", type=Path, required=True, help="Stage 1 E04 output root")
    parser.add_argument("--overrides", nargs="*", default=(), help="Config key=value overrides")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempt-number", type=int, default=1)
    parser.add_argument("--max-samples-per-split", type=int, default=6000)
    parser.add_argument("--registry-root", type=Path, required=True)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--label-contract-id", required=True)
    parser.add_argument("--horizon-mapping-set-id", required=True)
    args = parser.parse_args(argv)
    if label_criterion is not None:
        raise ValueError("supervised controls do not accept caller-provided label criteria")
    label_criterion = resolve_registered_label_criterion(
        registry_root=args.registry_root,
        study_id=args.study_id,
        run_id=args.run_id,
        dataset_id=args.dataset_id,
        protocol_sha256=args.protocol_sha256,
        mapping_set_id=args.horizon_mapping_set_id,
        contract_id=args.label_contract_id,
    )
    registry_layout = RegistryLayout(args.registry_root)
    registry_blobs = BlobStore(registry_layout.blobs)
    registry_connection = open_registry(registry_layout, registry_blobs)
    try:
        run_identity = registered_run_identity(
            registry_connection, study_id=args.study_id, run_id=args.run_id
        )
    finally:
        registry_connection.close()
    if args.attempt_number < 1:
        raise ValueError("attempt-number must be a positive integer")

    resolved = resolve_variant(args.variant, config_overrides=list(args.overrides))
    cfg = load_config(config_path=args.config)
    if resolved.get("overrides"):
        cfg = apply_overrides(cfg, list(resolved["overrides"]))
    frozen_config_bytes = OmegaConf.to_yaml(cfg, resolve=True).encode("utf-8")
    if failure_progress is not None:
        failure_progress.config_bytes = frozen_config_bytes

    out_dir = args.output_dir.resolve()
    model_dir = out_dir / "model_artifacts"
    acct_dir = out_dir / "account_paths"
    model_dir.mkdir(parents=True, exist_ok=True)
    acct_dir.mkdir(parents=True, exist_ok=True)

    data = run_pipeline(cfg)
    primary_sym = str(cfg.data.primary)
    primary_tf = data[primary_sym]
    full_bars = primary_tf["M1"].sort_index()
    full_bars = full_bars[~full_bars.index.duplicated(keep="last")]
    secondary_sym = str(cfg.data.get("secondary") or "").strip() or None
    secondary_tf = data.get(secondary_sym) if secondary_sym is not None else None
    secondary_bars = (
        secondary_tf["M1"].sort_index()
        if isinstance(secondary_tf, dict) and "M1" in secondary_tf
        else None
    )

    train_end, _ = get_split_config(cfg)
    train_start = get_train_start_config(cfg)
    full_dt = pd.DatetimeIndex(full_bars.index)
    train_mask = make_train_mask(full_dt, train_end, train_start)
    cache_dir = Path(
        str(cfg.data.get("feature_cache_dir") or cfg.data.get("cache_dir") or "data/feature_cache")
    )
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    feat_path = feature_cache_path(
        cache_dir,
        primary_sym,
        cfg,
        full_bars,
        train_mask=train_mask,
        secondary=secondary_bars,
        timeframe_bars=primary_tf,
        secondary_timeframe_bars=secondary_tf,
    )
    if not feat_path.is_file():
        raise FileNotFoundError(
            f"Read-only supervised controls require prebuilt v50 feature cache: {feat_path}"
        )
    features = pd.read_parquet(feat_path)
    if not features.index.equals(full_bars.index):
        features = features.reindex(full_bars.index)
    tick_cfg = cfg.copy()
    tick_cfg.data = cfg.data.copy()
    tick_cfg.data.datasets = cfg.data.datasets.copy()
    tick_cfg.data.datasets.training = cfg.data.datasets.training.copy()
    tick_cfg.data.datasets.training.end_date = None
    tick_books = build_tick_books(tick_cfg, symbols=[primary_sym], datasets=["training"])
    tickbook = tick_books[primary_sym]
    if tickbook is None:
        raise RuntimeError(f"TickBook unavailable for {primary_sym}")
    feature_cache_sha256 = file_sha256(feat_path)
    bar_frame_sha256 = hashlib.sha256(
        pd.util.hash_pandas_object(full_bars, index=True).to_numpy(dtype=np.uint64).tobytes()
    ).hexdigest()
    tickbook_sha256 = tickbook.content_sha256()
    dataset_identity = {
        "registered_dataset_id": args.dataset_id,
        "feature_cache_sha256": feature_cache_sha256,
        "bar_frame_sha256": bar_frame_sha256,
        "tickbook_sha256": tickbook_sha256,
    }
    dataset_sha256 = hashlib.sha256(
        json.dumps(dataset_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    resolved_config_sha256 = hashlib.sha256(
        OmegaConf.to_yaml(cfg, resolve=True).encode("utf-8")
    ).hexdigest()
    features = attach_policy_market_context(
        full_bars,
        features,
        tickbook,
        schedule_path=Path(str(cfg.data.session_schedule_file)),
        session_tz=cfg.data.get("session_timezone"),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    )

    strat, _, _ = strategy_from_cfg(cfg)
    obs_df = select_obs_columns(features, raw_columns=list(strat.raw_columns))
    all_feature_cols = tuple(str(col) for col in obs_df.columns)
    b_columns = tuple(col for col in all_feature_cols if not col.startswith(HTF_PREFIXES))
    c_columns = all_feature_cols

    if horizon_mapping_resolver is None:
        bar_grid = pd.DatetimeIndex(full_bars.index)

        def _resolve_mapping(proposal: CandidateProposal) -> CandidateOutcomeHorizonMapping:
            return resolve_registered_horizon_mapping(
                registry_root=args.registry_root,
                study_id=args.study_id,
                run_id=args.run_id,
                dataset_id=args.dataset_id,
                protocol_sha256=args.protocol_sha256,
                mapping_set_id=args.horizon_mapping_set_id,
                proposal=proposal,
                bar_grid=bar_grid,
            )

        horizon_mapping_resolver = _resolve_mapping

    sample_bundle = _build_candidate_samples(
        cfg=cfg,
        bars=full_bars,
        features=features,
        tickbook=tickbook,
        b_columns=b_columns,
        c_columns=c_columns,
        label_criterion=label_criterion,
        horizon_mapping_resolver=horizon_mapping_resolver,
        bar_grid=pd.DatetimeIndex(full_bars.index),
        max_samples_per_split=args.max_samples_per_split,
        seed=args.seed,
    )
    records: list[dict[str, Any]] = sample_bundle["records"]
    b_mat: NDArray[np.float64] = sample_bundle["b_matrix"]
    c_mat: NDArray[np.float64] = sample_bundle["c_matrix"]

    idx_by_pid = {rec["proposal_id"]: i for i, rec in enumerate(records)}
    resolved_labels = tuple(rec["label"] for rec in records if rec["label"] is not None)
    label_split = partition_candidate_labels(
        resolved_labels,
        training_start=f"{cfg.data.split.train_start}T00:00:00Z",
        training_end=f"{cfg.data.split.train_end}T23:59:59Z",
        validation_start=f"{cfg.evaluation.development_start}T00:00:00Z",
        validation_end=f"{cfg.evaluation.development_end}T23:59:59Z",
    )

    res_rows = []
    for tag in ("train", "dev", "report"):
        sub = [rec for rec in records if rec["split_tag"] == tag]
        res_rows.append(
            {
                "split": tag,
                "n_proposals": len(sub),
                "n_filled_resolved": sum(r["outcome_status"] == "filled_resolved" for r in sub),
                "n_unfilled_expired": sum(r["outcome_status"] == "unfilled_expired" for r in sub),
                "n_censored_order": sum(
                    r["outcome_status"] == "censored_order_horizon" for r in sub
                ),
                "n_censored_exit": sum(r["outcome_status"] == "censored_exit_horizon" for r in sub),
                "n_unresolved_data": sum(r["outcome_status"] == "unresolved_data" for r in sub),
            }
        )
    pd.DataFrame(res_rows).to_csv(out_dir / "label_resolution.csv", index=False)

    train_pids = [lbl.proposal_id for lbl in label_split.training]
    dev_pids = [lbl.proposal_id for lbl in label_split.validation]
    report_pids = [
        rec["proposal_id"]
        for rec in records
        if rec["split_tag"] == "report" and rec["label"] is not None
    ]

    train_strata = [
        f"{records[idx_by_pid[pid]]['setup_family']}:{records[idx_by_pid[pid]]['source_timeframe']}"
        for pid in train_pids
    ]
    w_train = np.asarray(
        candidate_interval_uniqueness_weights(label_split.training, strata=train_strata),
        dtype=np.float64,
    )
    w_dev = np.ones(len(dev_pids), dtype=np.float64)
    w_rep = np.ones(len(report_pids), dtype=np.float64)

    y_train = np.asarray([lbl.target for lbl in label_split.training], dtype=np.float64)
    y_dev = np.asarray([lbl.target for lbl in label_split.validation], dtype=np.float64)
    r_dev = np.asarray([lbl.net_r for lbl in label_split.validation], dtype=np.float64)
    y_rep = np.asarray(
        [records[idx_by_pid[pid]]["target"] for pid in report_pids], dtype=np.float64
    )
    r_rep = np.asarray([records[idx_by_pid[pid]]["net_r"] for pid in report_pids], dtype=np.float64)

    tr_indices = [idx_by_pid[pid] for pid in train_pids]
    dv_indices = [idx_by_pid[pid] for pid in dev_pids]
    rp_indices = [idx_by_pid[pid] for pid in report_pids]

    arms_spec = [
        ("b_logistic", "B", "logistic", b_mat, b_columns),
        ("b_gbdt", "B", "gbdt", b_mat, b_columns),
        ("c_logistic", "C", "logistic", c_mat, c_columns),
        ("c_gbdt", "C", "gbdt", c_mat, c_columns),
    ]

    cls_metric_rows: list[dict[str, Any]] = []
    meta_result_rows: list[dict[str, Any]] = []
    calibration_manifest: dict[str, Any] = {
        "generated_at_utc": _utc_now(),
        "feature_cache_path": str(feat_path),
        "feature_cache_sha256": feature_cache_sha256,
        "dataset_id": args.dataset_id,
        "dataset_sha256": dataset_sha256,
        "resolved_config_sha256": resolved_config_sha256,
        "bar_frame_sha256": bar_frame_sha256,
        "tickbook_sha256": tickbook_sha256,
        "label_contract_id": label_criterion.criterion_id,
        "horizon_mapping_set_id": args.horizon_mapping_set_id,
        "purged_training_count": len(label_split.purged_training),
        "purged_validation_count": len(label_split.purged_validation),
        "arms": {},
    }
    action_schema = build_action_schema_from_config(cfg.env)
    assert isinstance(action_schema, TradeSetupActionSchema)
    dev_additional_policies: dict[str, ExistingPolicyArm] = {}
    rep_additional_policies: dict[str, ExistingPolicyArm] = {}
    model_artifacts: dict[str, tuple[Path, str]] = {}

    bars_dt = pd.DatetimeIndex(full_bars.index)
    bars_naive = bars_dt.tz_localize(None) if bars_dt.tz is not None else bars_dt
    dev_start_ts = pd.Timestamp(str(cfg.evaluation.development_start))
    dev_end_ts = pd.Timestamp(str(cfg.evaluation.development_end)) + pd.Timedelta(days=1)
    rep_start_ts = pd.Timestamp(str(cfg.data.split.test_start))
    rep_end_ts = pd.Timestamp(str(cfg.data.split.test_end)) + pd.Timedelta(days=1)
    dev_mask = (bars_naive >= dev_start_ts) & (bars_naive < dev_end_ts)
    rep_mask = (bars_naive >= rep_start_ts) & (bars_naive < rep_end_ts)

    def _ny_indices(split_bars: pd.DataFrame) -> NDArray[np.int64]:
        obs_w = int(cfg.env.obs_window)
        ny_mask = split_bars["session"].astype(str).str.lower().eq("ny").to_numpy()
        indices = np.flatnonzero(ny_mask)
        return np.asarray(indices[indices >= obs_w], dtype=np.int64)

    dev_ny_indices = _ny_indices(full_bars.loc[dev_mask])
    rep_ny_indices = _ny_indices(full_bars.loc[rep_mask])

    for arm_id, info_set, family, mat, cols in arms_spec:
        bundle = fit_chronological_meta_model(
            model_family=family,
            x_train=mat[tr_indices],
            y_train=y_train,
            w_train=w_train,
            x_dev=mat[dv_indices],
            y_dev=y_dev,
            r_dev=r_dev,
            w_dev=w_dev,
            seed=args.seed,
        )
        model = bundle["model"]
        calibrator: PlattCalibrator = bundle["calibrator"]
        threshold = float(bundle["threshold"])
        model_path = model_dir / f"{arm_id}.json"
        inference_bundle_path = model_dir / f"{arm_id}.inference.json"
        if isinstance(model, WeightedLogisticRegression):
            model, calibrator, threshold = _export_reload_native_logistic_bundle(
                output_path=inference_bundle_path,
                model=model,
                calibrator=calibrator,
                threshold=threshold,
                feature_columns=cols,
                dataset_id=args.dataset_id,
                dataset_sha256=dataset_sha256,
                config_sha256=resolved_config_sha256,
            )
        elif isinstance(model, LightGBMBinaryClassifier):
            model, calibrator, threshold = _export_reload_native_lightgbm_bundle(
                output_path=inference_bundle_path,
                model=model,
                calibrator=calibrator,
                threshold=threshold,
                feature_columns=cols,
                dataset_id=args.dataset_id,
                dataset_sha256=dataset_sha256,
                config_sha256=resolved_config_sha256,
            )

        model_meta = {
            "arm_id": arm_id,
            "info_set": info_set,
            "model_family": family,
            "best_params": bundle["best_params"],
            "inner_trials": bundle["inner_trials"],
            "threshold": threshold,
            "threshold_info": bundle["threshold_info"],
            "calibrator": asdict(calibrator),
            "n_features": int(mat.shape[1]),
            "ordered_feature_names": list(_candidate_model_feature_names(cols)),
            "dataset_id": args.dataset_id,
            "dataset_sha256": dataset_sha256,
            "resolved_config_sha256": resolved_config_sha256,
        }
        model_meta["inference_bundle_path"] = inference_bundle_path.name
        model_meta["inference_bundle_sha256"] = file_sha256(inference_bundle_path)
        model_meta["model_artifact_type"] = (
            "native_lightgbm_inference_bundle"
            if isinstance(model, LightGBMBinaryClassifier)
            else "native_logistic_inference_bundle"
        )
        write_json_atomic(model_path, model_meta)
        model_sha = file_sha256(inference_bundle_path)
        model_artifacts[arm_id] = (inference_bundle_path, model_sha)

        for split_name, indices, y_vec, r_vec, w_vec, pids in (
            ("development_validation", dv_indices, y_dev, r_dev, w_dev, dev_pids),
            ("exposed_report_only", rp_indices, y_rep, r_rep, w_rep, report_pids),
        ):
            raw_p = model.predict_proba(mat[indices])
            cal_p = calibrator.transform(raw_p)
            m = compute_binary_classification_metrics(y_vec, cal_p, sample_weight=w_vec)
            cls_metric_rows.append(
                {
                    "arm_id": arm_id,
                    "info_set": info_set,
                    "model_family": family,
                    "split": split_name,
                    "n_samples": m["n_samples"],
                    "positive_rate": m["positive_rate"],
                    "brier_score": m["brier_score"],
                    "log_loss": m["log_loss"],
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "ece": m["ece"],
                    "threshold": threshold,
                }
            )
            ep_records = [
                CandidateEpisodeSelectionRecord(
                    symbol=primary_sym,
                    setup_family=str(records[idx_by_pid[pid]]["setup_family"]),
                    direction=int(records[idx_by_pid[pid]]["direction"]),
                    source_timeframe=str(records[idx_by_pid[pid]]["source_timeframe"]),
                    source_event_id=str(records[idx_by_pid[pid]]["source_event_id"]),
                    decision_timestamp=str(records[idx_by_pid[pid]]["decision_at"]),
                    disposition="selected" if float(p) >= threshold else "skipped_voluntary",
                    outcome_status="filled_resolved",
                    net_r=float(r),
                    outcome_end_at=records[idx_by_pid[pid]]["outcome_end_at"],
                )
                for pid, p, r in zip(pids, cal_p, r_vec, strict=True)
            ]
            sel_summary = summarize_common_replay_selection(ep_records, deduplicate=False)
            meta_result_rows.append(
                {
                    "arm_id": arm_id,
                    "info_set": info_set,
                    "model_family": family,
                    "split": split_name,
                    "selection_rate": sel_summary["selection_rate"],
                    "n_selected": sel_summary["selected"]["n_resolved"],
                    "n_skipped": sel_summary["skipped_voluntary"]["n_resolved"],
                    "mean_net_r_selected": sel_summary["selected"]["mean_net_r"],
                    "mean_net_r_skipped": sel_summary["skipped_voluntary"]["mean_net_r"],
                    "d_sel": sel_summary["d_sel"],
                }
            )

        calibration_manifest["arms"][arm_id] = model_meta
        dev_pol = SupervisedCandidateRolloutPolicy(
            action_schema=action_schema,
            model=model,
            calibrator=calibrator,
            threshold=threshold,
            feature_columns=cols,
            features_frame=features.loc[dev_mask],
            ny_bar_indices=dev_ny_indices,
        )
        rep_pol = SupervisedCandidateRolloutPolicy(
            action_schema=action_schema,
            model=model,
            calibrator=calibrator,
            threshold=threshold,
            feature_columns=cols,
            features_frame=features.loc[rep_mask],
            ny_bar_indices=rep_ny_indices,
        )
        common_meta = {
            "policy_id": f"supervised_{arm_id}",
            "checkpoint_sha256": model_sha,
            "checkpoint_source_key": f"e04_{arm_id}",
            "training_seed": int(args.seed),
            "training_total_steps": int(len(tr_indices)),
            "policy_action_mode": "deterministic",
            "action_schema": action_schema.to_dict(),
        }
        dev_additional_policies[arm_id] = ExistingPolicyArm(model=dev_pol, metadata=common_meta)
        rep_additional_policies[arm_id] = ExistingPolicyArm(model=rep_pol, metadata=common_meta)

    pd.DataFrame(cls_metric_rows).to_csv(out_dir / "classifier_metrics.csv", index=False)
    pd.DataFrame(meta_result_rows).to_csv(out_dir / "meta_labeling_results.csv", index=False)
    write_json_atomic(out_dir / "calibration_manifest.json", calibration_manifest)

    registered_evaluations: list[EvaluationLedgerInput] = []
    pending_development_ledgers: list[tuple[Path, dict[str, Any]]] = []
    for split_role, mask, add_pols in (
        ("development_validation", dev_mask, dev_additional_policies),
        ("exposed_report_only", rep_mask, rep_additional_policies),
    ):
        split_bars = full_bars.loc[mask]
        split_feats = features.loc[mask]
        split_cfg = cfg.copy()
        split_cfg.evaluation = cfg.evaluation.copy()
        split_cfg.evaluation.period_role = (
            "development_validation"
            if split_role == "development_validation"
            else "final_report_only"
        )
        outcomes = evaluate_tier0_setup_baselines(
            split_cfg,
            split_bars,
            split_feats,
            tickbook,
            execution_seed=args.seed,
            random_policy_seed=args.seed,
            period_role=split_role,
            absolute_risk_budget_usd=float(cfg.ftmo.risk_sizing_limit_usd),
            baseline_names=tuple(add_pols.keys()),
            additional_policies=add_pols,
        )
        split_out = acct_dir / split_role
        split_out.mkdir(parents=True, exist_ok=True)
        summary_rows: list[dict[str, Any]] = []
        for arm_id, payload in outcomes.items():
            arm_dir = split_out / arm_id
            arm_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(payload.get("equity", [])).to_csv(arm_dir / "equity.csv", index=False)
            trade_events = payload.get("trade_fill_event_ledger")
            if not isinstance(trade_events, pd.DataFrame):
                raise ValueError(f"{arm_id} rollout did not return its trade event ledger")
            trade_events.to_csv(arm_dir / "trades.csv", index=False)
            m_raw = payload.get("metrics", {})
            m = (
                asdict(m_raw)
                if is_dataclass(m_raw) and not isinstance(m_raw, type)
                else dict(m_raw)
            )
            summary_rows.append({"arm_id": arm_id, "split": split_role, **m})
            evaluation_input = _registered_evaluation_input(
                split_role, arm_id, arm_dir, payload, model_artifacts
            )
            if evaluation_input is not None:
                registered_evaluations.append(evaluation_input)
                pending_development_ledgers.append((evaluation_input.ledger_dir, payload))
        pd.DataFrame(summary_rows).to_csv(split_out / "supervised_account_summary.csv", index=False)

    if registered_evaluations:
        for ledger_input, (_ledger_dir, payload) in zip(
            registered_evaluations, pending_development_ledgers, strict=True
        ):
            arm_id = ledger_input.window.rsplit("/", 1)[-1]
            model_path, model_sha = model_artifacts[arm_id]
            if model_sha != ledger_input.model_artifact_sha256:
                raise ValueError(f"{arm_id} model artifact changed before registry publication")
            _stage_registered_evaluation(
                registry_blobs=registry_blobs,
                evaluation_input=ledger_input,
                payload=payload,
                model_path=model_path,
                expected_model_sha256=model_sha,
                failure_progress=failure_progress,
            )
        rows = attempt_with_evaluation_ledgers_rows(
            registry_blobs,
            identity=run_identity,
            attempt_number=args.attempt_number,
            evaluations=registered_evaluations,
            config_bytes=frozen_config_bytes,
            code_identity=failure_progress.code_identity if failure_progress is not None else None,
        )
        publish_rows(registry_layout, "supervised_candidate_controls", rows)
    else:
        rows = attempt_rows(
            registry_blobs,
            identity=run_identity,
            attempt_number=args.attempt_number,
            engineering_status="succeeded",
            config_bytes=frozen_config_bytes,
            code_identity=failure_progress.code_identity if failure_progress is not None else None,
        )
        publish_rows(registry_layout, "supervised_candidate_controls", rows)

    return 0


def _failure_context(argv: list[str] | None) -> argparse.Namespace:
    """Parse registry and output arguments needed to retain a failed attempt."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", default="setup_mtf_completed_history")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overrides", nargs="*", default=())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples-per-split", type=int, default=6000)
    parser.add_argument("--attempt-number", type=int, default=1)
    parser.add_argument("--registry-root", type=Path, required=True)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--label-contract-id", required=True)
    parser.add_argument("--horizon-mapping-set-id", required=True)
    values, _unknown = parser.parse_known_args(argv)
    return values


def _failure_config_bytes(args: argparse.Namespace) -> bytes:
    """Bind the original config bytes and selection inputs for an early failure."""
    try:
        source_bytes = Path(args.config).read_bytes()
    except OSError:
        source_bytes = b""
    envelope = json.dumps(
        {
            "schema": "qrl.supervised_failure_config.v2",
            "source_config_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "variant": args.variant,
            "overrides": list(args.overrides),
            "seed": args.seed,
            "max_samples_per_split": args.max_samples_per_split,
            "study_id": args.study_id,
            "run_id": args.run_id,
            "dataset_id": args.dataset_id,
            "protocol_sha256": args.protocol_sha256,
            "label_contract_id": args.label_contract_id,
            "horizon_mapping_set_id": args.horizon_mapping_set_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return envelope + b"\n" + source_bytes


def main(
    argv: list[str] | None = None,
    *,
    label_criterion: CandidateLabelCriterion | None = None,
    horizon_mapping_resolver: Callable[[CandidateProposal], CandidateOutcomeHorizonMapping]
    | None = None,
) -> int:
    """Run controls and retain a registered failure if computation raises.

    Args:
        argv: Command-line arguments without the program name.
        label_criterion: Unsupported caller override; registered labels are always resolved.
        horizon_mapping_resolver: Optional registered resolver forwarded to the implementation.

    Returns:
        ``0`` after the evaluation artifacts are written.

    Raises:
        Exception: Re-raises the original failure after best-effort attempt retention.
    """
    failure_progress = _FailureProgress()
    context: argparse.Namespace | None = None
    identity: RunIdentity | None = None
    if label_criterion is None:
        context = _failure_context(argv)
        if context.attempt_number < 1:
            raise ValueError("attempt-number must be a positive integer")
        layout = RegistryLayout(context.registry_root)
        blobs = BlobStore(layout.blobs)
        con = open_registry(layout, blobs)
        try:
            identity = registered_run_identity(
                con, study_id=context.study_id, run_id=context.run_id
            )
        finally:
            con.close()
        start_publication = record_run_attempt_started(
            context.registry_root,
            identity=identity,
            attempt_number=context.attempt_number,
            invocation_config_bytes=_failure_config_bytes(context),
        )
        start_event = start_publication.tables["run_attempt_events"][0]
        failure_progress.code_identity = str(start_event["code_identity"])

    try:
        result = _main_impl(
            argv,
            label_criterion=label_criterion,
            horizon_mapping_resolver=horizon_mapping_resolver,
            failure_progress=failure_progress,
        )
    except Exception as exc:
        if label_criterion is not None:
            raise
        try:
            if context is None or identity is None:
                raise RuntimeError("failed attempt has no registered lifecycle context")
            layout = RegistryLayout(context.registry_root)
            blobs = BlobStore(layout.blobs)
            config_bytes = (
                failure_progress.config_bytes
                if failure_progress.config_bytes is not None
                else _failure_config_bytes(context)
            )
            failure_reason = f"supervised evaluation failure: {type(exc).__name__}"
            if failure_progress.committed_evaluations:
                rows = attempt_with_evaluation_ledgers_rows(
                    blobs,
                    identity=identity,
                    attempt_number=context.attempt_number,
                    evaluations=tuple(failure_progress.committed_evaluations),
                    config_bytes=config_bytes,
                    code_identity=failure_progress.code_identity,
                    engineering_status="failed",
                    failure_reason=failure_reason,
                )
            else:
                rows = attempt_rows(
                    blobs,
                    identity=identity,
                    attempt_number=context.attempt_number,
                    engineering_status="failed",
                    config_bytes=config_bytes,
                    code_identity=failure_progress.code_identity,
                    failure_reason=failure_reason,
                )
            publish_rows(layout, "supervised_candidate_controls", rows)
        except Exception as retention_error:
            exc.add_note(f"failed to retain failed attempt: {type(retention_error).__name__}")
        if context is not None and identity is not None:
            try:
                record_run_attempt_terminal(
                    context.registry_root,
                    identity=identity,
                    attempt_number=context.attempt_number,
                    engineering_status="failed",
                    failure_reason=f"supervised evaluation failure: {type(exc).__name__}",
                )
            except Exception as lifecycle_error:
                exc.add_note(
                    f"failed to retain failed attempt lifecycle: {type(lifecycle_error).__name__}"
                )
        raise

    if context is not None and identity is not None:
        record_run_attempt_terminal(
            context.registry_root,
            identity=identity,
            attempt_number=context.attempt_number,
            engineering_status="succeeded",
        )
    return result


if __name__ == "__main__":
    raise SystemExit(main())
