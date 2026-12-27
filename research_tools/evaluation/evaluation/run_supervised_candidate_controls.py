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
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig

from artifacts.atomic import write_json_atomic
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
    candidate_interval_uniqueness_weights,
    candidate_supervised_label,
    partition_candidate_labels,
    summarize_common_replay_selection,
)
from evaluation.candidate_proposals import CandidateProposalGeometry, build_decision_proposals
from evaluation.rollout.matched_setup_baselines import (
    ExistingPolicyArm,
    evaluate_tier0_setup_baselines,
)
from evaluation.supervised_controls import (
    LinearCalibrator,
    PlattCalibrator,
    compute_binary_classification_metrics,
    fit_expected_r_model,
    fit_purged_cv_meta_model,
    rolling_share_threshold,
)
from features import feature_cache_path
from features.context.policy_market import attach_policy_market_context
from features.context.reachability import max_tp_distance
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from features.pipeline.schema import select_obs_columns
from market_data.loading import build_tick_books, run_pipeline
from market_data.splits.definitions import get_split_config, get_train_start_config, make_train_mask
from simulation.environment.trading_environment_factory import configured_min_sl_points
from training.configuration.variant_resolution import resolve_variant
from training.setup.environments import strategy_from_cfg

ROOT = repository_root(__file__)
HTF_PREFIXES = ("M3_", "M5_", "M10_", "M15_", "M30_", "H1_", "H4_", "D1_")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _to_utc_iso(ts: pd.Timestamp) -> str:
    stamp = pd.Timestamp(ts)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.isoformat()


def _calibrated(
    predict: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    calibrator: PlattCalibrator | LinearCalibrator,
    x: NDArray[np.float64],
) -> NDArray[np.float64]:
    return calibrator.transform(predict(x))


def _constant_threshold(value: float, days: NDArray[Any]) -> NDArray[np.float64]:
    return np.full(len(days), value, dtype=np.float64)


def _daily_threshold(table: dict[Any, float], days: NDArray[Any]) -> NDArray[np.float64]:
    return np.asarray([table.get(day.item(), np.inf) for day in days], dtype=np.float64)


def _utc_days(values: Any) -> NDArray[Any]:
    stamps = pd.DatetimeIndex(pd.to_datetime(values, utc=True, format="ISO8601"))
    return np.asarray(stamps.tz_localize(None).values.astype("datetime64[D]"))


class SupervisedCandidateRolloutPolicy:
    """Deterministic policy selecting the highest-scoring candidate above the bar's threshold."""

    def __init__(
        self,
        *,
        action_schema: TradeSetupActionSchema,
        score: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        thresholds: NDArray[np.float64],
        feature_columns: tuple[str, ...],
        features_frame: pd.DataFrame,
        ny_bar_indices: NDArray[np.int64],
        normalized_risk: float = 0.5,
    ) -> None:
        self.action_schema = action_schema
        self.score = score
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        if len(self.thresholds) != len(features_frame):
            raise ValueError("thresholds must give one value per bar")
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
        """Choose the eligible candidate with the highest score at or above the threshold.

        Each call advances an internal cursor by one. The cursor selects the NY bar index
        used to encode the candidate features for that step.

        Args:
            observation: Observation dict. Its ``trade_setup_mask`` entry marks each
                candidate as eligible when the value is greater than zero. The no-trade
                candidate is never eligible.
            deterministic: Accepted for the SB3 interface. It is not read; the choice is
                always the argmax of the scores.

        Returns:
            A tuple of the action array and ``None``. The action is a copy of the base
            action with the trade-setup slot set to the selected candidate's center, or
            to the no-trade center when no eligible candidate reaches the threshold. The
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
            scores = self.score(x_cand)
            best_local = int(np.argmax(scores))
            if float(scores[best_local]) >= self.thresholds[bar_idx]:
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
    max_samples_per_split: int = 8000,
    seed: int = 42,
    tick_fill_slippage_points: float | None = None,
) -> dict[str, Any]:
    """Construct in-memory fixed-management candidate proposals, outcomes, and B/C matrices."""
    strat, _, _ = strategy_from_cfg(cfg)
    point_inc = float(cfg.costs.point_size)
    max_wait_ms = int(cfg.execution.get("max_tick_quote_wait_ms", 5000))
    max_wait_s = float(max_wait_ms) / 1000.0
    max_ttl_bars = int(cfg.execution.get("limit_order_max_ttl_bars", 60))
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
    split_counts = {"train": 0, "validation": 0, "testing": 0}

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
            split_tag = "validation"
        elif rep_start <= ts < rep_end:
            split_tag = "testing"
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
            horizon_end_ts = fill_ts + pd.Timedelta(minutes=max(max_ttl_bars, 240))
            outcome: CandidateConditionalOutcome = replay_candidate_proposal(
                prop,
                tickbook,
                stop_choice=str(prop.selected_stop_choice[0]),
                target_choice=str(prop.selected_target_choice[0]),
                observed_until=last_tick_iso,
                exit_horizon=_to_utc_iso(horizon_end_ts),
                max_quote_wait_ms=max_wait_ms,
                tick_fill_slippage_points=float(
                    cfg.costs.slippage_points
                    if tick_fill_slippage_points is None
                    else tick_fill_slippage_points
                ),
                commission_per_lot=float(cfg.costs.commission_per_lot),
                contract_size=float(cfg.account.contract_size),
                execution_seed=seed,
            )
            seen_events.add(ev_key)
            label = candidate_supervised_label(prop, outcome)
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


def main(argv: list[str] | None = None) -> int:
    """Run B/C-matched supervised meta-labeling controls and export their artifacts.

    Args:
        argv: Command-line arguments without the program name. ``None`` reads
            ``sys.argv``.

    Returns:
        ``0`` after the controls and their artifacts are exported.

    Raises:
        FileNotFoundError: If the feature file is missing.
        RuntimeError: If the TickBook for the primary symbol is unavailable.
    """
    parser = argparse.ArgumentParser(description="Run E04 supervised candidate controls.")
    parser.add_argument("--config", type=Path, required=True, help="Base config YAML")
    parser.add_argument("--variant", default="setup_mtf_completed_history", help="C variant name")
    parser.add_argument("--output-dir", type=Path, required=True, help="Stage 1 E04 output root")
    parser.add_argument("--overrides", nargs="*", default=(), help="Config key=value overrides")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples-per-split", type=int, default=6000)
    parser.add_argument(
        "--tick-fill-slippage-points",
        type=float,
        default=None,
        help="Override configured costs.slippage_points for market fills; use 0 for replay.",
    )
    parser.add_argument(
        "--objective",
        choices=("win_probability", "expected_net_r"),
        default="win_probability",
        help="Classify profitable candidates, or regress net R (exploratory redesign).",
    )
    parser.add_argument(
        "--top-share",
        type=float,
        default=0.1,
        help="expected_net_r ranking rule: trade the top share of past candidate scores.",
    )
    parser.add_argument("--window-days", type=int, default=20, help="History of the ranking rule.")
    args = parser.parse_args(argv)

    resolved = resolve_variant(args.variant, config_overrides=list(args.overrides))
    cfg = load_config(config_path=args.config)
    if resolved.get("overrides"):
        cfg = apply_overrides(cfg, list(resolved["overrides"]))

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
    # Cap the tick book at the last configured date that is read. Leaving it open loads
    # later quotes into outcome resolution and the last-tick censoring boundary.
    tick_cfg.data.datasets.training.end_date = max(
        str(cfg.data.datasets.training.end_date), str(cfg.data.split.test_end)
    )
    tick_books = build_tick_books(tick_cfg, symbols=[primary_sym], datasets=["training"])
    tickbook = tick_books[primary_sym]
    if tickbook is None:
        raise RuntimeError(f"TickBook unavailable for {primary_sym}")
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

    sample_bundle = _build_candidate_samples(
        cfg=cfg,
        bars=full_bars,
        features=features,
        tickbook=tickbook,
        b_columns=b_columns,
        c_columns=c_columns,
        max_samples_per_split=args.max_samples_per_split,
        seed=args.seed,
        tick_fill_slippage_points=args.tick_fill_slippage_points,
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
    for tag in ("train", "validation", "testing"):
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
    # The pool lets other policies be scored on the same candidate outcomes (common replay).
    pd.DataFrame(
        [{k: r[k] for k in r if k not in ("label", "target", "proposal_id")} for r in records]
    ).to_csv(out_dir / "candidate_pool.csv", index=False)

    train_labels = sorted(
        label_split.training, key=lambda lbl: (pd.Timestamp(lbl.decision_at), lbl.proposal_id)
    )
    train_pids = [lbl.proposal_id for lbl in train_labels]
    train_decision_ns = np.asarray(
        [pd.Timestamp(lbl.decision_at).value for lbl in train_labels], dtype=np.int64
    )
    train_outcome_end_ns = np.asarray(
        [pd.Timestamp(lbl.outcome_end_at).value for lbl in train_labels], dtype=np.int64
    )
    dev_pids = [lbl.proposal_id for lbl in label_split.validation]
    report_pids = [
        rec["proposal_id"]
        for rec in records
        if rec["split_tag"] == "testing" and rec["label"] is not None
    ]

    train_strata = [
        f"{records[idx_by_pid[pid]]['setup_family']}:{records[idx_by_pid[pid]]['source_timeframe']}"
        for pid in train_pids
    ]
    w_train = np.asarray(
        candidate_interval_uniqueness_weights(train_labels, strata=train_strata),
        dtype=np.float64,
    )
    w_dev = np.ones(len(dev_pids), dtype=np.float64)
    w_rep = np.ones(len(report_pids), dtype=np.float64)

    y_train = np.asarray([lbl.target for lbl in train_labels], dtype=np.float64)
    r_train = np.asarray([lbl.net_r for lbl in train_labels], dtype=np.float64)
    y_dev = np.asarray([lbl.target for lbl in label_split.validation], dtype=np.float64)
    r_dev = np.asarray([lbl.net_r for lbl in label_split.validation], dtype=np.float64)
    y_rep = np.asarray(
        [records[idx_by_pid[pid]]["target"] for pid in report_pids], dtype=np.float64
    )
    r_rep = np.asarray([records[idx_by_pid[pid]]["net_r"] for pid in report_pids], dtype=np.float64)

    tr_indices = [idx_by_pid[pid] for pid in train_pids]
    dv_indices = [idx_by_pid[pid] for pid in dev_pids]
    rp_indices = [idx_by_pid[pid] for pid in report_pids]

    expected_r = args.objective == "expected_net_r"
    linear = "ridge" if expected_r else "logistic"
    all_indices = [*tr_indices, *dv_indices, *rp_indices]
    all_days = _utc_days([records[i]["decision_at"] for i in all_indices])
    arms_spec = [
        (f"b_{linear}", "B", linear, b_mat, b_columns),
        ("b_gbdt", "B", "gbdt", b_mat, b_columns),
        ("b_mlp", "B", "mlp", b_mat, b_columns),
        (f"c_{linear}", "C", linear, c_mat, c_columns),
        ("c_gbdt", "C", "gbdt", c_mat, c_columns),
        ("c_mlp", "C", "mlp", c_mat, c_columns),
    ]

    cls_metric_rows: list[dict[str, Any]] = []
    meta_result_rows: list[dict[str, Any]] = []
    calibration_manifest: dict[str, Any] = {
        "generated_at_utc": _utc_now(),
        "feature_cache_path": str(feat_path),
        "feature_cache_sha256": file_sha256(feat_path),
        "purged_training_count": len(label_split.purged_training),
        "purged_validation_count": len(label_split.purged_validation),
        "arms": {},
    }
    action_schema = build_action_schema_from_config(cfg.env)
    assert isinstance(action_schema, TradeSetupActionSchema)
    dev_additional_policies: dict[str, ExistingPolicyArm] = {}
    rep_additional_policies: dict[str, ExistingPolicyArm] = {}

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
        # Fit on every training row; calibration and threshold come from purged
        # cross-validation inside the training interval, so no later interval is read.
        fit_args: dict[str, Any] = {
            "model_family": family,
            "x_train": mat[tr_indices],
            "r_train": r_train,
            "w_train": w_train,
            "decision_at_ns": train_decision_ns,
            "outcome_end_ns": train_outcome_end_ns,
            "seed": args.seed,
        }
        model_meta: dict[str, Any] = {
            "arm_id": arm_id,
            "info_set": info_set,
            "model_family": family,
        }
        # One rule per policy: name, score function, threshold per day, reported threshold.
        rules: list[tuple[str, Any, Any, float]] = []
        if expected_r:
            bundle = fit_expected_r_model(**fit_args)
            model, calibrator = bundle["model"], bundle["calibrator"]
            table = rolling_share_threshold(
                model.predict(mat[all_indices]), all_days, args.top_share, args.window_days
            )
            rules = [
                (
                    f"{arm_id}_ev",
                    partial(_calibrated, model.predict, calibrator),
                    partial(_constant_threshold, np.nextafter(0.0, 1.0)),
                    0.0,
                ),
                (f"{arm_id}_top", model.predict, partial(_daily_threshold, table), np.nan),
            ]
            model_meta["later_half"] = bundle["later_half"]
            model_meta["first_half_corr"] = bundle["first_half_corr"]
            model_meta["ranking_rule"] = {
                "top_share": args.top_share,
                "window_days": args.window_days,
            }
        else:
            bundle = fit_purged_cv_meta_model(y_train=y_train, **fit_args)
            model, calibrator = bundle["model"], bundle["calibrator"]
            threshold = float(bundle["threshold"])
            rules = [
                (
                    arm_id,
                    partial(_calibrated, model.predict_proba, calibrator),
                    partial(_constant_threshold, threshold),
                    threshold,
                )
            ]
            model_meta["threshold"] = threshold
            model_meta["threshold_info"] = bundle["threshold_info"]
        model_meta.update(
            {
                "best_params": bundle["best_params"],
                "inner_trials": bundle["inner_trials"],
                "calibrator": asdict(calibrator),
                "n_features": int(mat.shape[1]),
            }
        )
        model_path = model_dir / f"{arm_id}.json"
        write_json_atomic(model_path, model_meta)
        model_sha = file_sha256(model_path)
        calibration_manifest["arms"][arm_id] = model_meta

        for rule_id, score, day_threshold, threshold in rules:
            for split_name, indices, y_vec, r_vec, w_vec, pids in (
                ("validation", dv_indices, y_dev, r_dev, w_dev, dev_pids),
                ("testing", rp_indices, y_rep, r_rep, w_rep, report_pids),
            ):
                values = score(mat[indices])
                days = _utc_days([records[i]["decision_at"] for i in indices])
                selected = values >= day_threshold(days)
                # Ranking metrics only need the order, so regression scores pass through a sigmoid.
                probs = 1.0 / (1.0 + np.exp(-values)) if expected_r else values
                m = compute_binary_classification_metrics(y_vec, probs, sample_weight=w_vec)
                row = {
                    "arm_id": rule_id,
                    "info_set": info_set,
                    "model_family": family,
                    "split": split_name,
                    "n_samples": m["n_samples"],
                    "positive_rate": m["positive_rate"],
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "threshold": threshold,
                }
                if not expected_r:
                    row.update({k: m[k] for k in ("brier_score", "log_loss", "ece")})
                cls_metric_rows.append(row)
                ep_records = [
                    CandidateEpisodeSelectionRecord(
                        symbol=primary_sym,
                        setup_family=str(records[idx_by_pid[pid]]["setup_family"]),
                        direction=int(records[idx_by_pid[pid]]["direction"]),
                        source_timeframe=str(records[idx_by_pid[pid]]["source_timeframe"]),
                        source_event_id=str(records[idx_by_pid[pid]]["source_event_id"]),
                        decision_timestamp=str(records[idx_by_pid[pid]]["decision_at"]),
                        disposition="selected" if keep else "skipped_voluntary",
                        outcome_status="filled_resolved",
                        net_r=float(r),
                        outcome_end_at=records[idx_by_pid[pid]]["outcome_end_at"],
                    )
                    for pid, keep, r in zip(pids, selected, r_vec, strict=True)
                ]
                sel_summary = summarize_common_replay_selection(ep_records, deduplicate=False)
                meta_result_rows.append(
                    {
                        "arm_id": rule_id,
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

            # A constant non-positive forecast never passes the expected-value rule, and each
            # replayed policy holds a copy of the bar matrix, so its flat account is not replayed.
            if rule_id.endswith("_ev") and calibrator.slope == 0.0 and calibrator.intercept <= 0.0:
                model_meta["never_trades"] = True
                write_json_atomic(model_path, model_meta)
                continue
            common_meta = {
                "policy_id": f"supervised_{rule_id}",
                "checkpoint_sha256": model_sha,
                "checkpoint_source_key": f"e04_{rule_id}",
                "training_seed": int(args.seed),
                "training_total_steps": int(len(tr_indices)),
                "policy_action_mode": "deterministic",
                "action_schema": action_schema.to_dict(),
            }
            for mask, ny_indices, policies in (
                (dev_mask, dev_ny_indices, dev_additional_policies),
                (rep_mask, rep_ny_indices, rep_additional_policies),
            ):
                split_frame = features.loc[mask]
                policy = SupervisedCandidateRolloutPolicy(
                    action_schema=action_schema,
                    score=score,
                    thresholds=day_threshold(_utc_days(split_frame.index)),
                    feature_columns=cols,
                    features_frame=split_frame,
                    ny_bar_indices=ny_indices,
                )
                policies[rule_id] = ExistingPolicyArm(model=policy, metadata=common_meta)

    pd.DataFrame(cls_metric_rows).to_csv(out_dir / "classifier_metrics.csv", index=False)
    pd.DataFrame(meta_result_rows).to_csv(out_dir / "meta_labeling_results.csv", index=False)
    write_json_atomic(out_dir / "calibration_manifest.json", calibration_manifest)

    for split_role, mask, add_pols in (
        ("validation", dev_mask, dev_additional_policies),
        ("testing", rep_mask, rep_additional_policies),
    ):
        split_bars = full_bars.loc[mask]
        split_feats = features.loc[mask]
        split_cfg = cfg.copy()
        split_cfg.evaluation = cfg.evaluation.copy()
        # Both stages read the exposed 2026 interval and select nothing, so both are report-only.
        split_cfg.evaluation.period_role = "final_report_only"
        outcomes = evaluate_tier0_setup_baselines(
            split_cfg,
            split_bars,
            split_feats,
            tickbook,
            execution_seed=args.seed,
            random_policy_seed=args.seed,
            period_role="exposed_report_only",
            absolute_risk_budget_usd=float(cfg.ftmo.risk_sizing_limit_usd),
            baseline_names=tuple(add_pols.keys()),
            additional_policies=add_pols,
            tick_fill_slippage_points=args.tick_fill_slippage_points,
        )
        split_out = acct_dir / split_role
        split_out.mkdir(parents=True, exist_ok=True)
        summary_rows: list[dict[str, Any]] = []
        for arm_id, payload in outcomes.items():
            arm_dir = split_out / arm_id
            arm_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(payload.get("equity", [])).to_csv(arm_dir / "equity.csv", index=False)
            pd.DataFrame(payload.get("trades", [])).to_csv(arm_dir / "trades.csv", index=False)
            m_raw = payload.get("metrics", {})
            m = (
                asdict(m_raw)
                if is_dataclass(m_raw) and not isinstance(m_raw, type)
                else dict(m_raw)
            )
            summary_rows.append({"arm_id": arm_id, "split": split_role, **m})
        pd.DataFrame(summary_rows).to_csv(split_out / "supervised_account_summary.csv", index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
