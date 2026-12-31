#!/usr/bin/env python3
"""Decompose setup-catalog net R on the train split and apply the expectancy gate.

Candidate events are enumerated as in ``run_supervised_candidate_controls`` and
replayed with market and source-zone limit entries, structural and EMA-21 runner
exits, and every cost scenario in ``evaluation.candidate_expectancy``. Only rows
up to ``data.split.train_end`` are read.

``ema_21`` exits on the raw M1 EMA-21. ``ema_21_as_env`` reproduces the
environment, which compares raw closes with the feature frame's ``ema_21``
column, whatever its scale.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from research_tools.simulation.evaluation.replay_candidate_proposal_outcomes import (
    resolve_registered_horizon_mapping,
)

from artifacts.atomic import write_json_atomic
from artifacts.identity import file_sha256
from configuration.configuration_loader import load_config
from configuration.paths import repository_root
from decisioning.trade_setup import TRADE_SETUP_CANDIDATES, TRADE_SETUP_CATEGORY_COUNT
from evaluation import candidate_expectancy as expectancy
from evaluation.candidate_execution import replay_candidate_proposal
from evaluation.candidate_outcomes import CandidateOutcomeHorizonMapping
from evaluation.candidate_proposals import CandidateProposal, build_decision_proposals
from features.context.policy_market import attach_policy_market_context
from features.context.reachability import max_tp_distance
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from features.technical.indicators import ema as ema_indicator
from market_data.loading import build_tick_books, run_pipeline
from simulation.environment.candidate_geometry_observation import _source_zone
from simulation.environment.trading_environment_factory import configured_min_sl_points
from trading.orders import pattern_allowed, pattern_context, validate_trade_patterns
from training.setup.environments import strategy_from_cfg

ROOT = repository_root(__file__)
DRIFT_MINUTES = (5, 15, 60)
_STATE: dict[str, Any] = {}


def _registered_mapping_resolver(
    *,
    registry_root: Path,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    mapping_set_id: str,
    bar_grid: pd.DatetimeIndex,
) -> Callable[[CandidateProposal], CandidateOutcomeHorizonMapping]:
    """Build the exact registered resolver for one study context and full grid."""

    def resolve(proposal: CandidateProposal) -> CandidateOutcomeHorizonMapping:
        return resolve_registered_horizon_mapping(
            registry_root=registry_root,
            study_id=study_id,
            run_id=run_id,
            dataset_id=dataset_id,
            protocol_sha256=protocol_sha256,
            mapping_set_id=mapping_set_id,
            proposal=proposal,
            bar_grid=bar_grid,
        )

    return resolve


def _load_train_inputs(cfg: DictConfig, feature_cache: Path) -> dict[str, Any]:
    """Load bars, features, and ticks that end at the train split.

    Raises:
        RuntimeError: If the TickBook for a symbol is unavailable or empty.
    """
    end_date = str(cfg.data.split.train_end)
    end = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    bars = run_pipeline(cfg)[str(cfg.data.primary)]["M1"].sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    end = end.tz_localize(pd.DatetimeIndex(bars.index).tz)
    bars = bars[bars.index < end]
    features = pd.read_parquet(feature_cache, filters=[("datetime", "<", end)])
    features = features.reindex(bars.index)

    tick_cfg = cfg.copy()
    tick_cfg.data.datasets.training.end_date = end_date
    symbol = str(cfg.data.primary)
    book = build_tick_books(tick_cfg, symbols=[symbol], datasets=["training"])[symbol]
    if book is None or not len(book):
        raise RuntimeError(f"TickBook unavailable for {symbol}")
    features = attach_policy_market_context(
        bars,
        features,
        book,
        schedule_path=Path(str(cfg.data.session_schedule_file)),
        session_tz=cfg.data.get("session_timezone"),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    )
    return {"bars": bars, "features": features, "book": book}


def _prepare_state(
    cfg: DictConfig,
    inputs: dict[str, Any],
    seed: int,
    multipliers: Any,
    horizon_mapping_resolver: Callable[[CandidateProposal], CandidateOutcomeHorizonMapping],
) -> None:
    """Precompute the arrays shared with forked session workers."""
    bars, features, book = inputs["bars"], inputs["features"], inputs["book"]
    index = pd.DatetimeIndex(bars.index)
    bars_utc = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    bar_ns = bars_utc.as_unit("ns").to_numpy(dtype="datetime64[ns]").view("i8")
    pattern_on = bool(cfg.env.get("trade_pattern_filter", False))
    _STATE["pattern_filter"] = (
        pattern_on,
        validate_trade_patterns(cfg.env.get("allowed_trade_patterns", ()) or ()),
    )
    _STATE["pattern_context"] = (
        pattern_context(
            bars_utc,
            bars["high"].to_numpy(dtype=np.float64),
            bars["low"].to_numpy(dtype=np.float64),
            bars["close"].to_numpy(dtype=np.float64),
        )
        if pattern_on
        else (None, None)
    )

    active = np.zeros((len(features), TRADE_SETUP_CATEGORY_COUNT), dtype=bool)
    for cid, column in trade_setup_candidate_feature_columns():
        if column in features.columns:
            values = pd.to_numeric(features[column], errors="coerce").to_numpy(dtype=np.float64)
            active[:, cid] = np.isfinite(values) & (values > 0.0)

    ny = bars["session"].astype(str).str.lower().eq("ny").to_numpy()
    train = np.asarray(
        (bars_utc >= pd.Timestamp(str(cfg.data.split.train_start), tz="UTC"))
        & (bars_utc < pd.Timestamp(str(cfg.data.split.train_end), tz="UTC") + pd.Timedelta(days=1))
    )
    session_ids = bars["session_id"].to_numpy()
    sessions: dict[Any, np.ndarray[Any, Any]] = {}
    for session_id in pd.unique(session_ids[ny & train]):
        sessions[session_id] = np.flatnonzero(ny & train & (session_ids == session_id))

    atr = pd.to_numeric(features["atr_5"], errors="coerce")
    env_ema = pd.to_numeric(features["ema_21"], errors="coerce").to_numpy(dtype=np.float64)
    ema = ema_indicator(bars["close"].astype(np.float64), 21).to_numpy(dtype=np.float64)
    reachable = max_tp_distance(
        bars,
        atr,
        session_tz=cfg.data.get("session_timezone"),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    )
    strategy, _, _ = strategy_from_cfg(cfg)
    _STATE.update(
        cfg=cfg,
        bars=bars,
        features=features,
        book=book,
        horizon_mapping_resolver=horizon_mapping_resolver,
        bar_grid=bars_utc,
        bars_utc=bars_utc,
        bar_ns=bar_ns,
        active=active,
        sessions=sessions,
        atr=atr.to_numpy(dtype=np.float64),
        ema=ema,
        env_ema=env_ema,
        env_ema_relative_gap=float(np.nanmedian(np.abs(env_ema - bars["close"]) / bars["close"])),
        reachable=reachable,
        strategy=strategy,
        seed=seed,
        multipliers=tuple(float(v) for v in multipliers),
        scenarios=expectancy.cost_scenarios(multipliers),
        observed_until=pd.Timestamp(int(book._ts[-1]), unit="ns", tz="UTC"),
    )


def _mid_at(book: Any, when_ns: int) -> float:
    """Mid of the first quote at or after ``when_ns``, else the last quote."""
    i = min(int(np.searchsorted(book._ts, when_ns, side="left")), len(book._ts) - 1)
    return float(book._bid[i] + book._ask[i]) / 2.0


def _replay_kwargs(session_close: pd.Timestamp, proposal: CandidateProposal) -> dict[str, Any]:
    cfg = _STATE["cfg"]
    return {
        "observed_until": _STATE["observed_until"],
        "horizon_mapping": _STATE["horizon_mapping_resolver"](proposal),
        "bar_grid": _STATE["bar_grid"],
        "session_close": session_close,
        "slippage_points": float(cfg.costs.slippage_points),
        "commission_per_lot": float(cfg.costs.commission_per_lot),
        "contract_size": float(cfg.account.contract_size),
        "max_quote_wait_ms": int(cfg.execution.get("max_tick_quote_wait_ms", 5000)),
        "execution_seed": _STATE["seed"],
    }


def _order_rows(
    proposal: CandidateProposal,
    session_close: pd.Timestamp,
    ema_exits: dict[str, expectancy.SessionBars],
    ema_available: bool,
    base: dict[str, Any],
) -> list[dict[str, Any]]:
    """Replay one placed order under every scenario and exit mode."""
    cfg = _STATE["cfg"]
    book = _STATE["book"]
    kwargs = _replay_kwargs(session_close, proposal)
    runner = float(cfg.env.ema_runner_fraction)
    outcomes = {
        s.name: expectancy.replay_scenario(proposal, book, s, **kwargs) for s in _STATE["scenarios"]
    }
    net = outcomes[expectancy.net_name(1.0)]
    structural = {
        f"{name}_r": expectancy.order_r(proposal, outcome) for name, outcome in outcomes.items()
    }
    rows = [
        {
            **base,
            **structural,
            "exit_mode": "structural",
            "status": net.status,
            "exit_reason": net.exit_reason,
            "unresolved_reason": net.unresolved_reason,
        }
    ]
    if ema_available and cfg.env.allow_ema_exit:
        for exit_mode, session_bars in ema_exits.items():
            values = {
                f"{s.name}_r": expectancy.ema_runner_net_r(
                    proposal,
                    outcomes[s.name],
                    book,
                    session_bars,
                    s,
                    runner_fraction=runner,
                    session_close=session_close,
                    slippage_points=kwargs["slippage_points"],
                    commission_per_lot=kwargs["commission_per_lot"],
                    contract_size=kwargs["contract_size"],
                )
                for s in _STATE["scenarios"]
            }
            rows.append(
                {
                    **base,
                    **values,
                    "exit_mode": exit_mode,
                    "status": net.status,
                    "exit_reason": net.exit_reason,
                    "unresolved_reason": net.unresolved_reason,
                }
            )
    return rows


def _process_session(session_id: Any) -> dict[str, Any]:
    """Enumerate and replay every train candidate of one NY session."""
    cfg, bars, features, book = (_STATE[k] for k in ("cfg", "bars", "features", "book"))
    bars_utc, bar_ns, active = (_STATE[k] for k in ("bars_utc", "bar_ns", "active"))
    pattern_on, patterns = _STATE["pattern_filter"]
    h1_trend, atr_m15 = _STATE["pattern_context"]
    indices = _STATE["sessions"][session_id]
    point = float(cfg.costs.point_size)
    max_wait_ms = int(cfg.execution.get("max_tick_quote_wait_ms", 5000))
    ttl = pd.Timedelta(minutes=int(cfg.execution.get("limit_order_max_ttl_bars", 60)))
    rr = tuple(float(v) for v in cfg.risk.get("rr_range", (1.0, 5.0)))
    targets = tuple(str(v) for v in cfg.risk.get("target_timeframes", ("M5", "M15", "H1")))
    session_close = bars_utc[indices[-1]] + pd.Timedelta(minutes=1)
    ema_exits = {
        exit_mode: expectancy.SessionBars(
            start_ns=bar_ns[indices],
            high=bars["high"].to_numpy(dtype=np.float64)[indices],
            low=bars["low"].to_numpy(dtype=np.float64)[indices],
            close=bars["close"].to_numpy(dtype=np.float64)[indices],
            ema=_STATE[key][indices],
        )
        for exit_mode, key in (("ema_21", "ema"), ("ema_21_as_env", "env_ema"))
    }
    candidates = {c.candidate_id: c for c in TRADE_SETUP_CANDIDATES if not c.is_no_trade}
    seen: set[tuple[str, int, str]] = set()
    rows: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    parity = {"checked": 0, "mismatched": 0}
    skipped = {"no_quote": 0, "after_close": 0}

    for bar_idx in indices[active[indices, 1:].any(axis=1)]:
        if bar_idx + 1 >= len(bars):
            continue
        fill_ts = bars_utc[bar_idx + 1]
        event = book.execution_quote_event_at(fill_ts)
        if event is None or (event[0] - fill_ts).total_seconds() * 1000.0 > max_wait_ms:
            skipped["no_quote"] += 1
            continue
        quote_ts, bid, ask = event
        valid_ts = max(fill_ts, quote_ts)
        if valid_ts >= session_close - pd.Timedelta(minutes=1):
            skipped["after_close"] += 1
            continue
        row = features.iloc[bar_idx]
        atr = _STATE["atr"][bar_idx]
        atr = float(atr) if np.isfinite(atr) and atr > 0.0 else 0.0
        min_dist = max(
            configured_min_sl_points(cfg),
            float(cfg.risk.get("min_sl_atr_mult", 0.5)) * atr,
        )
        raw_reach = _STATE["reachable"].iloc[bar_idx]
        reach = float(raw_reach) if np.isfinite(raw_reach) and raw_reach > 0.0 else float("inf")
        ema_available = bool(np.isfinite(_STATE["env_ema"][bar_idx]))

        for cid in np.flatnonzero(active[bar_idx]):
            if int(cid) not in candidates:
                continue
            cand = candidates[int(cid)]
            key = (str(cand.idea), int(cand.direction), f"{cand.setup_timeframe}:{bar_idx // 5}")
            if key in seen:
                continue

            def _geometry(
                price: float,
                _cand: Any = cand,
                _row: Any = row,
                _min_dist: float = min_dist,
                _reach: float = reach,
            ) -> Any:
                return expectancy.candidate_geometry(
                    _STATE["strategy"],
                    _cand,
                    price,
                    _row,
                    min_dist=_min_dist,
                    buffer_pts=float(cfg.env.get("sl_buffer_pts", 0.0)),
                    max_tp_distance=_reach,
                    rr_bounds=(rr[0], rr[1]),
                    target_timeframes=targets,
                    price_increment=point,
                    target_front_run_pts=float(cfg.risk.get("target_front_run_pts", 0.0)),
                )

            proposals = build_decision_proposals(
                cand,
                source_event_id=f"{cand.idea}:{cand.setup_timeframe}:{bar_idx}",
                signal_confirmed_at=bars_utc[bar_idx].isoformat(),
                quote_observed_at=quote_ts.isoformat(),
                valid_from=valid_ts.isoformat(),
                expires_at=(valid_ts + pd.Timedelta(milliseconds=max_wait_ms)).isoformat(),
                bid=float(bid),
                ask=float(ask),
                price_increment=point,
                max_wait_seconds=max_wait_ms / 1000.0,
                geometry_for_entry=_geometry,
                source_zone=_source_zone(row, cand),
                include_market=True,
                current_session=str(bars["session"].iloc[bar_idx]),
            )
            market = next((p for p in proposals if p.entry_type == "market"), None)
            if market is None:
                continue
            seen.add(key)
            event_id = f"{cid}:{bar_idx}"
            base = {
                "event_id": event_id,
                "session": str(session_id),
                "candidate_id": int(cid),
                "setup_family": str(cand.idea),
                "source_timeframe": str(cand.setup_timeframe),
                "direction": int(cand.direction),
                "decision_at": bars_utc[bar_idx].isoformat(),
            }
            for proposal in proposals:
                if proposal.entry_type == "limit":
                    expiry = min(valid_ts + ttl, session_close - pd.Timedelta(minutes=1))
                    proposal = expectancy.limit_proposal(proposal, expiry.isoformat())
                assert proposal.selected_stop_choice and proposal.selected_target_choice
                entry = float(proposal.proposed_entry_price)
                stop = float(proposal.selected_stop_choice[1])
                if pattern_on and not pattern_allowed(
                    patterns,
                    setup=str(cand.idea),
                    timeframe=str(cand.setup_timeframe),
                    direction=int(cand.direction),
                    time=bars_utc[bar_idx],
                    h1_trend=float(h1_trend[bar_idx]),
                    stop_distance=abs(entry - stop),
                    atr_m15=float(atr_m15[bar_idx]),
                ):
                    continue
                order_base = {
                    **base,
                    "proposal_id": proposal.proposal_id,
                    "entry_type": proposal.entry_type,
                    "stop_points": abs(entry - stop),
                    "planned_rr": abs(float(proposal.selected_target_choice[1]) - entry)
                    / abs(entry - stop),
                    "spread_points": float(ask - bid),
                }
                orders = _order_rows(proposal, session_close, ema_exits, ema_available, order_base)
                if proposal.entry_type == "market":
                    _add_market_diagnostics(
                        proposal, orders[0], drift, parity, fill_ts, session_close, len(rows)
                    )
                rows.extend(orders)
    return {"rows": rows, "drift": drift, "parity": parity, "skipped": skipped}


def _add_market_diagnostics(
    proposal: CandidateProposal,
    structural: dict[str, Any],
    drift: list[dict[str, Any]],
    parity: dict[str, int],
    fill_ts: pd.Timestamp,
    session_close: pd.Timestamp,
    ordinal: int,
) -> None:
    """Add the stage-1 horizon replay, exit-free drift, and a sampled replay check."""
    book = _STATE["book"]
    net = next(s for s in _STATE["scenarios"] if s.name == expectancy.net_name(1.0))
    kwargs = _replay_kwargs(session_close, proposal)
    stage1 = expectancy.replay_scenario(proposal, book, net, **{**kwargs, "session_close": None})
    structural["stage1_horizon_r"] = stage1.net_r

    start = pd.Timestamp(proposal.valid_from).value
    close_ns = (session_close - pd.Timedelta(minutes=1)).value
    entry = _mid_at(book, start)
    assert proposal.selected_stop_choice is not None
    risk = abs(entry - float(proposal.selected_stop_choice[1]))
    if risk > 0.0:
        record = {
            k: structural[k]
            for k in ("event_id", "session", "setup_family", "source_timeframe", "direction")
        }
        for minutes in DRIFT_MINUTES:
            when = min(start + minutes * 60_000_000_000, close_ns)
            record[f"drift_{minutes}m_r"] = (
                proposal.direction * (_mid_at(book, when) - entry) / risk
            )
        record["drift_close_r"] = proposal.direction * (_mid_at(book, close_ns) - entry) / risk
        drift.append(record)

    if ordinal % 200 == 0:
        assert proposal.selected_target_choice is not None
        full = replay_candidate_proposal(
            proposal,
            book,
            stop_choice=proposal.selected_stop_choice[0],
            target_choice=proposal.selected_target_choice[0],
            observed_until=kwargs["observed_until"],
            horizon_mapping=kwargs["horizon_mapping"],
            bar_grid=kwargs["bar_grid"],
            session_close_time=session_close,
            max_quote_wait_ms=kwargs["max_quote_wait_ms"],
            tick_fill_slippage_points=kwargs["slippage_points"],
            commission_per_lot=kwargs["commission_per_lot"],
            contract_size=kwargs["contract_size"],
            execution_seed=kwargs["execution_seed"],
        )
        pruned = expectancy.replay_scenario(proposal, book, net, **kwargs)
        parity["checked"] += 1
        parity["mismatched"] += int(full != pruned)


def _builder_parity(
    cfg: DictConfig, inputs: dict[str, Any], orders: pd.DataFrame, samples: int, seed: int
) -> dict[str, Any]:
    """Compare stage-1 horizon net R with the unmodified supervised-controls builder."""
    from research_tools.evaluation.evaluation.run_supervised_candidate_controls import (
        _build_candidate_samples,
    )

    records = _build_candidate_samples(
        cfg=cfg,
        bars=inputs["bars"],
        features=inputs["features"],
        tickbook=inputs["book"],
        b_columns=(),
        c_columns=(),
        max_samples_per_split=samples,
        seed=seed,
    )["records"]
    ours = orders[(orders["entry_type"] == "market") & (orders["exit_mode"] == "structural")]
    # Proposal ids differ because this run attaches source zones, so match on the event.
    lookup = {
        tuple(event_id.split(":")): value
        for event_id, value in zip(ours["event_id"], ours["stage1_horizon_r"], strict=True)
    }
    keys = [(str(r["candidate_id"]), r["source_event_id"].rsplit(":", 1)[1]) for r in records]
    both = [(lookup[k], r["net_r"]) for k, r in zip(keys, records, strict=True) if k in lookup]
    resolved = [(a, b) for a, b in both if pd.notna(a) and b is not None]
    return {
        "builder_records": len(records),
        "events_found": len(both),
        "resolved_in_both": len(resolved),
        "resolution_mismatches": sum(pd.notna(a) != (b is not None) for a, b in both),
        "max_abs_net_r_difference": max((abs(a - b) for a, b in resolved), default=None),
    }


def _group_means(frame: pd.DataFrame, keys: list[str], columns: list[str]) -> list[dict[str, Any]]:
    grouped = frame.groupby(keys, sort=True, observed=True)
    table = grouped[columns].mean()
    table["n_rows"] = grouped.size()
    return cast("list[dict[str, Any]]", table.reset_index().to_dict(orient="records"))


def _summaries(
    orders: pd.DataFrame, drift: pd.DataFrame, multipliers: tuple[float, ...]
) -> dict[str, Any]:
    """Pooled views used to attribute the largest drag."""
    pooled: dict[str, Any] = {
        name: expectancy.aggregate_cells(orders, multipliers, keys=keys).to_dict(orient="records")
        for name, keys in (
            ("by_entry_exit", ["entry_type", "exit_mode"]),
            ("by_family", ["setup_family", "entry_type", "exit_mode"]),
            ("by_timeframe", ["source_timeframe", "entry_type", "exit_mode"]),
        )
    }
    structural = orders[orders["exit_mode"] == "structural"]
    market = structural[structural["entry_type"] == "market"]
    limit = structural[structural["entry_type"] == "limit"]
    paired = market.merge(limit[["event_id", "status"]], on="event_id", suffixes=("", "_limit"))
    pooled["limit_adverse_selection"] = {
        status: {
            "n": int(len(group)),
            "market_gross_r": float(group["gross_r"].mean()),
            "market_net_r": float(group["net_1_r"].mean()),
        }
        for status, group in paired.groupby("status_limit")
    }
    columns = [c for c in drift.columns if c.startswith("drift_")]
    pooled["drift_pooled"] = {c: float(drift[c].mean()) for c in columns}
    pooled["drift_by_family"] = _group_means(drift, ["setup_family"], columns)
    pooled["exit_reason_share_market_structural"] = (
        market["exit_reason"].value_counts(normalize=True).to_dict()
    )
    pooled["stage1_horizon_mean_net_r"] = float(market["stage1_horizon_r"].mean())
    pooled["unresolved_reasons"] = orders["unresolved_reason"].value_counts().to_dict()
    pooled["stop_points_quantiles"] = (
        market["stop_points"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()
    )
    return pooled


def main(
    argv: list[str] | None = None,
    *,
    horizon_mapping_resolver: Callable[[CandidateProposal], CandidateOutcomeHorizonMapping]
    | None = None,
) -> int:
    """Write the train-split expectancy decomposition and gate artifacts.

    Args:
        argv: Command-line arguments without the program name. ``None`` parses ``sys.argv[1:]``.
        horizon_mapping_resolver: Registry lookup returning a proposal-bound horizon mapping.

    Returns:
        Process exit status (``int``). ``0`` after the identity, orders, drift, cells, gate, and summary artifacts are written under a new ``setup_expectancy_*`` directory in ``--output-root``.
    """
    parser = argparse.ArgumentParser(description="Train-split setup expectancy decomposition.")
    parser.add_argument("--resolved-configs", type=Path, required=True)
    parser.add_argument("--variant", required=True, help="Key under 'variants'")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--builder-parity-samples", type=int, default=1000)
    parser.add_argument("--max-sessions", type=int, default=None, help="Smoke runs only")
    parser.add_argument("--registry-root", type=Path)
    parser.add_argument("--study-id")
    parser.add_argument("--run-id")
    parser.add_argument("--dataset-id")
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--horizon-mapping-set-id")
    args = parser.parse_args(argv)
    if horizon_mapping_resolver is None and any(
        value is None
        for value in (
            args.registry_root,
            args.study_id,
            args.run_id,
            args.dataset_id,
            args.protocol_sha256,
            args.horizon_mapping_set_id,
        )
    ):
        raise ValueError("registered horizon mapping set and exact registry context are required")

    resolved = json.loads(args.resolved_configs.read_text())["variants"][args.variant]
    cfg = OmegaConf.create(resolved["cfg"])
    gate_cfg = load_config().evaluation.candidate_expectancy
    multipliers = tuple(float(v) for v in gate_cfg.cost_multipliers)

    identity = {
        "variant": args.variant,
        "resolved_configs": str(args.resolved_configs),
        "resolved_configs_sha256": file_sha256(args.resolved_configs),
        "feature_cache": str(args.feature_cache),
        "feature_cache_sha256": file_sha256(args.feature_cache),
        "split": "train",
        "train_start": str(cfg.data.split.train_start),
        "train_end": str(cfg.data.split.train_end),
        "horizon_mapping_set_id": args.horizon_mapping_set_id,
        "gate": OmegaConf.to_container(gate_cfg),
        "seed": args.seed,
        "max_sessions": args.max_sessions,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "code_sha256": {
            str(path): file_sha256(ROOT / path)
            for path in (
                Path("evaluation/candidate_expectancy.py"),
                Path("evaluation/candidate_execution.py"),
                Path("evaluation/candidate_proposals.py"),
                Path("research_tools/evaluation/evaluation/run_candidate_expectancy.py"),
            )
        },
    }
    scratch = args.output_root / "_identity.json"
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(scratch, identity)
    run_id = f"setup_expectancy_{file_sha256(scratch)[:16]}"
    scratch.unlink()
    out_dir = args.output_root / run_id
    out_dir.mkdir(exist_ok=False)

    inputs = _load_train_inputs(cfg, args.feature_cache)
    if horizon_mapping_resolver is None:
        horizon_mapping_resolver = _registered_mapping_resolver(
            registry_root=args.registry_root,
            study_id=args.study_id,
            run_id=args.run_id,
            dataset_id=args.dataset_id,
            protocol_sha256=args.protocol_sha256,
            mapping_set_id=args.horizon_mapping_set_id,
            bar_grid=pd.DatetimeIndex(inputs["bars"].index),
        )
    _prepare_state(cfg, inputs, args.seed, multipliers, horizon_mapping_resolver)
    book, bars = inputs["book"], inputs["bars"]
    identity.update(
        run_id=run_id,
        generated_at_utc=datetime.now(UTC).isoformat(),
        bars_first=str(bars.index[0]),
        bars_last=str(bars.index[-1]),
        tick_count=len(book),
        tick_last_utc=_STATE["observed_until"].isoformat(),
    )
    write_json_atomic(out_dir / "input_identity.json", identity)

    session_ids = list(_STATE["sessions"])[: args.max_sessions]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        results = []
        for done, result in enumerate(pool.imap(_process_session, session_ids), start=1):
            results.append(result)
            print(f"session {done}/{len(session_ids)} rows={len(result['rows'])}", flush=True)

    orders = pd.DataFrame([row for result in results for row in result["rows"]])
    drift = pd.DataFrame([row for result in results for row in result["drift"]])
    orders.to_parquet(out_dir / "orders.parquet", index=False)
    drift.to_parquet(out_dir / "drift.parquet", index=False)
    cells = expectancy.aggregate_cells(orders, multipliers)
    cells.to_csv(out_dir / "cells.csv", index=False)
    gate = expectancy.evaluate_expectancy_gate(
        cells,
        min_cell_n=int(gate_cfg.min_cell_n),
        stress_multiplier=float(gate_cfg.stress_multiplier),
    )
    write_json_atomic(out_dir / "gate.json", gate)

    summary = _summaries(orders, drift, multipliers)
    summary["env_ema_21_median_relative_gap_to_close"] = _STATE["env_ema_relative_gap"]
    summary["n_sessions"] = len(session_ids)
    summary["n_events"] = int(orders["event_id"].nunique())
    summary["skipped_bars"] = {
        k: sum(r["skipped"][k] for r in results) for k in results[0]["skipped"]
    }
    summary["pruned_replay_parity"] = {
        k: sum(r["parity"][k] for r in results) for k in results[0]["parity"]
    }
    if args.builder_parity_samples:
        summary["stage1_builder_parity"] = _builder_parity(
            cfg, inputs, orders, args.builder_parity_samples, args.seed
        )
    write_json_atomic(out_dir / "summary.json", summary)
    print(f"{gate['verdict']} {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
