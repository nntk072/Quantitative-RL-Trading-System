"""Run backtester with a random / placeholder policy.

Usage
-----
    cd Quantitative-RL-Trading-System
    python -m training.runner.backtest
    python -m training.runner.backtest env.obs_window=30 --seed=42
    python -m training.runner.backtest --no-save
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import argparse
import logging
import random
from typing import Any, cast

import numpy as np
import pandas as pd

from configuration import load_config
from evaluation import PerformanceMetrics, account_path_metric_inputs, calculate_metrics
from evaluation.period_role import evaluation_input_end, evaluation_period_start
from evaluation.reporting.run_artifact_writer import save_run
from evaluation.reporting.run_summary import ratio_metric_display
from market_data.loading import build_tick_books, run_pipeline
from market_data.news.guard import news_guard_config
from market_data.splits.definitions import (
    get_split_config,
    get_train_start_config,
    split_bars,
    split_train_test,
)
from simulation.backtest import run_backtest
from simulation.environment.trading_environment_factory import cost_model, eval_guardrail_kwargs
from trading.policy import TradingPolicyConfig, resolve_trading_policy
from trading.risk import RiskDailyPnlBasis
from training.runner.feature_preparation import build_split_scoped_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _random_policy(obs: np.ndarray[Any, Any]) -> int:
    """Return a uniformly random action from -1 (short), 0 (hold), and +1 (long).

    Args:
        obs: Observation vector; it is not used.

    Returns:
        The sampled action.
    """
    return random.choice([-1, 0, 1])


def _configured_backtest_policy(cfg: Any) -> TradingPolicyConfig:
    """Resolve the configured trading policy for a backtest and require an explicit daily PnL basis.

    Args:
        cfg: Resolved run configuration containing trading-policy settings.

    Returns:
        The validated trading policy.

    Raises:
        ValueError: When the resolved policy does not define a daily PnL basis.
    """
    policy = resolve_trading_policy(cfg)
    if policy.daily_pnl_basis is None:
        raise ValueError("resolved trading policy must define a daily PnL basis")
    return policy


def main() -> None:
    """Run a configured policy backtest and write evaluation artifacts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-save", action="store_true", help="Skip saving artifacts")
    parser.add_argument("--out", default="outputs", help="Base output directory")
    parser.add_argument("--verified-input-manifest")
    parser.add_argument("--verified-input-sha256")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_config(args.overrides)
    if cfg.get("features", {}).get("expressions"):
        from configuration.paths import repository_root
        from evaluation.promoted_feature_admission import verify_promoted_bindings

        verify_promoted_bindings(
            repository_root(__file__),
            cfg,
            manifest_path=args.verified_input_manifest,
            manifest_sha256=args.verified_input_sha256,
        )
    trading_policy = _configured_backtest_policy(cfg)
    daily_pnl_basis = cast(RiskDailyPnlBasis, trading_policy.daily_pnl_basis)
    input_end = evaluation_input_end(cfg)
    data = run_pipeline(
        cfg,
        force=args.force,
        **({"end_inclusive": input_end} if input_end is not None else {}),
    )

    primary_sym = cfg.data.primary
    secondary_sym = cfg.data.secondary
    primary_m1 = data[primary_sym]["M1"]
    secondary_m1 = data.get(secondary_sym, {}).get("M1")
    if cfg.get("features", {}).get("expressions"):
        verify_promoted_bindings(
            repository_root(__file__),
            cfg,
            manifest_path=args.verified_input_manifest,
            manifest_sha256=args.verified_input_sha256,
            bars=data[primary_sym],
        )

    train_end, test_start = get_split_config(cfg)
    evaluation_start = evaluation_period_start(cfg) or test_start
    train_start = get_train_start_config(cfg)
    features = build_split_scoped_features(
        primary_m1,
        secondary=secondary_m1,
        timeframe_bars=data[primary_sym],
        secondary_timeframe_bars=data.get(secondary_sym),
        cfg=cfg,
        train_end=train_end,
        train_start=train_start,
        cache_dir=Path(cfg.data.cache_dir),
        symbol=str(primary_sym),
        force=args.force,
    )
    train_bars, test_bars, train_feat, test_feat = split_train_test(
        primary_m1, features, train_end, evaluation_start, train_start
    )
    train_sec = test_sec = None
    if secondary_m1 is not None and not secondary_m1.empty:
        train_sec, test_sec = split_bars(secondary_m1, train_end, evaluation_start, train_start)
    log.info(
        "Split: train=%d bars (≤%s)  test=%d bars (≥%s)",
        len(train_bars),
        train_end,
        len(test_bars),
        test_start,
    )

    tick_books = build_tick_books(
        cfg,
        force=args.force,
        **({"end_inclusive": input_end} if input_end is not None else {}),
    )
    primary_ticks = tick_books.get(cfg.data.primary)
    train_ticks = (
        primary_ticks.slice(
            pd.Timestamp("2000-01-01", tz=cfg.data.tz),
            pd.Timestamp(train_end + " 23:59:59", tz=cfg.data.tz),
        )
        if primary_ticks is not None
        else None
    )
    test_ticks = (
        primary_ticks.slice(
            pd.Timestamp(evaluation_start + " 00:00:00", tz=cfg.data.tz),
            pd.Timestamp("2099-01-01", tz=cfg.data.tz),
        )
        if primary_ticks is not None
        else None
    )

    max_loss_per_trade = None
    take_profit_per_trade = None
    try:
        max_loss_per_trade = cfg.backtest.validation.max_loss_per_trade_usd
        take_profit_per_trade = cfg.backtest.validation.take_profit_per_trade_usd
    except Exception:
        pass
    if trading_policy.repeated_payout:
        policy_risk_cap = trading_policy.operating_balance * trading_policy.max_agent_risk_frac
        max_loss_per_trade = (
            policy_risk_cap
            if max_loss_per_trade is None
            else min(float(max_loss_per_trade), policy_risk_cap)
        )
        take_profit_per_trade = None

    def _run(
        bars: pd.DataFrame,
        feats: pd.DataFrame,
        ticks: Any,
        label: str,
    ) -> tuple[dict[str, Any], PerformanceMetrics]:
        """Run one backtest episode on the given bars, features, and tick books.

        Args:
            bars: Market bars for the episode.
            feats: Feature frame aligned with ``bars``.
            ticks: Tick books for bid/ask fill execution, or ``None``.
            label: Label recorded with the result.

        Returns:
            The episode result mapping and its performance metrics.
        """
        log.info("Running backtest [%s] seed=%d …", label, args.seed)
        result = run_backtest(
            bars=bars,
            features=feats,
            observation_feature_allowlist=cfg.env.get("observation_feature_allowlist"),
            reachable_r_validity_mask=bool(cfg.env.get("reachable_r_validity_mask", False)),
            record_decision_snapshots=bool(cfg.evaluation.get("record_decision_snapshots", False)),
            policy=_random_policy,
            asset_class=str(cfg.data.get("asset_class", "non_futures")),
            obs_window=cfg.env.obs_window,
            cost_model=cost_model(cfg),
            initial_balance=cfg.account.initial_balance,
            guardrail_kwargs=eval_guardrail_kwargs(cfg),
            news_guard=news_guard_config(cfg.execution.get("news_spike_guard")),
            max_loss_per_trade_usd=max_loss_per_trade,
            take_profit_per_trade_usd=take_profit_per_trade,
            eod_risk=dict(cfg.env.get("eod_risk", {})),
            sl_mode=str(cfg.risk.get("sl_mode", "fixed")),
            daily_pnl_basis=daily_pnl_basis,
            trading_policy=trading_policy,
            use_structure_sl_tp=trading_policy.repeated_payout,
            risk_frac=(
                trading_policy.max_agent_risk_frac
                if trading_policy.repeated_payout
                else float(cfg.risk.default_risk_frac)
            ),
            rr_ratio=float(cfg.risk.rr_ratio_default),
            swing_buffer_pts=float(cfg.risk.swing_buffer_pts),
            sl_buffer_pts=float(cfg.env.get("sl_buffer_pts", 0.0)),
            min_lot=float(cfg.risk.min_lot),
            max_lot=float(cfg.risk.max_lot),
            lot_step=float(cfg.risk.get("lot_step", 0.01)),
            contract_size=float(cfg.account.contract_size),
            tickbook=ticks,
            tick_execution_required=bool(cfg.costs.use_tick_execution),
            server_side_protective_orders=bool(
                cfg.execution.get("server_side_protective_orders", False)
            ),
            fill_latency_bars=cfg.execution.get("fill_latency_bars", 0),
            randomized_fill_latency_ms=cfg.execution.randomized_fill_latency_ms,
            max_tick_quote_wait_ms=cfg.execution.max_tick_quote_wait_ms,
            execution_seed=args.seed,
            open_manipulation_bars=int(cfg.env.get("open_manipulation_bars", 10)),
            session_timezone=str(cfg.session.tz),
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        )
        result["initial_balance"] = cfg.account.initial_balance
        metric_equity = (
            result["total_economic_value_curve"]
            if trading_policy.repeated_payout
            else result["equity"]
        )
        m = calculate_metrics(
            metric_equity,
            trades=result["trades"],
            n_sessions=result.get("n_sessions", 1),
            n_breach_sessions=result.get("n_breach_sessions", 0),
            initial_balance=float(cfg.account.initial_balance),
            **account_path_metric_inputs(result),
        )
        log.info(
            "[%s] Sharpe=%s  MaxDD=%.2f%%  Trades=%d  Breaches=%d/%d  Return=%.2f%%",
            label,
            ratio_metric_display(m, "sharpe"),
            m.max_drawdown * 100,
            m.n_trades,
            result.get("n_breach_sessions", 0),
            result.get("n_sessions", 1),
            m.total_return_pct,
        )
        return result, m

    train_result, train_m = _run(train_bars, train_feat, train_ticks, "training")
    test_result, test_m = _run(test_bars, test_feat, test_ticks, "testing")

    if not args.no_save:
        run_dir = save_run(
            out_dir=args.out,
            name=f"random_seed{args.seed}",
            train_result=train_result,
            train_metrics=train_m,
            train_bars=train_bars,
            test_result=test_result,
            test_metrics=test_m,
            test_bars=test_bars,
            train_secondary=train_sec,
            test_secondary=test_sec,
            cfg=cfg,
        )
        log.info("Artifacts saved to %s", run_dir)


if __name__ == "__main__":
    main()
