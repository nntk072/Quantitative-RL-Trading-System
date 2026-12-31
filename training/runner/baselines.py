"""Run backtester with baseline strategies (MACD, EMA, RSI, etc.).

These baselines use structure-aware SL/TP sizing to validate engine and charts
before RL training. Helps verify hold times and lot sizes are realistic.

Usage
-----
    cd Quantitative-RL-Trading-System
    python -m training.runner.baselines --strategy macd
    python -m training.runner.baselines --strategy ema --seed 42
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import argparse
import logging

import numpy as np
import pandas as pd

from configuration import load_config
from evaluation import PerformanceMetrics, account_path_metric_inputs, calculate_metrics
from evaluation.period_role import evaluation_input_end, evaluation_period_start
from evaluation.reporting.run_artifact_writer import save_run
from evaluation.reporting.run_summary import ratio_metric_display
from market_data.loading import build_tick_books, run_pipeline
from market_data.loading.ticks import TickBook
from market_data.splits.definitions import (
    get_split_config,
    get_train_start_config,
    inclusive_date_exclusive_end,
    split_bars,
    split_train_test,
)
from simulation.backtest import run_backtest
from simulation.environment.trading_environment_factory import cost_model, eval_guardrail_kwargs
from trading.baselines import ema_crossover, macd_ema50_baseline, rsi_mean_reversion
from trading.policy import resolve_trading_policy
from trading.risk import RiskDailyPnlBasis
from training.runner.feature_preparation import build_split_scoped_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _macd_policy(obs: np.ndarray[Any, Any]) -> int:
    """Return flat (``0``) for any bar. Registry placeholder; ``main`` replaces it with the precomputed MACD policy.

    Args:
        obs: Observation window; not read.

    Returns:
        ``0``.
    """
    return 0


def _make_indexed_policy(
    actions_series: pd.Series, obs_window: int
) -> Callable[[np.ndarray[Any, Any]], int]:
    """Build a stateful policy that returns the precomputed action for the current absolute bar index.

    The first call corresponds to absolute bar index ``obs_window``, because the engine calls
    ``policy(obs)`` with ``obs = feat_array[i - obs_window : i]``.

    Args:
        actions_series: Precomputed actions indexed by bar position.
        obs_window: Observation window length used by the engine.

    Returns:
        A policy callable that maps each observation to the action for its bar.
    """
    state = {"i": obs_window}

    def policy(obs: np.ndarray[Any, Any]) -> int:
        """Return the precomputed action for the current absolute bar index.

        Args:
            obs: Observation window; not read.

        Returns:
            The precomputed action for the current bar.
        """
        i = state["i"]
        action = int(actions_series.iloc[i]) if i < len(actions_series) else 0
        state["i"] += 1
        return action

    return policy


def _ema_policy(obs: np.ndarray[Any, Any]) -> int:
    """Return flat (``0``) for any bar. Registry placeholder; ``main`` wires in the indexed EMA crossover policy.

    Args:
        obs: Observation window; not read.

    Returns:
        ``0``.
    """
    return 0


def _rsi_policy(obs: np.ndarray[Any, Any]) -> int:
    """Return flat (``0``) for any bar. Registry placeholder; ``main`` wires in the indexed RSI policy.

    Args:
        obs: Observation window; not read.

    Returns:
        ``0``.
    """
    return 0


STRATEGIES = {
    "macd": _macd_policy,
    "ema": _ema_policy,
    "rsi": _rsi_policy,
}


def main() -> None:
    """Run the selected baseline strategy over the train and test market splits.

    For the MACD baseline, actions are ``+1`` long, ``-1`` short, ``0`` hold, and ``2`` exit (passed as ``exit_action``).

    Raises:
        ValueError: When the resolved trading policy does not define a daily PnL basis.
    """
    parser = argparse.ArgumentParser(description="Run baseline strategy backtests.")
    parser.add_argument(
        "--strategy",
        choices=list(STRATEGIES.keys()),
        default="macd",
        help="Baseline strategy to use",
    )
    parser.add_argument("overrides", nargs="*", help="Config overrides (OmegaConf syntax)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--force", action="store_true", help="Force data pipeline rerun")
    parser.add_argument("--no-save", action="store_true", help="Skip saving artifacts")
    parser.add_argument("--out", default="outputs", help="Base output directory")
    parser.add_argument("--verified-input-manifest")
    parser.add_argument("--verified-input-sha256")
    parser.add_argument(
        "--use-structure-sl-tp",
        action="store_true",
        help="Use structure-aware SL/TP instead of fixed USD stops",
    )
    args = parser.parse_args()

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
    development_only = cfg.evaluation.get("development_only", False) is True
    input_end = evaluation_input_end(cfg)
    daily_pnl_basis_value = resolve_trading_policy(cfg).daily_pnl_basis
    if daily_pnl_basis_value is None:
        raise ValueError("resolved trading policy must define a daily PnL basis")
    daily_pnl_basis = cast(RiskDailyPnlBasis, daily_pnl_basis_value)
    primary_sym = cfg.data.primary
    secondary_sym = cfg.data.secondary
    train_end, test_start = get_split_config(cfg)
    evaluation_start = evaluation_period_start(cfg) or test_start
    train_start = get_train_start_config(cfg)
    data = run_pipeline(
        cfg,
        force=args.force,
        **({"end_inclusive": input_end} if input_end is not None else {}),
    )
    if development_only:
        data[primary_sym] = {
            timeframe: split_bars(bars, train_end=train_end)[0]
            for timeframe, bars in data[primary_sym].items()
        }
        if secondary_sym in data:
            data[secondary_sym] = {
                timeframe: split_bars(bars, train_end=train_end)[0]
                for timeframe, bars in data[secondary_sym].items()
            }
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

    cache_dir = Path(cfg.data.cache_dir)
    features = build_split_scoped_features(
        primary_m1,
        secondary=secondary_m1,
        timeframe_bars=data[primary_sym],
        secondary_timeframe_bars=data.get(secondary_sym),
        cfg=cfg,
        train_end=train_end,
        train_start=train_start,
        cache_dir=cache_dir,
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
            inclusive_date_exclusive_end(train_end, str(cfg.data.tz)),
        )
        if primary_ticks is not None
        else None
    )
    test_ticks = (
        primary_ticks.slice(
            pd.Timestamp(test_start + " 00:00:00", tz=cfg.data.tz),
            pd.Timestamp("2099-01-01", tz=cfg.data.tz),
        )
        if primary_ticks is not None and not development_only
        else None
    )

    max_loss_per_trade = None
    risk_frac = 0.01
    rr_ratio = 2.0
    swing_buffer = 1.0
    try:
        max_loss_per_trade = cfg.backtest.validation.max_loss_per_trade_usd
        risk_frac = cfg.risk.default_risk_frac
        rr_ratio = cfg.risk.rr_ratio_default
        swing_buffer = cfg.risk.swing_buffer_pts
    except Exception:
        pass

    macd_train_actions = None
    macd_test_actions = None
    ema_train_actions = None
    ema_test_actions = None
    rsi_train_actions = None
    rsi_test_actions = None

    if args.strategy == "macd":
        macd_train_actions = macd_ema50_baseline(train_bars)
        if not development_only:
            macd_test_actions = macd_ema50_baseline(test_bars)

        max_loss_per_trade = None

        log.info(
            "MACD baseline: computed precomputed actions for %s split%s",
            "training" if development_only else "training and report-only test",
            "" if development_only else "s",
        )
    elif args.strategy == "ema":
        ema_train_actions = ema_crossover(train_bars, fast=9, slow=21)
        if not development_only:
            ema_test_actions = ema_crossover(test_bars, fast=9, slow=21)
        log.info(
            "EMA baseline: computed precomputed actions for %s split%s",
            "training" if development_only else "training and report-only test",
            "" if development_only else "s",
        )
    elif args.strategy == "rsi":
        rsi_train_actions = rsi_mean_reversion(train_bars, period=14)
        if not development_only:
            rsi_test_actions = rsi_mean_reversion(test_bars, period=14)
        log.info(
            "RSI baseline: computed precomputed actions for %s split%s",
            "training" if development_only else "training and report-only test",
            "" if development_only else "s",
        )

    def _create_macd_policy(
        actions_series: pd.Series | None, obs_window: int
    ) -> Callable[[np.ndarray[Any, Any]], int]:
        """Create a policy that returns the precomputed MACD action for each bar.

        The index starts at ``obs_window`` so that engine bar ``i`` maps to ``actions_series.iloc[i]``, not to
        ``actions_series.iloc[i - obs_window]``. This keeps MACD crosses aligned with the bars where they occur.

        Args:
            actions_series: Precomputed MACD actions for the split, or ``None``.
            obs_window: Observation window length used by the engine.

        Returns:
            A policy callable that maps each observation to the action for its bar.
        """
        state = {"i": obs_window}
        series = actions_series if actions_series is not None else pd.Series(dtype=float)

        def policy(obs: np.ndarray[Any, Any]) -> int:
            """Return the precomputed MACD action aligned to the absolute bar.

            Args:
                obs: Observation window; not read.

            Returns:
                The precomputed action for the current bar.
            """
            action = 0
            if state["i"] < len(series):
                action = int(series.iloc[state["i"]])
            state["i"] += 1
            return action

        return policy

    policy = STRATEGIES[args.strategy]

    train_precomputed_policy = None
    test_precomputed_policy = None
    if args.strategy == "macd":
        obs_window = cfg.env.obs_window if hasattr(cfg.env, "obs_window") else 60
        assert macd_train_actions is not None
        train_precomputed_policy = _create_macd_policy(macd_train_actions, obs_window)
        if macd_test_actions is not None:
            test_precomputed_policy = _create_macd_policy(macd_test_actions, obs_window)
    elif args.strategy == "ema":
        obs_window = cfg.env.obs_window if hasattr(cfg.env, "obs_window") else 60
        assert ema_train_actions is not None
        train_precomputed_policy = _make_indexed_policy(ema_train_actions, obs_window)
        if ema_test_actions is not None:
            test_precomputed_policy = _make_indexed_policy(ema_test_actions, obs_window)
    elif args.strategy == "rsi":
        obs_window = cfg.env.obs_window if hasattr(cfg.env, "obs_window") else 60
        assert rsi_train_actions is not None
        train_precomputed_policy = _make_indexed_policy(rsi_train_actions, obs_window)
        if rsi_test_actions is not None:
            test_precomputed_policy = _make_indexed_policy(rsi_test_actions, obs_window)

    def _run(
        bars: pd.DataFrame,
        feats: pd.DataFrame,
        ticks: TickBook | None,
        label: str,
        indexed_policy: Callable[[np.ndarray[Any, Any]], int] | None = None,
    ) -> tuple[dict[str, Any], PerformanceMetrics]:
        """Run one backtest over the given bars and return its result payload and performance metrics.

        Args:
            bars: Market bars for the split.
            feats: Feature frame aligned with ``bars``.
            ticks: Tick book for bid and ask fills, or ``None``.
            label: Split label used in log messages.
            indexed_policy: Precomputed indexed policy that overrides the strategy policy when given.

        Returns:
            ``(result, metrics)`` from the backtest run.
        """
        log.info("Running backtest [%s] strategy=%s …", label, args.strategy)

        # A precomputed indexed policy takes precedence over the STRATEGIES placeholder when one was built.
        run_policy = indexed_policy if indexed_policy is not None else policy

        result = run_backtest(
            bars=bars,
            features=feats,
            observation_feature_allowlist=cfg.env.get("observation_feature_allowlist"),
            reachable_r_validity_mask=bool(cfg.env.get("reachable_r_validity_mask", False)),
            record_decision_snapshots=bool(cfg.evaluation.get("record_decision_snapshots", False)),
            policy=run_policy,
            asset_class=str(cfg.data.get("asset_class", "non_futures")),
            obs_window=cfg.env.obs_window,
            cost_model=cost_model(cfg),
            initial_balance=cfg.account.initial_balance,
            guardrail_kwargs=eval_guardrail_kwargs(cfg),
            max_loss_per_trade_usd=max_loss_per_trade,
            eod_risk=dict(cfg.env.get("eod_risk", {})),
            daily_pnl_basis=daily_pnl_basis,
            trading_policy=(
                resolve_trading_policy(cfg)
                if str(cfg.trading_policy.daily_loss_reset_source) == "prague_midnight"
                else None
            ),
            tickbook=ticks,
            tick_execution_required=bool(cfg.costs.use_tick_execution),
            server_side_protective_orders=bool(
                cfg.execution.get("server_side_protective_orders", False)
            ),
            fill_latency_bars=cfg.execution.get("fill_latency_bars", 0),
            randomized_fill_latency_ms=float(cfg.execution.get("randomized_fill_latency_ms", 0.0)),
            max_tick_quote_wait_ms=int(cfg.execution.get("max_tick_quote_wait_ms", 60_000)),
            session_timezone=str(cfg.session.tz),
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            use_structure_sl_tp=False,
            risk_frac=risk_frac,
            rr_ratio=rr_ratio,
            swing_buffer_pts=swing_buffer,
            sl_mode=str(cfg.risk.get("sl_mode", "fixed")),
            sl_buffer_pts=float(cfg.env.get("sl_buffer_pts", 0.0)),
            min_lot=float(cfg.risk.min_lot),
            max_lot=float(cfg.risk.max_lot),
            lot_step=float(cfg.risk.get("lot_step", 0.01)),
            contract_size=cfg.account.contract_size,
            hold_on_zero=(args.strategy == "macd"),
            exit_action=2 if args.strategy == "macd" else None,
        )
        result["initial_balance"] = cfg.account.initial_balance
        m = calculate_metrics(
            result["equity"],
            trades=result["trades"],
            n_sessions=result.get("n_sessions", 1),
            n_breach_sessions=result.get("n_breach_sessions", 0),
            **account_path_metric_inputs(result),
        )
        log.info(
            "[%s] Sharpe=%s  MaxDD=%.2f%%  Trades=%d  Return=%.2f%%",
            label,
            ratio_metric_display(m, "sharpe"),
            m.max_drawdown * 100,
            m.n_trades,
            m.total_return_pct,
        )
        return result, m

    train_result, train_m = _run(
        train_bars, train_feat, train_ticks, "training", train_precomputed_policy
    )
    test_result = None
    test_m = None
    if not development_only:
        test_result, test_m = _run(
            test_bars, test_feat, test_ticks, "testing", test_precomputed_policy
        )

    if not args.no_save:
        run_dir = save_run(
            out_dir=args.out,
            name=f"baseline_{args.strategy}_seed{args.seed}",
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
