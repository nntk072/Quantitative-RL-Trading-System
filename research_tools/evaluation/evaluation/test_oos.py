r"""Out-of-sample cost-sensitivity harness for a saved SB3 model.

Loads a trained PPO/SAC zip, runs deterministic episodes on OOS bars under a
grid of ``CostModel(spread_points, slippage_points)`` assumptions, and writes
a JSON report. Slippage is applied by widening the effective spread
(``spread_points + slippage_points``) because fills use ``bar_quote`` spread.

Example:
    python scripts/test_oos.py --model-path outputs/<run>/model/ppo_final.zip \\
        --bars-csv data/us100_oos.csv --features-csv data/us100_feat_oos.csv \\
        --algo ppo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from configuration import load_config  # noqa: E402
from evaluation import build_run_report, run_episode, sweep_delay_breakdown  # noqa: E402
from evaluation.rollout.trained_policy_rollout import make_action_fn  # noqa: E402
from market_data.splits.definitions import get_split_config, split_train_test  # noqa: E402
from simulation.environment.env import TradingEnv  # noqa: E402
from trading.execution import CostModel  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace with ``model_path``, ``bars_csv``, ``features_csv``, ``algo``, ``config``,
        ``train_end``, ``test_start``, ``spreads``, ``slippages``, ``cost_multipliers`` and ``out``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Path to saved SB3 .zip")
    parser.add_argument("--bars-csv", required=True, help="Bars CSV (full or OOS-only)")
    parser.add_argument("--features-csv", help="Feature CSV; defaults to numeric bars columns")
    parser.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--config", default=None, help="Optional RL config for split dates")
    parser.add_argument(
        "--train-end",
        default=None,
        help="If set with --test-start, slice OOS from a full bars CSV",
    )
    parser.add_argument("--test-start", default=None)
    parser.add_argument(
        "--spreads",
        nargs="+",
        type=float,
        default=[0.6, 1.0, 1.5],
        help="CostModel.spread_points values",
    )
    parser.add_argument(
        "--slippages",
        nargs="+",
        type=float,
        default=[0.0, 0.1, 0.2],
        help="CostModel.slippage_points values (added into effective spread)",
    )
    parser.add_argument(
        "--cost-multipliers",
        nargs="+",
        type=float,
        default=[0.5, 1.0, 2.0, 3.0],
        help=(
            "Scale both spread and slippage by each factor (T-03.3 / TI-7). "
            "Emitted as spread*m_slip*m keys alongside the base grid."
        ),
    )
    parser.add_argument("--out", default="outputs/reports/oos_report.json")
    return parser.parse_args()


def load_model(path: str, algo: str) -> Any:
    """Load a saved SB3 model of the requested algorithm.

    Args:
        path: Path to a saved Stable-Baselines3 ``.zip`` model.
        algo: Algorithm name. ``sac`` loads SAC; any other value loads PPO.

    Returns:
        The loaded Stable-Baselines3 model object, of type ``SAC`` or ``PPO``.
    """
    from stable_baselines3 import PPO, SAC

    loader = SAC if algo == "sac" else PPO
    return loader.load(path)


def resolve_oos_frames(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    *,
    train_end: str | None,
    test_start: str | None,
    cfg_train_end: str | None,
    cfg_test_start: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return OOS bars/features, optionally slicing via train/test dates.

    Args:
        bars: Full or out-of-sample bars DataFrame.
        features: Feature frame aligned with ``bars``.
        train_end: Train end date from the command line. Takes precedence over ``cfg_train_end``.
        test_start: Test start date from the command line. Takes precedence over ``cfg_test_start``.
        cfg_train_end: Train end date from the configuration, used when not given.
        cfg_test_start: Test start date from the configuration, used when not given.

    Returns:
        Tuple of ``(bars, features)`` restricted to the test slice when both an end and a start date
        are resolved. Otherwise the inputs are returned unchanged.

    Raises:
        SystemExit: If the out-of-sample slice is empty.
    """
    end = train_end or cfg_train_end
    start = test_start or cfg_test_start
    if end and start:
        _, test_bars, _, test_feat = split_train_test(bars, features, end, start)
        if test_bars.empty:
            raise SystemExit(f"empty OOS slice with train_end={end} test_start={start}")
        return test_bars, test_feat
    return bars, features


def make_cost_model(spread: float, slippage: float) -> CostModel:
    """Build a CostModel whose fills see spread + slippage as effective spread.

    Args:
        spread: Spread in index points, before slippage is added.
        slippage: Slippage in index points, added into the effective spread.

    Returns:
        ``CostModel`` with ``spread_points`` set to ``spread + slippage`` and ``slippage_points``
        set to ``slippage``.
    """
    return CostModel(
        spread_points=float(spread) + float(slippage),
        slippage_points=float(slippage),
    )


def eval_scenario(
    model: Any,
    *,
    algo: str,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    cost_model: CostModel,
) -> dict[str, Any]:
    """One deterministic OOS episode under ``cost_model``.

    Args:
        model: Trained Stable-Baselines3 model used through ``make_action_fn``.
        algo: Algorithm name. ``sac`` uses continuous actions; any other value uses discrete
            actions.
        bars: Evaluation bars.
        features: Feature frame aligned with ``bars``.
        cost_model: Cost model applied to every fill in the episode.

    Returns:
        Run report from ``build_run_report``, extended with ``sweep_delay_breakdown`` and a ``cost``
        record holding the spread, slippage and nominal spread.
    """
    continuous = algo == "sac"
    env = TradingEnv(
        bars=bars,
        features=features,
        continuous_actions=continuous,
        cost_model=cost_model,
        episodic=False,
    )
    metrics = run_episode(
        env,
        action_fn=make_action_fn(model, continuous_actions=continuous),
    )
    report = build_run_report(metrics, env.trade_log)
    report["sweep_delay_breakdown"] = sweep_delay_breakdown(env.trade_log)
    report["cost"] = {
        "spread_points": cost_model.spread_points,
        "slippage_points": cost_model.slippage_points,
        "nominal_spread": cost_model.spread_points - cost_model.slippage_points,
    }
    return report


def run_cost_grid(
    model: Any,
    *,
    algo: str,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    spreads: list[float],
    slippages: list[float],
    cost_multipliers: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate every (spread, slippage[, multiplier]) and return scenarios.

    Args:
        model: Trained Stable-Baselines3 model passed to ``eval_scenario``.
        algo: Algorithm name passed to ``eval_scenario``.
        bars: Evaluation bars.
        features: Feature frame aligned with ``bars``.
        spreads: Base spread values in index points to sweep.
        slippages: Base slippage values in index points to sweep.
        cost_multipliers: Factors applied to both spread and slippage. ``None`` means one factor of
            1.0.

    Returns:
        Dict keyed by ``x{multiplier}_spread{spread}_slip{slippage}`` holding the ``eval_scenario``
        report for each combination.
    """
    multipliers = cost_multipliers if cost_multipliers is not None else [1.0]
    scenarios: dict[str, Any] = {}
    for mult in multipliers:
        for spread in spreads:
            for slippage in slippages:
                s = float(spread) * float(mult)
                slip = float(slippage) * float(mult)
                key = f"x{mult}_spread{spread}_slip{slippage}"
                cost = make_cost_model(s, slip)
                report = eval_scenario(
                    model,
                    algo=algo,
                    bars=bars,
                    features=features,
                    cost_model=cost,
                )
                report["cost"]["multiplier"] = float(mult)
                scenarios[key] = report
    return scenarios


def main() -> None:
    """Evaluate the model across the cost sensitivity grid."""
    args = parse_args()
    bars = pd.read_csv(args.bars_csv, index_col=0, parse_dates=True)
    features = (
        pd.read_csv(args.features_csv, index_col=0, parse_dates=True)
        if args.features_csv
        else bars.select_dtypes(include=["number"])
    )

    cfg_train_end = cfg_test_start = None
    if args.config:
        cfg = load_config(config_path=args.config)
        cfg_train_end, cfg_test_start = get_split_config(cfg)

    oos_bars, oos_feat = resolve_oos_frames(
        bars,
        features,
        train_end=args.train_end,
        test_start=args.test_start,
        cfg_train_end=cfg_train_end,
        cfg_test_start=cfg_test_start,
    )

    model = load_model(args.model_path, args.algo)
    scenarios = run_cost_grid(
        model,
        algo=args.algo,
        bars=oos_bars,
        features=oos_feat,
        spreads=list(args.spreads),
        slippages=list(args.slippages),
        cost_multipliers=list(args.cost_multipliers),
    )

    report: dict[str, Any] = {
        "model": args.model_path,
        "algo": args.algo,
        "bars": len(oos_bars),
        "oos_role": "final_report_only",
        "cost_multipliers": list(args.cost_multipliers),
        "scenarios": scenarios,
        "summary": {
            key: {
                "sharpe": sc.get("sharpe"),
                "max_drawdown": sc.get("max_drawdown"),
                "n_trades": sc.get("n_trades"),
                "total_return_pct": sc.get("total_return_pct"),
                "multiplier": (sc.get("cost") or {}).get("multiplier"),
            }
            for key, sc in scenarios.items()
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"saved OOS cost report to {out_path}")


if __name__ == "__main__":
    main()
