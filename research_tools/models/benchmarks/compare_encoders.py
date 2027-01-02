"""Retired direct-train encoder comparison command.

The old command trained reward-optimizing policies outside the survival
qualification workflow and evaluated a previously exposed report period.
Use ``evaluate_split`` only with an already-qualified model and a preregistered
evaluation protocol. New training must go through the canonical runner.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import pandas as pd

from evaluation import build_run_report, run_episode  # noqa: E402
from evaluation.rollout.trained_policy_rollout import make_action_fn  # noqa: E402
from simulation.environment.env import TradingEnv  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Namespace with ``bars_csv``, the required OHLCV CSV path with a ``DatetimeIndex``;
        ``features_csv``, an optional feature CSV path (``None`` uses the numeric bar
        columns); ``config``, the environment configuration YAML path; ``steps``, the
        training steps per architecture (default ``50000``); ``archs``, the encoder
        architectures to compare (default ``gru`` and ``transformer``); ``algo``, ``"ppo"``
        or ``"sac"``; ``seed``; ``train_end`` and ``test_start``, the in-sample end date and
        out-of-sample start date as strings; and ``out``, the JSON output path.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-csv", required=True, help="OHLCV CSV with DatetimeIndex")
    parser.add_argument("--features-csv", help="Feature CSV; defaults to numeric bars columns")
    parser.add_argument("--config", default="config/base/default.yaml", help="Env config YAML")
    parser.add_argument("--steps", type=int, default=50_000, help="Training steps per arch")
    parser.add_argument(
        "--archs",
        nargs="+",
        default=["gru", "transformer"],
        choices=["tcn", "lite_tcn", "gru", "transformer"],
    )
    parser.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-end", help="Last in-sample date; set explicitly, no default")
    parser.add_argument("--test-start", help="First out-of-sample date; set explicitly, no default")
    parser.add_argument("--out", default="outputs/benchmarks/encoder_comparison.json")
    return parser.parse_args()


def evaluate_split(
    model: Any, algo: str, bars: pd.DataFrame, features: pd.DataFrame
) -> dict[str, Any]:
    """Run one deterministic episode of *model* over *bars* and score it.

    Args:
        model: Trained policy model. Its actions are produced by ``make_action_fn``.
        algo: ``"sac"`` selects continuous actions. Any other value uses discrete actions.
        bars: OHLCV bars for the evaluation split.
        features: Feature frame aligned with ``bars``.

    Returns:
        Run report built by ``build_run_report`` from the episode metrics and the trade log
        of the environment. The environment runs in non-episodic mode, so a risk breach
        blocks further trading rather than ending the episode.
    """
    env = TradingEnv(
        bars=bars,
        features=features,
        continuous_actions=algo == "sac",
        # Eval mode: a breach blocks trading for the rest of the session
        # instead of truncating the episode (mirrors run_backtest).
        episodic=False,
    )
    metrics = run_episode(env, action_fn=make_action_fn(model, continuous_actions=algo == "sac"))
    return build_run_report(metrics, env.trade_log)


def main() -> None:
    """Reject direct architecture training outside the survival-gated workflow.

    Raises:
        SystemExit: Always, unless ``-h`` or ``--help`` is the only argument, which prints the help
            help text.
    """
    if sys.argv[1:] in (["-h"], ["--help"]):
        parse_args()
    raise SystemExit(
        "direct encoder-comparison training bypasses survival-first qualification and is "
        "disabled; use the canonical training workflow and a preregistered evaluation "
        "after the survival gate passes"
    )


if __name__ == "__main__":
    main()
