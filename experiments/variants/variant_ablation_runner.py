"""Reusable training and evaluation lifecycle for configured ablations.

Trains each variant on the in-sample slice and scores the held-out OOS slice
through the shared evaluation pipeline (``build_run_report``), including any
``pnl_dist_*`` extras already produced by the main metrics stack.

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from omegaconf import DictConfig

from evaluation import build_run_report, run_episode
from evaluation.rollout.trained_policy_rollout import make_action_fn
from training.setup.environments import make_env

_AVG_KEYS = (
    "sharpe",
    "sortino",
    "max_drawdown",
    "n_trades",
    "win_rate",
    "total_return_pct",
    "profit_factor",
    "breach_count",
    "breach_rate",
    # Averaged across seeds so a collapsing entry-state FSM reads as near zero instead of hiding in extras.
    "entry_opened",
    "entry_attempts",
    "entry_rejection_rate",
    "candidate_created",
    "candidate_expired",
    "candidate_invalidated",
    "trigger_requested",
    "trigger_refused",
    "entered",
    "closed",
    "armed_bars",
    "arm_to_trigger_rate",
    "trigger_refusal_rate",
)


@dataclass(frozen=True)
class VariantAblationRequest:
    """Inputs for one command-driven ablation run."""

    bars_csv: Path
    experiments: Path = Path("config/experiments.yaml")
    features_csv: Path | None = None
    rl_config: str | None = None
    steps: int | None = None
    seeds: tuple[int, ...] | None = None
    variants: tuple[str, ...] | None = None
    reward: str = "dsr"
    out_dir: Path = Path("outputs/ablations")
    allow_locked_oos_for_selection: bool = False


def evaluate_oos(
    model: Any,
    *,
    algo: str,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    cfg: DictConfig,
    reward: str,
) -> dict[str, Any]:
    """Score one deterministic out-of-sample episode with ``build_run_report``.

    The report carries an ``_artifacts`` entry with the trade log, entry diagnostics, and entry-state diagnostics, so
    the caller can write per-seed artifacts without re-running the episode.

    Args:
        model: Trained model that chooses the actions.
        algo: Learning algorithm name; SAC uses continuous actions.
        bars: Market bars for the episode.
        features: Feature frame aligned with ``bars``.
        cfg: Run configuration.
        reward: Reward selector for the environment.

    Returns:
        The run report mapping with the ``_artifacts`` entry added.
    """
    env = make_env(bars, features, cfg, algo=algo, reward=reward, episodic=False)
    metrics = run_episode(
        env,
        action_fn=make_action_fn(model, continuous_actions=algo == "sac"),
    )
    report = build_run_report(metrics, env.trade_log)
    report["_artifacts"] = {
        "trade_log": list(getattr(env, "trade_log", [])),
        "entry_diag": dict(getattr(env, "_entry_diag", {})),
        "entry_state_diagnostics": (
            env.entry_state_diagnostics()
            if callable(getattr(env, "entry_state_diagnostics", None))
            else {}
        ),
    }
    return report


def train_and_score_variant(
    *,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    base_cfg: DictConfig,
    variant: dict[str, Any],
    defaults: dict[str, Any],
    steps: int,
    seed: int,
    reward: str,
    train_end: str,
    test_start: str,
    out_dir: str,
    name: str,
) -> dict[str, Any]:
    """Reject the retired training path that scored variants without the survival gate.

    The former implementation trained each variant directly with ``model.learn`` and could score exposed
    report-period rows before the cross-seed survival gate. Its configuration cannot express the full-split and
    per-seed walk-forward qualification contract.

    Args:
        bars: Market bars accepted by the retired interface.
        features: Feature rows accepted by the retired interface.
        base_cfg: Base run configuration accepted by the retired interface.
        variant: Variant settings accepted by the retired interface.
        defaults: Variant defaults accepted by the retired interface.
        steps: Training-step count accepted by the retired interface.
        seed: Random seed accepted by the retired interface.
        reward: Reward selector accepted by the retired interface.
        train_end: Training boundary accepted by the retired interface.
        test_start: Evaluation boundary accepted by the retired interface.
        out_dir: Output directory accepted by the retired interface.
        name: Variant name accepted by the retired interface.

    Returns:
        Never returns; the call always exits.

    Raises:
        SystemExit: Always, with the supported training workflow in the message.
    """
    del (
        bars,
        features,
        base_cfg,
        variant,
        defaults,
        steps,
        seed,
        reward,
        train_end,
        test_start,
        out_dir,
        name,
    )
    raise SystemExit(
        "variant ablation training is retired because it bypasses survival-first "
        "qualification; use training.runner.training with the survival reward and "
        "a complete survival gate before portfolio optimization"
    )


def _flatten_report_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Lift the scalar keys of ``extras`` (for example ``pnl_dist_*``) to the top level of the report.

    Args:
        report: Run report whose ``extras`` mapping is read.

    Returns:
        A copy of the report with the scalar extras lifted.
    """
    flat = dict(report)
    extras = report.get("extras")
    if isinstance(extras, dict):
        for key, val in extras.items():
            if key not in flat:
                flat[key] = val
    return flat


def _average_seed_reports(seed_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Average the numeric metrics of the successful seed reports.

    Args:
        seed_reports: Per-seed report mappings; entries whose status is not ``ok`` are skipped.

    Returns:
        The mean of each numeric metric over the ok reports, or ``{"status": "all_skipped", "n_ok": 0}`` when none are ok.
    """
    ok = [_flatten_report_metrics(r) for r in seed_reports if r.get("status") == "ok"]
    if not ok:
        return {"status": "all_skipped", "n_ok": 0}
    averaged: dict[str, Any] = {"status": "ok", "n_ok": len(ok)}
    for key in _AVG_KEYS:
        vals = [float(r[key]) for r in ok if key in r and r[key] is not None]
        if vals:
            averaged[key] = round(sum(vals) / len(vals), 4)
    dist_keys = sorted(
        {k for r in ok for k in r if isinstance(k, str) and k.startswith("pnl_dist_")}
    )
    for key in dist_keys:
        vals = [float(r[key]) for r in ok if key in r and isinstance(r[key], (int, float))]
        if len(vals) == len(ok):
            averaged[key] = round(sum(vals) / len(vals), 4)
    return averaged


def load_experiments(path: Path) -> dict[str, Any]:
    """Load the experiments YAML file as a plain mapping.

    Args:
        path: Experiments YAML file.

    Returns:
        The parsed mapping.

    Raises:
        ValueError: When the file does not contain a mapping.
    """
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"expected mapping in {path}")
    return raw


def run_variant_ablation(request: VariantAblationRequest) -> None:
    """Reject the retired ungated variant-training command.

    Args:
        request: Parsed ablation request; it is not used.

    Raises:
        SystemExit: Always, with the supported workflow in the message.
    """
    del request
    raise SystemExit(
        "qrl-experiment variants is retired because it bypasses survival-first "
        "qualification and can rank on exposed report data; use the canonical "
        "training and experiment run workflows"
    )
