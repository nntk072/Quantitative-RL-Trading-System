"""Deterministic purged walk-forward hyperparameter search with locked-OOS guard."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast


@dataclass(frozen=True, slots=True)
class SearchParamSpec:
    """One hyperparameter dimension in a bounded search space."""

    name: str
    kind: Literal["float", "int", "categorical"]
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] = ()
    log: bool = False

    def __post_init__(self) -> None:
        """Validate parameter bounds or categorical choice tuple."""
        if not self.name.strip():
            raise ValueError("parameter name must be non-empty")
        if self.kind in ("float", "int"):
            if self.low is None or self.high is None or self.low > self.high:
                raise ValueError(f"invalid numeric range for parameter {self.name!r}")
            if self.log and self.low <= 0.0:
                raise ValueError(f"log-scale parameter {self.name!r} requires low > 0")
        elif self.kind == "categorical":
            if not self.choices:
                raise ValueError(f"categorical parameter {self.name!r} requires choices")
        else:
            raise ValueError(f"unsupported parameter kind {self.kind!r}")


@dataclass(frozen=True, slots=True)
class HpoTrialResult:
    """Immutable result for one hyperparameter evaluation trial."""

    trial_index: int
    params: dict[str, Any]
    score: float
    period_role: str


@dataclass(frozen=True, slots=True)
class WalkForwardHpoSummary:
    """Provenance-stamped summary of a completed purged walk-forward HPO study."""

    seed: int
    n_trials: int
    best_trial: HpoTrialResult
    trials: tuple[HpoTrialResult, ...]
    provenance_sha256: str


def _sample_param(rng: random.Random, spec: SearchParamSpec) -> Any:
    """Draw one deterministic sample from ``spec`` using ``rng``.

    Args:
        rng: Seeded Python random generator.
        spec: Parameter space specification.

    Returns:
        Sampled parameter value matching ``spec.kind``.
    """
    if spec.kind == "categorical":
        return rng.choice(spec.choices)
    assert spec.low is not None and spec.high is not None
    if spec.kind == "int":
        return rng.randint(int(spec.low), int(spec.high))
    if spec.log:
        log_val = rng.uniform(math.log(spec.low), math.log(spec.high))
        return math.exp(log_val)
    return rng.uniform(spec.low, spec.high)


def run_purged_walkforward_hpo(
    param_space: Sequence[SearchParamSpec],
    objective_fn: Callable[[Mapping[str, Any]], float],
    *,
    n_trials: int,
    seed: int = 42,
    period_role: str = "development_validation",
    locked_oos_guard: bool = True,
) -> WalkForwardHpoSummary:
    """Run deterministic hyperparameter search strictly on non-locked folds.

    Args:
        param_space: Non-empty sequence of unique parameter specifications.
        objective_fn: Higher-is-better objective returning a finite float score.
        n_trials: Positive number of trials to evaluate.
        seed: Random seed ensuring exact reproducibility.
        period_role: Role of the evaluation interval (must not be locked/report
            when ``locked_oos_guard=True``).
        locked_oos_guard: When ``True``, fail closed if ``period_role`` refers
            to a locked, holdout, or report interval.

    Returns:
        Immutable :class:`WalkForwardHpoSummary` ranked best-first with a
        SHA-256 provenance digest.

    Raises:
        ValueError: If parameters are invalid, a locked OOS period is requested,
            or the objective returns a non-finite score.
    """
    if not param_space:
        raise ValueError("param_space must be non-empty")
    if n_trials <= 0:
        raise ValueError("n_trials must be a positive integer")
    names = [spec.name for spec in param_space]
    if len(set(names)) != len(names):
        raise ValueError("param_space names must be unique")

    normalized_role = period_role.strip().lower()
    if locked_oos_guard and any(
        token in normalized_role for token in ("locked", "report", "holdout", "test")
    ):
        raise ValueError(
            f"HPO refused on non-development period_role={period_role!r} with locked_oos_guard=True"
        )

    rng = random.Random(seed)
    evaluated: list[HpoTrialResult] = []
    for idx in range(n_trials):
        params = {spec.name: _sample_param(rng, spec) for spec in param_space}
        score = float(objective_fn(params))
        if not math.isfinite(score):
            raise ValueError(f"objective returned non-finite score {score!r} on trial {idx}")
        evaluated.append(
            HpoTrialResult(
                trial_index=idx,
                params=params,
                score=score,
                period_role=period_role,
            )
        )

    ranked = tuple(sorted(evaluated, key=lambda item: (-item.score, item.trial_index)))
    payload = {
        "seed": seed,
        "n_trials": n_trials,
        "period_role": period_role,
        "trials": [
            {"trial_index": t.trial_index, "params": t.params, "score": t.score} for t in ranked
        ],
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return WalkForwardHpoSummary(
        seed=seed,
        n_trials=n_trials,
        best_trial=ranked[0],
        trials=ranked,
        provenance_sha256=digest,
    )


def run_purged_walkforward_trials(
    param_space: Sequence[SearchParamSpec],
    objective_fn: Callable[[Mapping[str, Any], Any], float],
    *,
    n_rows: int,
    n_splits: int,
    purge_bars: int,
    embargo_bars: int,
    label_horizon: int,
    n_trials: int,
    seed: int,
    period_role: str,
) -> dict[str, Any]:
    """Evaluate every sampled trial on canonical purged folds, retaining failures.

    The caller supplies development rows and an objective that respects the fold indices.

    Args:
        param_space: Registered parameter search space.
        objective_fn: Objective evaluated on each purged fold.
        n_rows: Number of chronological observations available for splitting.
        n_splits: Number of walk-forward test folds.
        purge_bars: Minimum number of bars purged before the test fold.
        embargo_bars: Number of bars excluded by the fold embargo.
        label_horizon: Maximum label horizon in source bars.
        n_trials: Number of optimization trials to evaluate.
        seed: Random seed recorded in the run identity.
        period_role: Declared role of the evaluation interval.

    Returns:
        Trial results, including failed folds and their provenance.
    """
    from market_data.splits.walkforward import purged_walk_forward

    if period_role != "development_validation":
        raise ValueError("walk-forward selection requires development_validation")
    if min(purge_bars, embargo_bars, label_horizon) < 0 or n_trials < 1:
        raise ValueError("invalid trial or split budget")
    if not param_space or len({p.name for p in param_space}) != len(param_space):
        raise ValueError("unique parameter dimensions are required")
    folds = tuple(
        purged_walk_forward(
            n_rows,
            n_splits=n_splits,
            purge_bars=purge_bars,
            embargo_bars=embargo_bars,
            label_horizon=label_horizon,
        )
    )
    if len(folds) != n_splits or not folds:
        raise ValueError("insufficient rows for the purged fold contract")
    rng = random.Random(seed)
    trials = []
    for index in range(n_trials):
        params = {spec.name: _sample_param(rng, spec) for spec in param_space}
        scores = []
        error = None
        for fold in folds:
            try:
                score = float(objective_fn(params, fold))
                if not math.isfinite(score):
                    raise ValueError("non-finite objective")
                scores.append({"fold": fold.fold, "score": score})
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
        trials.append(
            {
                "trial_index": index,
                "params": params,
                "fold_scores": scores,
                "status": "failed" if error else "complete",
                "error": error,
                "score": None if error else sum(s["score"] for s in scores) / len(scores),
            }
        )
    complete = [t for t in trials if t["status"] == "complete"]
    return {
        "seed": seed,
        "period_role": period_role,
        "sampler": "random",
        "folds": [
            {
                "fold": f.fold,
                "train_end": int(f.train_idx[-1]),
                "test_start": int(f.test_idx[0]),
                "test_end": int(f.test_idx[-1]),
            }
            for f in folds
        ],
        "trials": trials,
        "best_trial": max(complete, key=lambda t: cast(float, t["score"])) if complete else None,
    }
