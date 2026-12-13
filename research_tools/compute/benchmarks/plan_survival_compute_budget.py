#!/usr/bin/env python3
"""Plan terminal-survival PPO budgets in full-path equivalents, not raw FPS."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BudgetRow:
    """One survival compute-budget row for a single environment count.

    Attributes:
        n_envs: Number of parallel environments.
        decisions_per_full_path: Decisions in one full path.
        minimum_full_paths_per_env: Required full-path coverage per environment.
        minimum_aggregate_timesteps: Smallest aggregate timestep budget that meets that coverage.
        supplied_aggregate_timesteps: Budget supplied by the caller, or ``None``.
        supplied_full_paths_per_env: Full paths per environment implied by the supplied budget, or
            ``None``.
        supplied_budget_is_semantically_sufficient: Whether the supplied budget meets the minimum,
            or ``None`` when no budget was supplied.
        fps: Measured steps per second, or ``None`` when no measurement was supplied.
        estimated_wall_seconds_for_minimum: Wall-clock estimate for the minimum budget, or ``None``
            when ``fps`` is unknown.
    """

    n_envs: int
    decisions_per_full_path: int
    minimum_full_paths_per_env: float
    minimum_aggregate_timesteps: int
    supplied_aggregate_timesteps: int | None
    supplied_full_paths_per_env: float | None
    supplied_budget_is_semantically_sufficient: bool | None
    fps: float | None
    estimated_wall_seconds_for_minimum: float | None


def full_path_equivalents_per_env(
    aggregate_timesteps: int,
    *,
    n_envs: int,
    decisions_per_full_path: int,
) -> float:
    """Convert SB3 aggregate steps into terminal-signal paths per environment.

    Args:
        aggregate_timesteps: Total timesteps counted across all vector environments.
            Must be a positive integer.
        n_envs: Number of vector environments. Must be a positive integer.
        decisions_per_full_path: Decision steps in one terminal-signal path. Must be
            a positive integer.

    Returns:
        ``aggregate_timesteps / (n_envs * decisions_per_full_path)``, the number of
        complete terminal-signal paths each environment runs.

    Raises:
        ValueError: If ``aggregate_timesteps``, ``n_envs``, or
            ``decisions_per_full_path`` is not a positive integer. Booleans are
            rejected.
    """
    for name, value in (
        ("aggregate_timesteps", aggregate_timesteps),
        ("n_envs", n_envs),
        ("decisions_per_full_path", decisions_per_full_path),
    ):
        if isinstance(value, bool) or int(value) < 1:
            raise ValueError(f"{name} must be a positive integer")
    return float(aggregate_timesteps) / float(n_envs * decisions_per_full_path)


def minimum_aggregate_timesteps(
    *,
    n_envs: int,
    decisions_per_full_path: int,
    minimum_full_paths_per_env: float,
) -> int:
    """Return the aggregate step budget required for a terminal-signal path target.

    Args:
        n_envs: Number of vector environments. Must be a positive integer.
        decisions_per_full_path: Decision steps in one terminal-signal path. Must be
            a positive integer.
        minimum_full_paths_per_env: Required complete paths per environment. Must be
            finite and positive.

    Returns:
        ``ceil(n_envs * decisions_per_full_path * minimum_full_paths_per_env)`` as an
        ``int``, the smallest aggregate timestep count that meets the target.

    Raises:
        ValueError: If ``n_envs`` or ``decisions_per_full_path`` is not a positive
            integer, or ``minimum_full_paths_per_env`` is not finite and positive.
    """
    if isinstance(n_envs, bool) or n_envs < 1:
        raise ValueError("n_envs must be a positive integer")
    if isinstance(decisions_per_full_path, bool) or decisions_per_full_path < 1:
        raise ValueError("decisions_per_full_path must be a positive integer")
    if not math.isfinite(minimum_full_paths_per_env) or minimum_full_paths_per_env <= 0.0:
        raise ValueError("minimum_full_paths_per_env must be finite and positive")
    return int(math.ceil(n_envs * decisions_per_full_path * minimum_full_paths_per_env))


def build_budget_table(
    *,
    decisions_per_full_path: int,
    n_envs_values: Sequence[int],
    minimum_full_paths_per_env: float = 2.0,
    supplied_aggregate_timesteps: int | None = None,
    fps_by_n_envs: dict[int, float] | None = None,
) -> list[BudgetRow]:
    """Build semantically matched budgets for candidate vector-environment shapes.

    Args:
        decisions_per_full_path: Decision steps in one terminal-signal path.
        n_envs_values: Candidate vector-environment counts. Must be unique.
        minimum_full_paths_per_env: Required complete paths per environment. The
            default is ``2.0``.
        supplied_aggregate_timesteps: Optional existing aggregate budget. When given,
            each row reports the complete paths per environment that it provides and
            whether that meets ``minimum_full_paths_per_env``, with a ``1e-12``
            tolerance. ``None`` leaves those fields unset.
        fps_by_n_envs: Optional measured steps per second, keyed by environment
            count. When a count has a value, its row reports the estimated wall time
            for the minimum budget.

    Returns:
        One ``BudgetRow`` per entry of ``n_envs_values``, in input order. Each row
        holds the minimum aggregate timesteps, the supplied-budget fields (``None``
        when no budget was supplied), and the FPS fields (``None`` when no FPS was
        given for that environment count).

    Raises:
        ValueError: If ``n_envs_values`` contains duplicates after conversion to
            ``int``, or a supplied FPS is not finite and positive.
    """
    if len(set(map(int, n_envs_values))) != len(n_envs_values):
        raise ValueError("n_envs values must be unique")
    rows: list[BudgetRow] = []
    for raw_n_envs in n_envs_values:
        n_envs = int(raw_n_envs)
        minimum_steps = minimum_aggregate_timesteps(
            n_envs=n_envs,
            decisions_per_full_path=decisions_per_full_path,
            minimum_full_paths_per_env=minimum_full_paths_per_env,
        )
        supplied_paths = (
            None
            if supplied_aggregate_timesteps is None
            else full_path_equivalents_per_env(
                supplied_aggregate_timesteps,
                n_envs=n_envs,
                decisions_per_full_path=decisions_per_full_path,
            )
        )
        fps = None if fps_by_n_envs is None else fps_by_n_envs.get(n_envs)
        if fps is not None and (not math.isfinite(fps) or fps <= 0.0):
            raise ValueError(f"FPS for n_envs={n_envs} must be finite and positive")
        rows.append(
            BudgetRow(
                n_envs=n_envs,
                decisions_per_full_path=int(decisions_per_full_path),
                minimum_full_paths_per_env=float(minimum_full_paths_per_env),
                minimum_aggregate_timesteps=minimum_steps,
                supplied_aggregate_timesteps=supplied_aggregate_timesteps,
                supplied_full_paths_per_env=supplied_paths,
                supplied_budget_is_semantically_sufficient=(
                    None
                    if supplied_paths is None
                    else supplied_paths + 1e-12 >= minimum_full_paths_per_env
                ),
                fps=fps,
                estimated_wall_seconds_for_minimum=(None if fps is None else minimum_steps / fps),
            )
        )
    return rows


def _parse_fps(values: Sequence[str]) -> dict[int, float]:
    """Parse ``N_ENVS=FPS`` option strings into a mapping from environment count to FPS.

    Raises:
        ValueError: If an entry has no ``=``, or an environment count is repeated.
    """
    result: dict[int, float] = {}
    for value in values:
        left, separator, right = value.partition("=")
        if not separator:
            raise ValueError("--fps entries must use N_ENVS=FPS")
        n_envs = int(left)
        if n_envs in result:
            raise ValueError(f"duplicate FPS entry for n_envs={n_envs}")
        result[n_envs] = float(right)
    return result


def main() -> None:
    """Print the survival compute-budget table for the parsed command-line options.

    Raises:
        SystemExit: If argument parsing fails.
        ValueError: If the budget inputs are invalid (from ``build_budget_table``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions-per-full-path", type=int, required=True)
    parser.add_argument("--n-envs", type=int, nargs="+", default=[1, 8, 16, 32, 64])
    parser.add_argument("--minimum-full-paths-per-env", type=float, default=2.0)
    parser.add_argument("--aggregate-timesteps", type=int, default=None)
    parser.add_argument(
        "--fps",
        action="append",
        default=[],
        metavar="N_ENVS=FPS",
        help="optional measured end-to-end throughput; repeat for each shape",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows = build_budget_table(
        decisions_per_full_path=args.decisions_per_full_path,
        n_envs_values=args.n_envs,
        minimum_full_paths_per_env=args.minimum_full_paths_per_env,
        supplied_aggregate_timesteps=args.aggregate_timesteps,
        fps_by_n_envs=_parse_fps(args.fps) if args.fps else None,
    )
    payload: dict[str, Any] = {
        "schema_version": "survival-full-path-budget-v1",
        "budget_semantics": (
            "SB3 total_timesteps is aggregate across environments; terminal survival reward "
            "must be budgeted by complete path equivalents per environment"
        ),
        "rows": [asdict(row) for row in rows],
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
