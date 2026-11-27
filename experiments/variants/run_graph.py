"""Express deduplicated variant runs as EXECUTION-DAG training tasks.

The comparison plan decides which runs exist and which comparisons report them.
This module only maps each unique run to one ``train`` task node, so the existing
task graph validates, deduplicates and orders the work. It submits nothing.
"""

from __future__ import annotations

from compute.slurm.admission import ResourceRequest
from experiments.runs.task_graph import TaskGraph, TaskKind, TaskSpec
from training.configuration.variant_registry import RunPlan


def run_task_graph(
    plan: RunPlan,
    *,
    resources: ResourceRequest,
    expected_wall_seconds: int,
) -> TaskGraph:
    """Build one ``train`` task per unique planned run.

    Args:
        plan: Deduplicated run plan from ``plan_comparison_runs``.
        resources: Resource request applied to every training task.
        expected_wall_seconds: Expected wall time applied to every training task.

    Returns:
        A validated task graph with one node per unique run.

    Raises:
        DagError: If the graph rejects a spec.
    """
    specs = [
        TaskSpec(
            task_id=f"train-{run.identity.resume_id[:24]}",
            kind=TaskKind.TRAIN,
            resources=resources,
            expected_wall_seconds=expected_wall_seconds,
            params={
                "design_id": run.identity.design_id,
                "run_id": run.identity.run_id,
                "resume_id": run.identity.resume_id,
                "seed": run.identity.seed,
            },
        )
        for run in plan.runs
    ]
    return TaskGraph(specs)


__all__ = ["run_task_graph"]
