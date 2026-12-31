"""Evaluate trained policies, calculate metrics, and write reports."""

from market_data.splits.walkforward import WFSplit, purged_walk_forward

from .candidate_execution import RegisteredHorizonMapping
from .candidate_outcomes import (
    CandidateBinaryLabel,
    CandidateConditionalOutcome,
    CandidateLabelCriterion,
    CandidateLabelSplit,
    candidate_interval_uniqueness_weights,
    candidate_supervised_label,
    partition_candidate_labels,
)
from .metrics.bootstrap import CI, bootstrap_ci, sharpe_stat
from .metrics.calibration import CalibrationReport, calibration_report, plot_reliability_diagram
from .metrics.distributions import DistributionMetrics, compute_distribution_metrics
from .metrics.performance import (
    DEFAULT_PERIODS_PER_YEAR,
    LEGACY_M1_PERIODS_PER_YEAR,
    PerformanceMetrics,
    account_path_metric_inputs,
    calculate_metrics,
    compute_metrics,
    evaluation_periods_per_year,
    max_drawdown,
    sweep_delay_breakdown,
)
from .metrics.temporal import (
    conditional_pnl_distributions,
    conditional_pnl_groups,
    holding_time_distribution,
    sweep_delay_distribution,
)
from .period_role import evaluation_input_end, evaluation_period_role, evaluation_period_start
from .reporting.run_summary import (
    aggregate_seeds,
    build_comparison_table,
    build_run_report,
    build_summary_table,
    print_report,
    save_metrics_json,
)
from .rollout.episode_rollout import run_episode
from .rollout.random_eligible_setup import (
    AlwaysNoTradePolicy,
    AlwaysNoTradeRolloutModel,
    RandomEligibleSetupPolicy,
    RandomEligibleSetupRolloutModel,
)
from .rollout.trained_policy_rollout import evaluate_provider

__all__ = [
    "WFSplit",
    "purged_walk_forward",
    "evaluation_input_end",
    "evaluation_period_role",
    "evaluation_period_start",
    "CandidateBinaryLabel",
    "RegisteredHorizonMapping",
    "CandidateConditionalOutcome",
    "CandidateLabelCriterion",
    "CandidateLabelSplit",
    "candidate_interval_uniqueness_weights",
    "candidate_supervised_label",
    "partition_candidate_labels",
    "CI",
    "bootstrap_ci",
    "sharpe_stat",
    "CalibrationReport",
    "calibration_report",
    "plot_reliability_diagram",
    "DistributionMetrics",
    "compute_distribution_metrics",
    "DEFAULT_PERIODS_PER_YEAR",
    "LEGACY_M1_PERIODS_PER_YEAR",
    "PerformanceMetrics",
    "account_path_metric_inputs",
    "calculate_metrics",
    "compute_metrics",
    "evaluation_periods_per_year",
    "max_drawdown",
    "sweep_delay_breakdown",
    "conditional_pnl_distributions",
    "conditional_pnl_groups",
    "holding_time_distribution",
    "sweep_delay_distribution",
    "aggregate_seeds",
    "build_comparison_table",
    "build_run_report",
    "build_summary_table",
    "print_report",
    "save_metrics_json",
    "RandomEligibleSetupPolicy",
    "RandomEligibleSetupRolloutModel",
    "AlwaysNoTradePolicy",
    "AlwaysNoTradeRolloutModel",
    "run_episode",
    "evaluate_provider",
]
