#!/usr/bin/env python3
"""Build a training-only conditional outcome ledger for candidate proposals.

Each proposal is replayed independently for every permitted stop/target pair.
The result is conditional fixed-entry evidence; it does not replay a policy or
an account. Local quote-coverage gaps truncate the replay and remain explicit
unresolved-data outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from artifacts.blobs import BlobStore
from configuration.configuration_loader import load_config
from configuration.paths import repository_root
from evaluation.candidate_execution import replay_candidate_proposal
from evaluation.candidate_outcomes import (
    CandidateBinaryLabel,
    CandidateLabelCriterion,
    CandidateOutcomeHorizonMapping,
    candidate_supervised_label,
    partition_candidate_labels,
)
from evaluation.candidate_proposals import CandidateProposal
from evaluation.candidate_quote_coverage import CandidateQuoteCoverage
from experiments.registry.projection import open_registry
from experiments.registry.queries import (
    resolve_candidate_horizon_mapping_from_set,
    resolve_candidate_label_contract,
)
from experiments.registry.records import RegistryLayout
from market_data.loading import build_tick_books

ROOT = repository_root(__file__)
DEFAULT_CONFIG = ROOT / "config/research/trade_setup_mtf_reasoning_2m.yaml"
DEFAULT_PROPOSALS = ROOT / "evidence/research/candidate_proposals"
DEFAULT_COVERAGE = ROOT / "evidence/research/tick_quote_coverage"
DEFAULT_OUTPUT = ROOT / "evidence/research/candidate_outcomes"
DATA_MANIFEST = ROOT / "evidence/research/data_identity/raw_data_manifest.json"
OUTCOME_SOURCE_FILES = (
    "evaluation/candidate_execution.py",
    "evaluation/candidate_outcomes.py",
    "evaluation/candidate_proposals.py",
    "evaluation/candidate_proposal.py",
    "evaluation/candidate_quote_coverage.py",
    "market_data/loading/ticks.py",
    "research_tools/simulation/evaluation/replay_candidate_proposal_outcomes.py",
    "scripts/research/analysis/evaluation/replay_candidate_proposal_outcomes.py",
    "trading/execution/quotes.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_registered_label_criterion(
    *,
    registry_root: Path,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    mapping_set_id: str,
    contract_id: str,
) -> CandidateLabelCriterion:
    """Resolve an exact registered label rule and convert its declarative R rule."""
    layout = RegistryLayout(registry_root)
    blobs = BlobStore(layout.blobs)
    con = open_registry(layout, blobs)
    try:
        contract = resolve_candidate_label_contract(
            con,
            blobs=blobs,
            study_id=study_id,
            run_id=run_id,
            dataset_id=dataset_id,
            protocol_sha256=protocol_sha256,
            mapping_set_id=mapping_set_id,
            contract_id=contract_id,
        )
    finally:
        con.close()
    operator = str(contract["operator"])
    threshold = float(contract["threshold"])
    comparisons = {
        "gt": lambda value: value > threshold,
        "gte": lambda value: value >= threshold,
        "lt": lambda value: value < threshold,
        "lte": lambda value: value <= threshold,
    }
    if operator not in comparisons or contract["input_unit"] != "R":
        raise ValueError("registered candidate label rule is unsupported")
    return CandidateLabelCriterion(
        criterion_id=contract_id,
        input_unit="R",
        evaluator=lambda value, _unit: comparisons[operator](float(value)),
    )


def resolve_registered_horizon_mapping(
    *,
    registry_root: Path,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    mapping_set_id: str,
    proposal: CandidateProposal,
    bar_grid: pd.DatetimeIndex,
) -> CandidateOutcomeHorizonMapping:
    """Resolve one proposal from the exact registered mapping-set inventory.

    Args:
        registry_root: Registry containing the immutable mapping-set publication.
        study_id: Registered study expected by the inventory.
        run_id: Registered member run expected by the inventory.
        dataset_id: Dataset registered to the study.
        protocol_sha256: Registered protocol artifact digest.
        mapping_set_id: Exact immutable proposal-to-mapping inventory identity.
        proposal: Proposal whose concrete mapping is requested.
        bar_grid: Complete M1 timestamp grid used to verify the mapping digest.

    Returns:
        A concrete mapping validated against the proposal and full grid.

    Raises:
        LookupError: If the exact mapping set or proposal entry is absent.
        ValueError: If the grid or concrete mapping does not match the proposal.
        RegistryIntegrityError: If registry context, payload, or protocol bytes fail verification.
    """
    grid = pd.DatetimeIndex(bar_grid)
    if grid.tz is None or grid.hasnans or not grid.is_monotonic_increasing or not grid.is_unique:
        raise ValueError("complete registered bar grid must be timezone-aware, sorted, and unique")
    grid = grid.tz_convert("UTC")
    grid_ns = grid.to_numpy(dtype="datetime64[ns]").view("i8")
    grid_sha256 = hashlib.sha256(grid_ns.tobytes()).hexdigest()
    layout = RegistryLayout(registry_root)
    blobs = BlobStore(layout.blobs)
    con = open_registry(layout, blobs)
    try:
        record = resolve_candidate_horizon_mapping_from_set(
            con,
            blobs=blobs,
            study_id=study_id,
            run_id=run_id,
            dataset_id=dataset_id,
            protocol_sha256=protocol_sha256,
            mapping_set_id=mapping_set_id,
            proposal_id=proposal.proposal_id,
            bar_grid_sha256=grid_sha256,
        )
    finally:
        con.close()
    return CandidateOutcomeHorizonMapping.from_registry_record(record, proposal, grid)


def _verify_packet(packet: Path) -> None:
    """Verify each file in an input packet against its checksum manifest.

    Raises:
        ValueError: If a file's checksum does not match its manifest entry.
    """
    for line in (packet / "OUTPUT_SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        if _sha256(packet / name.strip()) != expected:
            raise ValueError(f"input packet checksum mismatch: {packet / name.strip()}")


def _decode_sequence(value: Any) -> tuple[Any, ...]:
    decoded = json.loads(value) if isinstance(value, str) else value
    return tuple(tuple(item) if isinstance(item, (list, tuple)) else item for item in decoded)


def _proposal(record: dict[str, Any]) -> CandidateProposal:
    prepared = dict(record)
    for column in (
        "source_zone_low",
        "source_zone_high",
        "atr_scale",
        "spread_at_proposal",
        "latency_estimate_ms",
        "estimated_round_trip_cost_points",
    ):
        value = prepared.get(column)
        if value is not None and pd.isna(value):
            prepared[column] = None
    for column in (
        "permissible_stop_choices",
        "permissible_target_choices",
        "evidence_quality_flags",
        "causal_feature_availability",
    ):
        prepared[column] = _decode_sequence(prepared[column])
    for column in ("selected_stop_choice", "selected_target_choice"):
        value = prepared.get(column)
        if value is not None:
            prepared[column] = _decode_sequence(value)
    return CandidateProposal(**prepared)


def _write_records(
    writer: pq.ParquetWriter | None, path: Path, records: list[dict[str, Any]]
) -> pq.ParquetWriter:
    table = pa.Table.from_pandas(pd.DataFrame.from_records(records), preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
    elif not writer.schema.equals(table.schema, check_metadata=False):
        table = table.cast(writer.schema.remove_metadata())
    writer.write_table(table)
    return writer


def build_outcome_ledger(
    *,
    config_path: Path,
    proposal_dir: Path,
    coverage_dir: Path,
    output_dir: Path,
    label_criterion: CandidateLabelCriterion | None = None,
    horizon_mapping_resolver: Callable[[CandidateProposal], CandidateOutcomeHorizonMapping]
    | None = None,
    bar_grid: pd.DatetimeIndex | None = None,
    mapping_set_id: str | None = None,
    registry_root: Path | None = None,
    study_id: str | None = None,
    run_id: str | None = None,
    dataset_id: str | None = None,
    protocol_sha256: str | None = None,
    max_proposals: int | None = None,
    batch_proposals: int = 128,
) -> dict[str, Any]:
    """Replay the candidate proposals and build the outcome ledger.

    Args:
        config_path: Research config YAML, loaded with ``load_config``. Its resolved form is hashed
            and compared with the proposal packet's resolved config.
        proposal_dir: Proposal packet directory. It is verified before use and must contain
            ``candidate_proposals.parquet`` and ``proposal_ledger_manifest.json``.
        coverage_dir: Quote-coverage packet directory. It is verified before use and must contain
            ``minute_quote_coverage.csv`` and ``coverage_manifest.json``.
        output_dir: Directory to create for the outputs. It must not already exist.
        label_criterion: Registered criterion used for binary labels when label splitting applies.
        horizon_mapping_resolver: Registry lookup returning a proposal-bound mapping result.
        bar_grid: Complete M1 timestamp index used by the registered mappings.
        mapping_set_id: Registered immutable proposal-to-mapping inventory identity.
        registry_root: Registry location used to resolve ``mapping_set_id``.
        study_id: Registered study identity expected by the mapping set.
        run_id: Registered member run identity expected by the mapping set.
        dataset_id: Registered dataset identity expected by the mapping set.
        protocol_sha256: Registered protocol artifact digest expected by the mapping set.
        max_proposals: Replay only the first this-many proposals. ``None`` replays all of them. When
            set, the manifest status records an incomplete pilot rather than evidence.
        batch_proposals: Number of replayed proposals per Parquet write, which is also the progress
            print interval. Defaults to 128.

    Returns:
        Outcome manifest dictionary, also written to ``outcome_manifest.json`` in ``output_dir``. It
        records the schema version, status, estimand, execution parameters, the packet and source
        hashes, the replayed proposal count, the outcome count, and the outcome status counts. The
        manifest sets ``policy_value_claim`` and ``account_state_evaluated`` to ``False``.

    Raises:
        ValueError: If ``batch_proposals`` or ``max_proposals`` is not positive, the training
            TickBook is missing or does not match the proposal packet, a proposal lacks replay
            timestamps or a fixed bracket, or no proposal was replayed.
    """
    if label_criterion is None:
        raise ValueError("a registered candidate-label criterion must be supplied")
    if bar_grid is None:
        raise ValueError("registered horizon mapping and complete M1 bar grid are required")
    if horizon_mapping_resolver is None:
        if (
            mapping_set_id is None
            or registry_root is None
            or study_id is None
            or run_id is None
            or dataset_id is None
            or protocol_sha256 is None
        ):
            raise ValueError("mapping-set identity and exact registry context are required")

        def _resolve_mapping(proposal: CandidateProposal) -> CandidateOutcomeHorizonMapping:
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

        horizon_mapping_resolver = _resolve_mapping
    if batch_proposals <= 0:
        raise ValueError("batch_proposals must be positive")
    _verify_packet(proposal_dir)
    _verify_packet(coverage_dir)
    cfg = load_config(config_path=config_path)
    # Reproduce the proposal builder's resolved research configuration.
    cfg.features.entry_ideas.enabled = True
    cfg.data.cache_dir = str(ROOT / "cache/trade_setup_opportunity_census")
    resolved_config = OmegaConf.to_yaml(cfg, resolve=True)
    evaluation_role = str(cfg.evaluation.get("period_role", "final_report_only"))
    training_start = cfg.data.split.get("train_start")
    training_end = cfg.data.split.get("train_end")
    validation_start = cfg.evaluation.get("development_start")
    validation_end = cfg.evaluation.get("development_end")
    persist_label_split = (
        evaluation_role == "development_validation"
        and all(value is not None for value in (training_start, training_end))
        and all(value is not None for value in (validation_start, validation_end))
    )
    proposal_manifest = json.loads(
        (proposal_dir / "proposal_ledger_manifest.json").read_text(encoding="utf-8")
    )
    resolved_config_sha256 = hashlib.sha256(resolved_config.encode()).hexdigest()
    proposal_config_sha256 = str(proposal_manifest["resolved_config_sha256"])
    config_relationship = (
        "same_resolved_config"
        if resolved_config_sha256 == proposal_config_sha256
        else "proposal_artifacts_replayed_under_current_execution_config"
    )
    proposals_path = proposal_dir / "candidate_proposals.parquet"
    proposals = pd.read_parquet(proposals_path)
    if max_proposals is not None:
        if max_proposals <= 0:
            raise ValueError("max_proposals must be positive")
        proposals = proposals.head(max_proposals).copy()
    quote_coverage = CandidateQuoteCoverage.from_csv(
        coverage_dir / "minute_quote_coverage.csv", timezone=str(cfg.data.tz)
    )
    primary_symbol = str(cfg.data.primary)
    tickbook = build_tick_books(
        cfg,
        symbols=[primary_symbol],
        datasets=["training"],
    ).get(primary_symbol)
    if tickbook is None:
        raise ValueError("candidate outcome replay requires the configured training TickBook")
    if tickbook.content_sha256() != proposal_manifest["tickbook_sha256"]:
        raise ValueError("replay TickBook does not match the proposal packet identity")

    cutoff_local = pd.Timestamp(str(cfg.data.split.train_end)) + pd.Timedelta(days=1)
    training_cutoff = cutoff_local.tz_localize(str(cfg.data.tz)).tz_convert("UTC")
    commission = float(cfg.costs.commission_per_lot)
    contract_size = float(cfg.account.contract_size)
    slippage = float(cfg.costs.slippage_points)
    max_quote_wait_ms = int(cfg.execution.max_tick_quote_wait_ms)
    randomized_latency_ms = float(cfg.execution.randomized_fill_latency_ms)
    limit_require_trade_through = bool(cfg.execution.limit_order_require_trade_through)
    execution_seed = 0

    output_dir.mkdir(parents=True, exist_ok=False)
    temporary_path = output_dir / ".conditional_outcomes.parquet.tmp"
    output_path = output_dir / "conditional_outcomes.parquet"
    writer: pq.ParquetWriter | None = None
    status_counts: Counter[str] = Counter()
    outcome_count = 0
    batch: list[dict[str, Any]] = []
    processed = 0
    labels: list[CandidateBinaryLabel] = []
    try:
        for record in proposals.to_dict(orient="records"):
            proposal = _proposal({str(key): value for key, value in record.items()})
            if proposal.eligible_action_fill_time is None or proposal.session_close_time is None:
                raise ValueError(f"proposal {proposal.proposal_id} is missing replay timestamps")
            start = pd.Timestamp(proposal.eligible_action_fill_time)
            session_close = pd.Timestamp(proposal.session_close_time)
            replay_end = min(training_cutoff, session_close)
            coverage_cutoff = quote_coverage.first_incomplete_minute(start, replay_end)
            if proposal.selected_stop_choice is None or proposal.selected_target_choice is None:
                raise ValueError(
                    f"proposal {proposal.proposal_id} has no outcome-independent fixed bracket"
                )
            outcome = replay_candidate_proposal(
                proposal,
                tickbook,
                stop_choice=proposal.selected_stop_choice[0],
                target_choice=proposal.selected_target_choice[0],
                observed_until=training_cutoff,
                horizon_mapping=horizon_mapping_resolver(proposal),
                bar_grid=bar_grid,
                max_quote_wait_ms=max_quote_wait_ms,
                randomized_fill_latency_ms=randomized_latency_ms,
                limit_require_trade_through=limit_require_trade_through,
                tick_fill_slippage_points=slippage,
                commission_per_lot=commission,
                contract_size=contract_size,
                execution_seed=execution_seed,
                quote_coverage_cutoff=coverage_cutoff,
            )
            batch.append(outcome.to_record())
            if persist_label_split:
                label = candidate_supervised_label(proposal, outcome, label_criterion)
                if label is not None:
                    labels.append(label)
            status_counts[outcome.status] += 1
            outcome_count += 1
            processed += 1
            if processed % batch_proposals == 0 or processed == len(proposals):
                writer = _write_records(writer, temporary_path, batch)
                batch.clear()
                print(
                    f"proposals={processed}/{len(proposals)} outcomes={outcome_count} "
                    f"statuses={dict(sorted(status_counts.items()))}",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.close()
    if processed == 0 or not temporary_path.exists():
        raise ValueError("no candidate proposals were replayed")
    os.replace(temporary_path, output_path)

    split_manifest_path: Path | None = None
    if persist_label_split:
        timezone = str(cfg.data.tz)

        def inclusive_local_day_bounds(start: str, end: str) -> tuple[str, str]:
            """Expand inclusive local calendar dates to precise timezone bounds.

            Args:
                start: First local calendar date, in ``YYYY-MM-DD`` form.
                end: Last local calendar date, in ``YYYY-MM-DD`` form. The day is included in full.

            Returns:
                Tuple of two ISO 8601 strings in the configured timezone: the start of ``start`` and
                the last nanosecond of ``end``.

            Raises:
                ValueError: If a split date is not a local calendar date in ``YYYY-MM-DD`` format.
            """
            parsed_start = pd.Timestamp(start)
            parsed_end = pd.Timestamp(end)
            if parsed_start.tzinfo is not None or parsed_end.tzinfo is not None:
                raise ValueError("candidate split dates must be local calendar dates")
            if (
                parsed_start != parsed_start.normalize()
                or parsed_end != parsed_end.normalize()
                or str(parsed_start.date()) != start
                or str(parsed_end.date()) != end
            ):
                raise ValueError("candidate split dates must use YYYY-MM-DD")
            start_local = parsed_start.tz_localize(timezone)
            end_exclusive_local = (parsed_end + pd.Timedelta(days=1)).tz_localize(timezone)
            return start_local.isoformat(), (
                end_exclusive_local - pd.Timedelta(nanoseconds=1)
            ).isoformat()

        training_bounds = inclusive_local_day_bounds(str(training_start), str(training_end))
        validation_bounds = inclusive_local_day_bounds(str(validation_start), str(validation_end))
        label_split = partition_candidate_labels(
            tuple(labels),
            training_start=training_bounds[0],
            training_end=training_bounds[1],
            validation_start=validation_bounds[0],
            validation_end=validation_bounds[1],
        )
        split_manifest = {
            "schema_version": 2,
            "label_criterion": {
                "criterion_id": label_criterion.criterion_id,
                "input_unit": label_criterion.input_unit,
            },
            "status": "resolved_labels_partitioned_training_and_development_only",
            "timezone": timezone,
            "evaluation_role": evaluation_role,
            "label_resolution_status_counts": dict(sorted(status_counts.items())),
            "resolved_label_count": len(labels),
            "role_counts": {
                "training": len(label_split.training),
                "training_purged": len(label_split.purged_training),
                "development_validation": len(label_split.validation),
                "development_validation_purged": len(label_split.purged_validation),
                "outside_window": len(label_split.outside_window),
            },
            "interval_split": label_split.interval_manifest,
        }
        split_manifest_path = output_dir / "candidate_label_split_manifest.json"
        split_manifest_path.write_text(
            json.dumps(split_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    outcome_outputs = [output_path]
    if split_manifest_path is not None:
        outcome_outputs.append(split_manifest_path)

    manifest: dict[str, Any] = {
        "schema_version": "training-candidate-conditional-outcomes-v4",
        "status": (
            "pilot_incomplete_not_evidence"
            if max_proposals is not None
            else "training_conditional_outcomes_with_coverage_dispositions"
        ),
        "estimand": "conditional_fixed_entry",
        "label_contract_id": label_criterion.criterion_id,
        "horizon_mapping_set_id": mapping_set_id,
        "fixed_bracket_selector": "production_structural_sl_fraction_0.5_tp_fraction_0.5",
        "policy_value_claim": False,
        "account_state_evaluated": False,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "config": str(config_path.resolve().relative_to(ROOT)),
        "resolved_config_sha256": resolved_config_sha256,
        "proposal_resolved_config_sha256": proposal_config_sha256,
        "config_relationship": config_relationship,
        "proposal_manifest_sha256": _sha256(proposal_dir / "proposal_ledger_manifest.json"),
        "local_data_manifest_sha256": proposal_manifest["local_data_manifest_sha256"],
        "proposal_parquet_sha256": _sha256(proposals_path),
        "quote_coverage_manifest_sha256": _sha256(coverage_dir / "coverage_manifest.json"),
        "quote_coverage_rule": json.loads(
            (coverage_dir / "coverage_manifest.json").read_text(encoding="utf-8")
        )["coverage_rule"],
        "tickbook_sha256": tickbook.content_sha256(),
        "training_cutoff_utc_exclusive": training_cutoff.isoformat(),
        "execution_parameters": {
            "max_quote_wait_ms": max_quote_wait_ms,
            "randomized_fill_latency_ms": randomized_latency_ms,
            "randomized_fill_latency_scope": "entry_requests_only",
            "protective_exit_execution": "server_side_attached_first_trigger_quote",
            "protective_exit_network_latency_ms": 0.0,
            "limit_require_trade_through": limit_require_trade_through,
            "limit_fill_assumption": (
                "strict_trade_through" if limit_require_trade_through else "exact_touch"
            ),
            "tick_fill_slippage_points": slippage,
            "commission_per_lot": commission,
            "contract_size": contract_size,
            "execution_seed": execution_seed,
        },
        "proposal_rows_replayed": processed,
        "conditional_outcome_rows": outcome_count,
        "outcome_status_counts": dict(sorted(status_counts.items())),
        "candidate_label_split_manifest_sha256": (
            None if split_manifest_path is None else _sha256(split_manifest_path)
        ),
        "source_sha256": {relative: _sha256(ROOT / relative) for relative in OUTCOME_SOURCE_FILES},
        "output_sha256": {path.name: _sha256(path) for path in outcome_outputs},
    }
    manifest_path = output_dir / "outcome_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    readme_path = output_dir / "README.md"
    readme_path.write_text(
        "# Candidate conditional outcomes\n\n"
        "This training-only packet replays each statically eligible candidate proposal using its registered fixed bracket. It is a conditional fixed-entry estimand and excludes account state, portfolio contention, policy action, and closed-loop policy value. Incomplete local quote coverage truncates the replay; those records are unresolved rather than labeled as no-touch or no-exit. Administrative censoring at the training cutoff remains right-censored.\n\n"
        "Limit fills respect the submitted price bound and record the configured exact-touch or strict trade-through assumption in the execution parameters. Market slippage applies only to market entries. Fixed Stop Loss and Take Profit levels are treated as already attached server-side protective orders and execute on the first source-ordered triggering quote without a second EA/network latency draw.\n\n"
        "`outcome_manifest.json` identifies the proposal, coverage, config, TickBook, source, execution parameters, outcome counts, and output hashes. When the resolved config declares development validation dates, `candidate_label_split_manifest.json` records stable label identities and chronological inclusion/purge dispositions for training and development only.\n",
        encoding="utf-8",
    )
    outputs = (*outcome_outputs, manifest_path, readme_path)
    (output_dir / "OUTPUT_SHA256SUMS").write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in outputs), encoding="utf-8"
    )
    return manifest


def main(
    *,
    label_criterion: CandidateLabelCriterion | None = None,
    horizon_mapping_resolver: Callable[[CandidateProposal], CandidateOutcomeHorizonMapping]
    | None = None,
    bar_grid: pd.DatetimeIndex | None = None,
) -> None:
    """Replay candidate proposal outcomes from the command line.

    Args:
        label_criterion: Caller-supplied criterion resolved by the study registry.
        horizon_mapping_resolver: Registry lookup returning a proposal-bound mapping result.
        bar_grid: Complete M1 timestamp index used by the registered mappings.

    The command-line path resolves the required ``--horizon-mapping-set-id`` against the exact
    registry context and reads the complete M1 grid from ``--bar-grid-parquet``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--proposal-dir", type=Path, default=DEFAULT_PROPOSALS)
    parser.add_argument("--coverage-dir", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-proposals", type=int)
    parser.add_argument("--batch-proposals", type=int, default=128)
    parser.add_argument("--registry-root", type=Path, required=True)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--label-contract-id", required=True)
    parser.add_argument("--horizon-mapping-set-id", required=True)
    parser.add_argument(
        "--bar-grid-parquet",
        type=Path,
        help="Parquet input whose DatetimeIndex is the complete registered M1 grid",
    )
    args = parser.parse_args()
    if label_criterion is not None:
        raise ValueError("CLI replay does not accept caller-provided label criteria")
    label_criterion = resolve_registered_label_criterion(
        registry_root=args.registry_root,
        study_id=args.study_id,
        run_id=args.run_id,
        dataset_id=args.dataset_id,
        protocol_sha256=args.protocol_sha256,
        mapping_set_id=args.horizon_mapping_set_id,
        contract_id=args.label_contract_id,
    )
    if horizon_mapping_resolver is None and bar_grid is None:
        if args.bar_grid_parquet is None:
            raise ValueError("--bar-grid-parquet is required for registered horizon resolution")
        bar_grid_path = args.bar_grid_parquet
        if not bar_grid_path.is_absolute():
            bar_grid_path = ROOT / bar_grid_path
        bar_grid = pd.DatetimeIndex(pd.read_parquet(bar_grid_path).index)
    resolved = [
        value if value.is_absolute() else ROOT / value
        for value in (args.config, args.proposal_dir, args.coverage_dir, args.output_dir)
    ]
    build_outcome_ledger(
        config_path=resolved[0],
        proposal_dir=resolved[1],
        coverage_dir=resolved[2],
        output_dir=resolved[3],
        label_criterion=label_criterion,
        horizon_mapping_resolver=horizon_mapping_resolver,
        bar_grid=bar_grid,
        mapping_set_id=args.horizon_mapping_set_id,
        registry_root=args.registry_root,
        study_id=args.study_id,
        run_id=args.run_id,
        dataset_id=args.dataset_id,
        protocol_sha256=args.protocol_sha256,
        max_proposals=args.max_proposals,
        batch_proposals=args.batch_proposals,
    )


if __name__ == "__main__":
    main()
