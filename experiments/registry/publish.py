"""Worker-side builders that turn existing canonical outputs into registry rows.

Each builder reads an output the owning package already writes (a variant run
plan, a committed episode ledger, a resolved dataset) and returns typed rows. The
builders never write the read model. They store content-addressed objects in the
blob store and return rows; :func:`publish_rows` then writes one publication
file. Concurrent workers therefore never contend for a database.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from artifacts.blobs import BlobStore
from artifacts.identity import artifact_id
from evaluation.ledger import EpisodeMetrics, evaluate_episode_ledger, open_episode_ledger
from evaluation.ledger.schema import LEDGER_TABLES, MANIFEST_NAME
from training.configuration.variant_registry import (
    EffectiveVariant,
    RunIdentity,
    RunPlan,
    attempt_key,
)

from .catalog import EPISODE_AGGREGATION, METRIC_CATALOG
from .code_identity import current_code_identity, verify_code_identity
from .records import Publication, RegistryLayout, publication_from_rows, store_publication
from .schema import NOT_EVALUATED

if TYPE_CHECKING:
    from market_data.partitioned_bars import ResolvedDataset

Rows = dict[str, list[dict[str, Any]]]
CONFIG_MEDIA_TYPE = "application/yaml"
LEDGER_MEDIA_TYPE = "application/vnd.apache.parquet"
MANIFEST_MEDIA_TYPE = "application/json"
EVALUATION_NAMESPACE = "result-registry-evaluation"


@dataclass(frozen=True, slots=True)
class StudyFields:
    """Registry fields that the variant plan does not carry.

    Attributes:
        dataset_id: Registered dataset identity the study runs on.
        feature_set_id: Registered feature set the study uses.
        question: Question the comparison family answers.
    """

    dataset_id: str
    feature_set_id: str
    question: str


def merge_rows(*parts: Mapping[str, Iterable[Mapping[str, Any]]]) -> Rows:
    """Concatenate row groups by table name.

    Args:
        *parts: Row groups keyed by table name.

    Returns:
        Rows keyed by table name, in the order the parts were given.
    """
    merged: Rows = {}
    for part in parts:
        for name, rows in part.items():
            merged.setdefault(name, []).extend(dict(row) for row in rows)
    return merged


def dataset_row(dataset: ResolvedDataset) -> Rows:
    """Return the ``datasets`` row of a resolved dataset manifest.

    Args:
        dataset: Dataset resolved from its manifest.

    Returns:
        Rows for the ``datasets`` table.
    """
    return {
        "datasets": [
            {
                "dataset_id": dataset.identity,
                "root": str(dataset.root.resolve()),
                "source_id": dataset.source_id,
                "instrument_id": dataset.instrument_id,
                "event_kind": dataset.event_kind,
                "row_count": dataset.row_count,
            }
        ]
    }


def plan_rows(
    families: Sequence[Mapping[str, Any]],
    plan: RunPlan,
    effective: Mapping[str, EffectiveVariant],
    fields: Mapping[str, StudyFields],
) -> Rows:
    """Express a deduplicated comparison plan as study, run and membership rows.

    Every arm-seed pair becomes one membership row, so a shared run is stored once
    in ``run_specs`` and reported once per arm that uses it. The expected counts
    stored in ``study_specs`` are computed from the same plan and are checked again
    by the projection.

    Args:
        families: Comparison families with ``id`` and ``entries`` (``variant``, ``label``).
        plan: Deduplicated plan from ``plan_comparison_runs``.
        effective: Effective variants keyed by variant name.
        fields: Dataset, feature set and question per family identifier.

    Returns:
        Rows for ``study_specs``, ``run_specs``, ``comparison_memberships`` and
        ``component_versions``.

    Raises:
        ValueError: If a family lacks study fields, an arm lacks a configuration, or the
            membership count differs from the plan's arm-seed count.
    """
    membership_rows: list[dict[str, Any]] = []
    study_rows: list[dict[str, Any]] = []
    component_rows: dict[str, dict[str, Any]] = {}
    for family in families:
        study_id = str(family["id"])
        if study_id not in fields:
            raise ValueError(f"family {study_id} has no study fields")
        members: list[dict[str, Any]] = []
        for entry in family["entries"]:
            variant = str(entry["variant"])
            variant_effective = effective.get(variant)
            if variant_effective is None:
                raise ValueError(f"arm {variant} has no effective configuration")
            for dimension, digest in variant_effective.implementation_digests.items():
                component = variant_effective.selection[dimension]
                key = f"{dimension}/{component}/{digest}"
                component_rows[key] = {
                    "component_version_id": key,
                    "dimension": dimension,
                    "component_id": component,
                    "implementation_digest": digest,
                }
            for seed in variant_effective.seeds:
                members.append(
                    {
                        "study_id": study_id,
                        "arm_label": str(entry["label"]),
                        "seed": seed,
                        "run_id": variant_effective.run_identity(seed).run_id,
                        "variant_name": variant,
                    }
                )
        membership_rows.extend(members)
        study = fields[study_id]
        study_rows.append(
            {
                "study_id": study_id,
                "dataset_id": study.dataset_id,
                "feature_set_id": study.feature_set_id,
                "question": study.question,
                "expected_arm_seed_pairs": len(members),
                "expected_unique_runs": len({member["run_id"] for member in members}),
            }
        )
    if len(membership_rows) != plan.arm_memberships:
        raise ValueError(
            f"families state {len(membership_rows)} arm-seed pairs, plan has {plan.arm_memberships}"
        )
    run_rows = [_run_row(run.identity, run.variants, effective) for run in plan.runs]
    return {
        "study_specs": study_rows,
        "run_specs": run_rows,
        "comparison_memberships": membership_rows,
        "component_versions": list(component_rows.values()),
    }


def _run_row(
    identity: RunIdentity, variants: Sequence[str], effective: Mapping[str, EffectiveVariant]
) -> dict[str, Any]:
    """Return the ``run_specs`` row of one planned run.

    Args:
        identity: Identity of the run.
        variants: Variant names that resolve to this run.
        effective: Effective variants keyed by name.

    Returns:
        One ``run_specs`` row.
    """
    digests = effective[variants[0]].implementation_digests
    return {
        "run_id": identity.run_id,
        "design_id": identity.design_id,
        "seed": identity.seed,
        "resume_id": identity.resume_id,
        "variant_names": json.dumps(list(variants), sort_keys=True),
        "implementation_digests": json.dumps(dict(digests), sort_keys=True),
    }


def _artifact_row(blobs: BlobStore, sha256: str, media_type: str) -> dict[str, Any]:
    """Return the ``artifact_refs`` row for a stored blob.

    Args:
        blobs: Blob store holding the object.
        sha256: Digest of the object.
        media_type: Media type recorded with the reference.

    Returns:
        One ``artifact_refs`` row.
    """
    return {
        "sha256": sha256,
        "media_type": media_type,
        "size_bytes": blobs.verified_path(sha256).stat().st_size,
    }


def attempt_rows(
    blobs: BlobStore,
    *,
    identity: RunIdentity,
    attempt_number: int,
    engineering_status: str,
    config_bytes: bytes,
    code_identity: str | None = None,
    scientific_outcome: str = NOT_EVALUATED,
    failure_reason: str | None = None,
) -> Rows:
    """Return the rows for one attempt, storing its frozen configuration as a blob.

    Failed, interrupted and blocked attempts are kept with their reason. They have no
    evaluation, so their outcome is ``not_evaluated``.

    Args:
        blobs: Blob store that receives the configuration bytes.
        identity: Identity of the run the attempt belongs to.
        attempt_number: One-based attempt number.
        engineering_status: Engineering state of the attempt.
        config_bytes: Frozen resolved configuration of the run.
        code_identity: Optional declared source identity. When omitted, the registry computes
            the source closure digest of the tree on disk. When given, it must equal that digest
            (see :func:`experiments.registry.code_identity.verify_code_identity`).
        scientific_outcome: Outcome; must be ``not_evaluated`` unless the attempt succeeded.
        failure_reason: Reason text for failed, interrupted or blocked attempts.

    Returns:
        Rows for ``artifact_refs`` and ``run_attempts``.

    Raises:
        ValueError: If a declared code identity is empty.
        CodeIdentityMismatchError: If a declared code identity does not match the source tree.
    """
    code_identity = (
        current_code_identity() if code_identity is None else verify_code_identity(code_identity)
    )
    config_ref = blobs.put_bytes(config_bytes, media_type=CONFIG_MEDIA_TYPE)
    attempt = {
        "attempt_id": attempt_key(identity, attempt_number),
        "run_id": identity.run_id,
        "resume_id": identity.resume_id,
        "attempt_number": attempt_number,
        "engineering_status": engineering_status,
        "scientific_outcome": scientific_outcome,
        "failure_reason": failure_reason,
        "config_sha256": config_ref.sha256,
        "code_identity": code_identity,
    }
    return {
        "artifact_refs": [_artifact_row(blobs, config_ref.sha256, CONFIG_MEDIA_TYPE)],
        "run_attempts": [attempt],
    }


def _metric_rows(
    evaluation_id: str,
    window: str,
    status: str,
    reasons: Sequence[str],
    metrics: EpisodeMetrics | None,
) -> list[dict[str, Any]]:
    """Return one long-form metric row per catalogued metric.

    A missing value stays null with the reason it is missing. An invalid episode has
    a ``not_evaluated`` row for every metric, so no metric is silently absent.

    Args:
        evaluation_id: Evaluation the rows belong to.
        window: Window the metrics cover.
        status: Outcome status of the evaluation.
        reasons: Machine-readable reasons from the evaluation record.
        metrics: Computed metrics, or ``None`` for an invalid episode.

    Returns:
        Metric rows in catalogue order.
    """
    rows: list[dict[str, Any]] = []
    for metric in METRIC_CATALOG:
        row: dict[str, Any] = {
            "evaluation_id": evaluation_id,
            "metric_name": metric.name,
            "metric_window": window,
            "aggregation": EPISODE_AGGREGATION,
            "value": None,
            "unit": metric.unit,
            "definition": metric.definition,
            "validity": NOT_EVALUATED,
            "validity_reason": ";".join(reasons) or status,
        }
        if metrics is not None:
            row.update(_metric_value(metrics, metric.name, metric.availability_field))
        rows.append(row)
    return rows


def _metric_value(
    metrics: EpisodeMetrics, name: str, availability_field: str | None
) -> dict[str, Any]:
    """Return the value, validity and reason fields of one computed metric.

    Args:
        metrics: Computed episode metrics.
        name: Metric field name.
        availability_field: Field that states why the metric is unavailable, or ``None``.

    Returns:
        Mapping with ``value``, ``validity`` and ``validity_reason``.
    """
    raw = getattr(metrics, name)
    if raw is None:
        reason = getattr(metrics, availability_field) if availability_field else None
        if reason is not None:
            return {"value": None, "validity": "unavailable", "validity_reason": str(reason)}
        return {"value": None, "validity": "missing", "validity_reason": None}
    if isinstance(raw, bool):
        return {"value": 1.0 if raw else 0.0, "validity": "valid", "validity_reason": None}
    value = float(raw)
    if not math.isfinite(value):
        reason = "nan" if math.isnan(value) else "infinite"
        return {"value": None, "validity": "non_finite", "validity_reason": reason}
    return {"value": value, "validity": "valid", "validity_reason": None}


def _evaluation_id(
    attempt_id: str, ledger_identity: str, engine: str, definition: str, window: str
) -> str:
    """Return the deterministic identity of one evaluation.

    Re-evaluating the same ledger with the same engine and metric definitions gives the
    same identifier. A different engine or definition version gives a new one.

    Args:
        attempt_id: Attempt that owns the evaluation.
        ledger_identity: SHA-256 of the ledger manifest.
        engine: Engine version.
        definition: Metric definition version.
        window: Window the metrics cover.

    Returns:
        SHA-256 hexadecimal identifier.
    """
    payload = {
        "attempt": attempt_id,
        "ledger": ledger_identity,
        "engine": engine,
        "metric_definition": definition,
        "window": window,
    }
    return artifact_id(EVALUATION_NAMESPACE, payload).digest


def attempt_with_evaluation_rows(
    blobs: BlobStore,
    *,
    identity: RunIdentity,
    attempt_number: int,
    ledger_dir: Path,
    window: str,
    config_bytes: bytes,
    code_identity: str | None = None,
) -> Rows:
    """Evaluate a committed episode ledger and return its attempt, evaluation and ledger rows.

    The attempt's outcome is the evaluation's status, so the two cannot disagree. Every
    ledger manifest and chunk is stored as a verified blob; the event rows are read
    from those blobs later, not from the ledger directory.

    Args:
        blobs: Blob store that receives the configuration, manifest and chunk bytes.
        identity: Identity of the run.
        attempt_number: One-based attempt number.
        ledger_dir: Committed episode ledger directory.
        window: Non-empty window the metrics cover, for example a data split name.
        config_bytes: Frozen resolved configuration of the run.
        code_identity: Optional declared source identity. When omitted, the registry computes
            it from the source tree; when given, it is verified against the source tree.

    Returns:
        Rows for ``artifact_refs``, ``run_attempts``, ``evaluations``,
        ``ledger_artifacts`` and ``metrics``.

    Raises:
        ValueError: If the window is empty or a declared code identity is empty.
        CodeIdentityMismatchError: If a declared code identity does not match the source tree.
    """
    if not window or (code_identity is not None and not code_identity):
        raise ValueError("window must be non-empty and a declared code_identity must be non-empty")
    record = evaluate_episode_ledger(ledger_dir)
    ledger = open_episode_ledger(ledger_dir)
    outcome = attempt_rows(
        blobs,
        identity=identity,
        attempt_number=attempt_number,
        engineering_status="succeeded",
        config_bytes=config_bytes,
        code_identity=code_identity,
        scientific_outcome=record.status,
    )
    attempt_id = outcome["run_attempts"][0]["attempt_id"]
    evaluation_id = _evaluation_id(
        attempt_id,
        record.ledger_identity,
        record.engine_version,
        record.metric_definition_version,
        window,
    )
    manifest_ref = blobs.put_file(ledger.directory / MANIFEST_NAME, media_type=MANIFEST_MEDIA_TYPE)
    if manifest_ref.sha256 != record.ledger_identity:
        raise ValueError("ledger manifest digest differs from the evaluation record")
    artifacts = [_artifact_row(blobs, manifest_ref.sha256, MANIFEST_MEDIA_TYPE)]
    ledger_rows: list[dict[str, Any]] = []
    for table in LEDGER_TABLES:
        first_row = 0
        for index, chunk in enumerate(ledger.table_chunks[table]):
            ref = blobs.put_file(
                ledger.directory / chunk.relative_path, media_type=LEDGER_MEDIA_TYPE
            )
            if ref.sha256 != chunk.sha256:
                raise ValueError(f"ledger chunk {chunk.relative_path} differs from its manifest")
            artifacts.append(_artifact_row(blobs, ref.sha256, LEDGER_MEDIA_TYPE))
            ledger_rows.append(
                {
                    "ledger_artifact_id": f"{evaluation_id}/{table}/{index:05d}",
                    "evaluation_id": evaluation_id,
                    "table_name": table,
                    "chunk_index": index,
                    "first_row": first_row,
                    "row_count": chunk.rows,
                    "artifact_sha256": ref.sha256,
                    "relative_path": chunk.relative_path,
                }
            )
            first_row += chunk.rows
    evaluation = {
        "evaluation_id": evaluation_id,
        "attempt_id": attempt_id,
        "ledger_identity": record.ledger_identity,
        "engine_version": record.engine_version,
        "metric_definition_version": record.metric_definition_version,
        "metric_window": window,
        "status": record.status,
        "is_invalid": record.is_invalid,
        "is_breached": record.is_breached,
        "is_incomplete": record.is_incomplete,
        "is_no_trade": record.is_no_trade,
        "is_negative": record.is_negative,
        "reasons": json.dumps(list(record.reasons), sort_keys=True),
        "ledger_rows": json.dumps(dict(record.ledger_rows), sort_keys=True),
    }
    metrics = _metric_rows(evaluation_id, window, record.status, record.reasons, record.metrics)
    return merge_rows(
        outcome,
        {
            "artifact_refs": artifacts,
            "evaluations": [evaluation],
            "ledger_artifacts": ledger_rows,
            "metrics": metrics,
        },
    )


def publish_rows(
    layout: RegistryLayout, producer: str, rows: Mapping[str, Iterable[Mapping[str, Any]]]
) -> Publication:
    """Validate rows and write them as one publication file.

    Args:
        layout: Registry layout.
        producer: Non-empty label of the producing stage.
        rows: Rows keyed by table name.

    Returns:
        The validated publication that was stored.
    """
    publication = publication_from_rows(producer, rows)
    store_publication(layout, publication)
    return publication
