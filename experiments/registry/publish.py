"""Worker-side builders that turn existing canonical outputs into registry rows.

Each builder reads an output the owning package already writes (a variant run
plan, a committed episode ledger, a resolved dataset) and returns typed rows. The
builders never write the read model. They store content-addressed objects in the
blob store and return rows; :func:`publish_rows` then writes one publication
file. Concurrent workers therefore never contend for a database.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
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

from .baseline_promotion import (
    BASELINE_MANIFEST_MEDIA_TYPE as BASELINE_MANIFEST_MEDIA_TYPE,
)
from .baseline_promotion import (
    BASELINE_VALIDATION_MEDIA_TYPE as BASELINE_VALIDATION_MEDIA_TYPE,
)
from .baseline_promotion import (
    _publish_baseline_promotion as _publish_baseline_promotion,
)
from .baseline_promotion import (
    promote_and_publish_baseline as promote_and_publish_baseline,
)
from .baseline_promotion import (
    publish_baseline_promotion as publish_baseline_promotion,
)
from .catalog import EPISODE_AGGREGATION, METRIC_CATALOG
from .code_identity import current_code_identity, verify_code_identity
from .projection import open_registry
from .records import (
    Publication,
    RegistryIntegrityError,
    RegistryLayout,
    _artifact_row,
    publication_from_rows,
    store_publication,
)
from .schema import NOT_EVALUATED, TABLE_BY_NAME

if TYPE_CHECKING:
    from market_data.partitioned_bars import ResolvedDataset

Rows = dict[str, list[dict[str, Any]]]
CONFIG_MEDIA_TYPE = "application/yaml"
LEDGER_MEDIA_TYPE = "application/vnd.apache.parquet"
MANIFEST_MEDIA_TYPE = "application/json"
EVALUATION_NAMESPACE = "result-registry-evaluation"


def _validate_model_artifact_sha256(value: str) -> None:
    """Validate one canonical lowercase SHA-256 digest.

    Args:
        value: Candidate model artifact digest.

    Returns:
        ``None``.

    Raises:
        ValueError: If the value is not a lowercase 64-character hexadecimal digest.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("model_artifact_sha256 must be a lowercase SHA-256 digest")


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


@dataclass(frozen=True, slots=True)
class EvaluationLedgerInput:
    """One per-arm committed ledger and model identity for a shared run attempt.

    Attributes:
        ledger_dir: Committed ledger directory for one evaluated arm.
        window: Unique registered evaluation window for that arm.
        model_artifact_sha256: Optional verified model blob digest used by the arm.
        model_artifact_media_type: Artifact media type recorded with the model digest.
    """

    ledger_dir: Path
    window: str
    model_artifact_sha256: str | None = None
    model_artifact_media_type: str = "application/octet-stream"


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
    model_artifact_sha256: str | None = None,
    model_artifact_media_type: str = "application/octet-stream",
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
        model_artifact_sha256: Optional digest of the exact model artifact used by the
            evaluation. The object must already be present in the blob store.
        model_artifact_media_type: Type/subtype media token recorded for the model artifact
            reference.

    Returns:
        Rows for ``artifact_refs``, ``run_attempts``, ``evaluations``,
        ``ledger_artifacts`` and ``metrics``.

    Raises:
        ValueError: If the window or model digest is invalid, or a declared code identity
            is empty.
        CodeIdentityMismatchError: If a declared code identity does not match the source tree.
    """
    if not window or (code_identity is not None and not code_identity):
        raise ValueError("window must be non-empty and a declared code_identity must be non-empty")
    if model_artifact_sha256 is not None:
        _validate_model_artifact_sha256(model_artifact_sha256)
        if (
            not isinstance(model_artifact_media_type, str)
            or re.fullmatch(
                r"[A-Za-z0-9!#$%&'*+.^_`|~-]+/[A-Za-z0-9!#$%&'*+.^_`|~-]+",
                model_artifact_media_type,
            )
            is None
        ):
            raise ValueError("model_artifact_media_type must be a type/subtype token")
        blobs.verified_path(model_artifact_sha256)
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
    if model_artifact_sha256 is not None:
        artifacts.append(_artifact_row(blobs, model_artifact_sha256, model_artifact_media_type))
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
        "model_artifact_sha256": model_artifact_sha256,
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


def attempt_with_evaluation_ledgers_rows(
    blobs: BlobStore,
    *,
    identity: RunIdentity,
    attempt_number: int,
    evaluations: Sequence[EvaluationLedgerInput],
    config_bytes: bytes,
    code_identity: str | None = None,
    engineering_status: str = "succeeded",
    failure_reason: str | None = None,
) -> Rows:
    """Return one attempt with multiple per-arm evaluations and ledger artifacts.

    Every evaluation keeps its exact ledger status and model identity. The shared
    attempt records that same status when all arms agree, or ``mixed`` when arm
    statuses differ; the projection validates that summary against the exact rows.
    A failed engineering attempt may retain evaluations completed before the failure.

    Args:
        blobs: Blob store that receives configuration, model, and ledger objects.
        identity: Canonical identity of the registered run.
        attempt_number: One-based attempt number shared by all arm evaluations.
        evaluations: Non-empty per-arm committed ledgers with unique windows.
        config_bytes: Frozen resolved run configuration.
        code_identity: Optional source-tree identity verified by the registry.
        engineering_status: Engineering state of the shared attempt.
        failure_reason: Required explanation for failed, interrupted, or blocked attempts.

    Returns:
        Rows containing one run attempt and one evaluation per arm.

    Raises:
        ValueError: If evaluations are empty or windows repeat.
    """
    if not evaluations:
        raise ValueError("at least one arm evaluation is required")
    windows = [item.window for item in evaluations]
    if any(not window for window in windows) or len(windows) != len(set(windows)):
        raise ValueError("arm evaluation windows must be non-empty and unique")
    parts = [
        attempt_with_evaluation_rows(
            blobs,
            identity=identity,
            attempt_number=attempt_number,
            ledger_dir=item.ledger_dir,
            window=item.window,
            config_bytes=config_bytes,
            code_identity=code_identity,
            model_artifact_sha256=item.model_artifact_sha256,
            model_artifact_media_type=item.model_artifact_media_type,
        )
        for item in evaluations
    ]
    statuses = {row["status"] for part in parts for row in part["evaluations"]}
    attempt_outcome = next(iter(statuses)) if len(statuses) == 1 else "mixed"
    unique: Rows = {}
    for table_name in parts[0]:
        if table_name == "run_attempts":
            attempt = dict(parts[0][table_name][0])
            attempt["scientific_outcome"] = attempt_outcome
            unique[table_name] = [attempt]
            continue
        primary_key = TABLE_BY_NAME[table_name].primary_key
        by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        for part in parts:
            for row in part[table_name]:
                key = tuple(row[name] for name in primary_key)
                previous = by_key.get(key)
                if previous is not None and previous != row:
                    raise RegistryIntegrityError(
                        f"per-arm registry rows conflict for {table_name} key {key!r}"
                    )
                by_key[key] = row
        unique[table_name] = list(by_key.values())
    if len(unique.get("run_attempts", ())) != 1:
        raise RegistryIntegrityError("per-arm evaluation rows do not share one run attempt")
    unique["run_attempts"][0]["engineering_status"] = engineering_status
    unique["run_attempts"][0]["failure_reason"] = failure_reason
    return unique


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
    payload = publication.to_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    path = layout.publications / f"{digest}.json"
    try:
        store_publication(layout, publication)
    except Exception:
        try:
            if path.read_bytes() == payload:
                return publication
        except OSError:
            pass
        raise
    return publication


def publish_candidate_label_contract(
    layout: RegistryLayout,
    *,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    mapping_set_id: str,
    operator: str,
    threshold: float,
    producer: str = "candidate-label-contract",
) -> Publication:
    """Publish a label rule and its immutable mapping-set registration atomically.

    Args:
        layout: Registry layout containing the study, run, dataset, and protocol artifact.
        study_id: Registered study identity.
        run_id: Run that is a member of the study.
        dataset_id: Dataset registered to the study.
        protocol_sha256: Digest of a registered protocol artifact.
        mapping_set_id: Exact immutable proposal-to-mapping inventory identity.
        operator: Comparison operator for the label threshold.
        threshold: Finite threshold in R units.
        producer: Publication producer label.

    Returns:
        The stored canonical publication.

    Raises:
        ValueError: If the operator, threshold, dataset identity, or digest is invalid.
        RegistryIntegrityError: If the context is not registered or registry integrity fails.

    The criterion identity is the digest of its complete context and rule payload. No
    Python callable is accepted or serialized. Reusing an identity with changed values
    is rejected by the ordinary immutable publication reconciliation.
    """
    if operator not in {"gt", "gte", "lt", "lte"}:
        raise ValueError("unsupported candidate label operator")
    if not math.isfinite(float(threshold)):
        raise ValueError("candidate label threshold must be finite")
    if not dataset_id.strip():
        raise ValueError("dataset_id must be non-empty and registered")
    for name, value in (("protocol_sha256", protocol_sha256), ("mapping_set_id", mapping_set_id)):
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    blobs = BlobStore(layout.blobs)
    try:
        path = blobs.verified_path(protocol_sha256)
        protocol_bytes = path.read_bytes()
    except Exception as exc:
        raise RegistryIntegrityError("candidate label protocol blob fails verification") from exc
    if hashlib.sha256(protocol_bytes).hexdigest() != protocol_sha256:
        raise RegistryIntegrityError("candidate label protocol blob fails verification")
    con = open_registry(layout, blobs)
    try:
        context = con.execute(
            "SELECT s.dataset_id FROM study_specs s "
            "JOIN comparison_memberships m ON m.study_id = s.study_id "
            "JOIN protocol_bindings p ON p.protocol_sha256 = ? "
            "AND p.study_id = s.study_id AND p.run_id = m.run_id "
            "WHERE s.study_id = ? AND m.run_id = ?",
            (protocol_sha256, study_id, run_id),
        ).fetchone()
        if context is None:
            raise RegistryIntegrityError("candidate label context is not registered")
        if context[0] != dataset_id:
            raise RegistryIntegrityError(
                "candidate label dataset_id differs from its registered study"
            )
        from .queries import (
            _resolve_candidate_horizon_mapping_set_record,
            resolve_candidate_horizon_mapping,
        )

        mapping_set = _resolve_candidate_horizon_mapping_set_record(
            con,
            study_id=study_id,
            run_id=run_id,
            dataset_id=dataset_id,
            protocol_sha256=protocol_sha256,
            mapping_set_id=mapping_set_id,
        )
        entries = json.loads(mapping_set["mapping_ids_json"])
        for proposal_id, concrete_mapping_id in entries:
            resolve_candidate_horizon_mapping(
                con,
                blobs=blobs,
                study_id=study_id,
                run_id=run_id,
                dataset_id=dataset_id,
                protocol_sha256=protocol_sha256,
                proposal_id=proposal_id,
                mapping_id=concrete_mapping_id,
                bar_grid_sha256=mapping_set["bar_grid_sha256"],
            )
    except LookupError as exc:
        raise RegistryIntegrityError("candidate label mapping set is absent or unbound") from exc
    finally:
        con.close()
    payload = {
        "study_id": study_id,
        "run_id": run_id,
        "dataset_id": dataset_id,
        "protocol_sha256": protocol_sha256,
        "operator": operator,
        "threshold": float(threshold),
        "input_unit": "R",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    registration_payload = {
        "study_id": study_id,
        "run_id": run_id,
        "dataset_id": dataset_id,
        "protocol_sha256": protocol_sha256,
        "mapping_set_id": mapping_set_id,
        "contract_id": digest,
    }
    registration_digest = hashlib.sha256(
        json.dumps(
            registration_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    return publish_rows(
        layout,
        producer,
        {
            "candidate_label_contracts": [
                {
                    "contract_id": digest,
                    **payload,
                    "payload_sha256": digest,
                }
            ],
            "candidate_label_registrations": [
                {
                    "registration_id": registration_digest,
                    **registration_payload,
                    "payload_sha256": registration_digest,
                }
            ],
        },
    )


def publish_candidate_horizon_mapping(
    layout: RegistryLayout,
    *,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    proposal_id: str,
    anchor_at: str,
    cutoff_at: str,
    bar_grid_sha256: str,
    producer: str = "candidate-horizon-mapping",
) -> Publication:
    """Publish one caller-declared concrete proposal cutoff mapping.

    The registry stores the supplied anchor and cutoff; it does not infer a horizon
    rule, duration, bar count, or session policy. The content identity binds those
    values to the exact registered study/run/dataset/protocol and complete grid.

    Args:
        layout: Registry publication and blob-store locations.
        study_id: Registered study identity.
        run_id: Run registered as a member of ``study_id``.
        dataset_id: Dataset registered to ``study_id``.
        protocol_sha256: Digest of the protocol artifact bound to the study/run.
        proposal_id: Proposal whose caller-declared cutoff is recorded.
        anchor_at: ISO timestamp for the caller-declared proposal anchor.
        cutoff_at: ISO timestamp for the caller-declared cutoff.
        bar_grid_sha256: Digest of the complete M1 grid used by the mapping.
        producer: Publication provenance label.

    Returns:
        The immutable publication containing the mapping row.

    Raises:
        ValueError: If identities, digests, timestamps, or cutoff chronology are invalid.
        RegistryIntegrityError: If the registered context or verified protocol bytes are invalid.
    """
    from datetime import datetime

    if not proposal_id.strip():
        raise ValueError("proposal_id must be non-empty")
    for name, value in (("protocol_sha256", protocol_sha256), ("bar_grid_sha256", bar_grid_sha256)):
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    try:
        anchor = datetime.fromisoformat(anchor_at.replace("Z", "+00:00"))
        cutoff = datetime.fromisoformat(cutoff_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("horizon anchor and cutoff must be ISO timestamps") from exc
    if anchor.tzinfo is None or cutoff.tzinfo is None:
        raise ValueError("horizon anchor and cutoff must be timezone-aware")
    if cutoff < anchor:
        raise ValueError("horizon cutoff cannot precede its anchor")
    payload = {
        "study_id": study_id,
        "run_id": run_id,
        "dataset_id": dataset_id,
        "protocol_sha256": protocol_sha256,
        "proposal_id": proposal_id,
        "anchor_at": anchor_at,
        "cutoff_at": cutoff_at,
        "bar_grid_sha256": bar_grid_sha256,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    blobs = BlobStore(layout.blobs)
    try:
        protocol_bytes = blobs.verified_path(protocol_sha256).read_bytes()
    except Exception as exc:
        raise RegistryIntegrityError("candidate horizon protocol blob fails verification") from exc
    if hashlib.sha256(protocol_bytes).hexdigest() != protocol_sha256:
        raise RegistryIntegrityError("candidate horizon protocol blob fails verification")
    con = open_registry(layout, blobs)
    try:
        context = con.execute(
            "SELECT s.dataset_id FROM study_specs s "
            "JOIN comparison_memberships m ON m.study_id = s.study_id "
            "JOIN protocol_bindings p ON p.protocol_sha256 = ? "
            "AND p.study_id = s.study_id AND p.run_id = m.run_id "
            "WHERE s.study_id = ? AND m.run_id = ?",
            (protocol_sha256, study_id, run_id),
        ).fetchone()
    finally:
        con.close()
    if context is None or context[0] != dataset_id:
        raise RegistryIntegrityError("candidate horizon context is not registered")
    return publish_rows(
        layout,
        producer,
        {
            "candidate_horizon_mappings": [
                {
                    "mapping_id": digest,
                    **payload,
                    "payload_sha256": digest,
                }
            ]
        },
    )


def publish_candidate_horizon_mapping_set(
    layout: RegistryLayout,
    *,
    study_id: str,
    run_id: str,
    dataset_id: str,
    protocol_sha256: str,
    bar_grid_sha256: str,
    proposal_mapping_ids: Mapping[str, str],
    producer: str = "candidate-horizon-mapping-set",
) -> Publication:
    """Publish the exact immutable inventory of proposal-to-mapping identities.

    Args:
        layout: Registry publication and blob-store locations.
        study_id: Registered study identity.
        run_id: Run registered as a member of ``study_id``.
        dataset_id: Dataset registered to ``study_id``.
        protocol_sha256: Digest of the protocol artifact bound to the study/run.
        bar_grid_sha256: Digest shared by every concrete mapping in the inventory.
        proposal_mapping_ids: Non-empty mapping from proposal IDs to registered mapping IDs.
        producer: Publication provenance label.

    Returns:
        The immutable publication containing the mapping-set row.

    Raises:
        ValueError: If digests or mapping identities are invalid, or the inventory is empty
            or contains repeated mapping identities.
        RegistryIntegrityError: If the context, protocol bytes, or any referenced mapping row
            is absent, corrupt, or bound to different context or grid values.
    """
    for name, value in (("protocol_sha256", protocol_sha256), ("bar_grid_sha256", bar_grid_sha256)):
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    if not isinstance(proposal_mapping_ids, Mapping):
        raise ValueError("proposal mapping inventory must be a mapping")
    if not proposal_mapping_ids:
        raise ValueError("a horizon mapping set must contain at least one proposal mapping")
    if any(
        not isinstance(proposal, str) or not isinstance(mapping, str)
        for proposal, mapping in proposal_mapping_ids.items()
    ):
        raise ValueError("proposal mapping inventory identities must be strings")
    entries = sorted(proposal_mapping_ids.items())
    if any(not proposal.strip() or not mapping.strip() for proposal, mapping in entries):
        raise ValueError("proposal and mapping identities must be non-empty")
    if len({proposal for proposal, _ in entries}) != len(entries):
        raise ValueError("proposal mapping inventory contains duplicate proposals")
    if len({mapping for _, mapping in entries}) != len(entries):
        raise ValueError("proposal mapping inventory contains duplicate mapping identities")
    blobs = BlobStore(layout.blobs)
    try:
        protocol_bytes = blobs.verified_path(protocol_sha256).read_bytes()
    except Exception as exc:
        raise RegistryIntegrityError("candidate horizon protocol blob fails verification") from exc
    if hashlib.sha256(protocol_bytes).hexdigest() != protocol_sha256:
        raise RegistryIntegrityError("candidate horizon protocol blob fails verification")
    con = open_registry(layout, blobs)
    try:
        context = con.execute(
            "SELECT s.dataset_id FROM study_specs s JOIN comparison_memberships m "
            "ON m.study_id = s.study_id JOIN protocol_bindings p ON p.protocol_sha256 = ? "
            "AND p.study_id = s.study_id AND p.run_id = m.run_id "
            "WHERE s.study_id = ? AND m.run_id = ?",
            (protocol_sha256, study_id, run_id),
        ).fetchone()
        if context is None or context[0] != dataset_id:
            raise RegistryIntegrityError("candidate horizon mapping-set context is not registered")
        from .queries import resolve_candidate_horizon_mapping

        for proposal_id, mapping_id in entries:
            try:
                mapping = resolve_candidate_horizon_mapping(
                    con,
                    blobs=blobs,
                    study_id=study_id,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    protocol_sha256=protocol_sha256,
                    proposal_id=proposal_id,
                    mapping_id=mapping_id,
                    bar_grid_sha256=bar_grid_sha256,
                )
            except LookupError as exc:
                raise RegistryIntegrityError(
                    "horizon mapping-set entry is absent or unbound"
                ) from exc
            if mapping["proposal_id"] != proposal_id:
                raise RegistryIntegrityError("horizon mapping-set entry is absent or unbound")
    finally:
        con.close()
    mapping_ids_json = json.dumps(entries, separators=(",", ":"), ensure_ascii=False)
    payload = {
        "study_id": study_id,
        "run_id": run_id,
        "dataset_id": dataset_id,
        "protocol_sha256": protocol_sha256,
        "bar_grid_sha256": bar_grid_sha256,
        "mapping_ids_json": mapping_ids_json,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return publish_rows(
        layout,
        producer,
        {
            "candidate_horizon_mapping_sets": [
                {
                    "mapping_set_id": digest,
                    **payload,
                    "payload_sha256": digest,
                }
            ]
        },
    )


def register_protocol_binding(
    layout: RegistryLayout,
    *,
    study_id: str,
    run_id: str,
    protocol_sha256: str,
    media_type: str,
    producer: str = "protocol-binding",
) -> Publication:
    """Bind verified protocol bytes to one registered study and run.

    The registry records a caller assertion about role and context; it cannot
    authenticate who authored the bytes or whether the assertion is truthful.

    Args:
        layout: Registry and blob-store locations for the publication.
        study_id: Registered study whose protocol is being bound.
        run_id: Registered run belonging to ``study_id``.
        protocol_sha256: Digest of protocol bytes already present in the blob store.
        media_type: Registered artifact media type that must match the blob record.
        producer: Provenance label stored with the publication; defaults to
            ``"protocol-binding"``.

    Returns:
        The publication record for the verified protocol binding.

    Raises:
        RegistryIntegrityError: If the blob is absent or corrupt, or its study, run,
            digest, or artifact metadata is not registered consistently.
    """
    blobs = BlobStore(layout.blobs)
    try:
        path = blobs.verified_path(protocol_sha256)
        size = path.stat().st_size
    except Exception as exc:
        raise RegistryIntegrityError("protocol blob is missing or corrupt") from exc
    con = open_registry(layout, blobs)
    try:
        context = con.execute(
            "SELECT s.dataset_id FROM study_specs s "
            "JOIN comparison_memberships m ON m.study_id=s.study_id "
            "WHERE s.study_id=? AND m.run_id=?",
            (study_id, run_id),
        ).fetchone()
        if context is None:
            raise RegistryIntegrityError("protocol binding study/run is not registered")
        artifact = con.execute(
            "SELECT media_type,size_bytes FROM artifact_refs WHERE sha256=?", (protocol_sha256,)
        ).fetchone()
        if artifact is None or artifact != (media_type, size):
            raise RegistryIntegrityError(
                "protocol blob lacks matching registered artifact metadata"
            )
    finally:
        con.close()
    return publish_rows(
        layout,
        producer,
        {
            "protocol_bindings": [
                {
                    "protocol_sha256": protocol_sha256,
                    "study_id": study_id,
                    "run_id": run_id,
                    "media_type": media_type,
                }
            ]
        },
    )
