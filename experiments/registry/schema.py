"""Logical tables, vocabularies and DDL of the result registry projection.

The registry is a rebuildable DuckDB projection. Its tables, keys, foreign-key
equivalents and value domains are declared here once. Row validation, the
projection's reconciliation and the SQL DDL all read these declarations, so a
table cannot drift between the validator and the database.

Every identifier in the DDL comes from the constants in this module. Row data is
only ever bound as parameters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

# Read-model v2 adds run_attempts.resume_id. Attempt ids are now
# ``<resume_id>/attempt-NNN`` (training.configuration.variant_registry.attempt_key),
# so they name the resume identity, while run_specs stays keyed by run_id.
REGISTRY_SCHEMA_VERSION: Final = "result-registry.v5"
PUBLICATION_SCHEMA: Final = "qrl.result_registry.publication"
# Publication version 9 adds immutable attempt lifecycle start/terminal events.
# Publication version 8 adds the mixed run-level scientific outcome for one
# registered attempt that owns per-arm evaluations with different exact statuses.
# Version 7 adds the optional model artifact digest to evaluations.
# Version 6 adds candidate label-to-mapping-set registrations, version 4 adds
# Optuna outcomes, version 3 adds baseline promotion evidence, and version 2 adds
# resume identity to run attempts. Older attempt rows lacking that identity are
# refused because it cannot be reconstructed when run specs are in another file.
PUBLICATION_SCHEMA_VERSION: Final = 9
SUPPORTED_PUBLICATION_VERSIONS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

ENGINEERING_STATUSES: Final[tuple[str, ...]] = (
    "pending",
    "running",
    "succeeded",
    "failed",
    "interrupted",
    "blocked",
)
ATTEMPT_EVENT_PHASES: Final[tuple[str, ...]] = ("start", "terminal")
TERMINAL_ENGINEERING_STATUSES: Final[tuple[str, ...]] = (
    "succeeded",
    "failed",
    "interrupted",
    "blocked",
)
NOT_EVALUATED: Final = "not_evaluated"
EVALUATION_STATUSES: Final[tuple[str, ...]] = (
    "complete",
    "breached",
    "incomplete",
    "no_trade",
    "invalid",
)
SCIENTIFIC_OUTCOMES: Final[tuple[str, ...]] = (NOT_EVALUATED, *EVALUATION_STATUSES, "mixed")
VALIDITY_STATES: Final[tuple[str, ...]] = (
    "valid",
    "non_finite",
    "missing",
    "unavailable",
    NOT_EVALUATED,
)
CHECKPOINT_KINDS: Final[tuple[str, ...]] = ("full_resume", "inference_only")
FINDING_STATUSES: Final[tuple[str, ...]] = ("supported", "not_supported", "inconclusive")
PROMOTION_STATUSES: Final[tuple[str, ...]] = ("promoted", "rejected", "blocked")
OPTUNA_TRIAL_STATES: Final[tuple[str, ...]] = ("complete", "failed", "pruned", "rejected")
LEDGER_TABLE_NAMES: Final[tuple[str, ...]] = ("equity", "trades", "account_state", "breach_events")

ColumnKind = Literal["text", "int", "real", "bool"]


@dataclass(frozen=True, slots=True)
class Column:
    """One column of a registry table.

    Attributes:
        name: Column name.
        kind: Value domain: text, int, real or bool.
        nullable: Whether SQL NULL is a legal value. NULL means unavailable, never zero.
        choices: Closed vocabulary the value must belong to, or ``None``.
    """

    name: str
    kind: ColumnKind
    nullable: bool = False
    choices: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class ForeignKey:
    """A single-column reference checked in the projection (foreign-key equivalent).

    Attributes:
        column: Referencing column in this table.
        table: Referenced table.
        ref_column: Referenced key column.
    """

    column: str
    table: str
    ref_column: str


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Declared shape of one logical registry table.

    Attributes:
        name: Table name.
        columns: Columns in storage order.
        primary_key: Columns that identify one row; duplicates are reconciled on these.
        foreign_keys: References that every row must satisfy.
    """

    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    foreign_keys: tuple[ForeignKey, ...] = ()

    @property
    def column_names(self) -> tuple[str, ...]:
        """Return the column names in storage order.

        Returns:
            Column names.
        """
        return tuple(column.name for column in self.columns)


def _text(name: str, *, nullable: bool = False) -> Column:
    """Declare a text column.

    Args:
        name: Column name.
        nullable: Whether NULL is allowed.

    Returns:
        The column declaration.
    """
    return Column(name, "text", nullable=nullable)


def _int(name: str, *, nullable: bool = False) -> Column:
    """Declare a non-negative integer column.

    Args:
        name: Column name.
        nullable: Whether NULL is allowed.

    Returns:
        The column declaration.
    """
    return Column(name, "int", nullable=nullable)


def _real(name: str, *, nullable: bool = False) -> Column:
    """Declare a finite real column.

    Args:
        name: Column name.
        nullable: Whether NULL is allowed.

    Returns:
        The column declaration.
    """
    return Column(name, "real", nullable=nullable)


def _bool(name: str, *, nullable: bool = False) -> Column:
    """Declare a boolean column.

    Args:
        name: Column name.
        nullable: Whether NULL is allowed.

    Returns:
        The column declaration.
    """
    return Column(name, "bool", nullable=nullable)


def _choice(name: str, choices: tuple[str, ...], *, nullable: bool = False) -> Column:
    """Declare a text column restricted to a closed vocabulary.

    Args:
        name: Column name.
        choices: Allowed values.
        nullable: Whether NULL is allowed.

    Returns:
        The column declaration.
    """
    return Column(name, "text", nullable=nullable, choices=choices)


TABLES: Final[tuple[TableSpec, ...]] = (
    TableSpec(
        "datasets",
        (
            _text("dataset_id"),
            _text("root"),
            _text("source_id"),
            _text("instrument_id"),
            _text("event_kind"),
            _int("row_count"),
        ),
        ("dataset_id",),
    ),
    TableSpec(
        "feature_sets",
        (_text("feature_set_id"), _text("digest"), _text("description")),
        ("feature_set_id",),
    ),
    TableSpec(
        "component_versions",
        (
            _text("component_version_id"),
            _text("dimension"),
            _text("component_id"),
            _text("implementation_digest"),
        ),
        ("component_version_id",),
    ),
    TableSpec(
        "study_specs",
        (
            _text("study_id"),
            _text("dataset_id"),
            _text("feature_set_id"),
            _text("question"),
            _int("expected_arm_seed_pairs"),
            _int("expected_unique_runs"),
        ),
        ("study_id",),
        (
            ForeignKey("dataset_id", "datasets", "dataset_id"),
            ForeignKey("feature_set_id", "feature_sets", "feature_set_id"),
        ),
    ),
    TableSpec(
        "run_specs",
        (
            _text("run_id"),
            _text("design_id"),
            _int("seed"),
            _text("resume_id"),
            _text("variant_names"),
            _text("implementation_digests"),
        ),
        ("run_id",),
    ),
    TableSpec(
        "comparison_memberships",
        (
            _text("study_id"),
            _text("arm_label"),
            _int("seed"),
            _text("run_id"),
            _text("variant_name"),
        ),
        ("study_id", "arm_label", "seed"),
        (
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("run_id", "run_specs", "run_id"),
        ),
    ),
    TableSpec(
        "artifact_refs",
        (_text("sha256"), _text("media_type"), _int("size_bytes")),
        ("sha256",),
    ),
    TableSpec(
        "run_attempts",
        (
            _text("attempt_id"),
            _text("run_id"),
            _text("resume_id"),
            _int("attempt_number"),
            _choice("engineering_status", ENGINEERING_STATUSES),
            _choice("scientific_outcome", SCIENTIFIC_OUTCOMES),
            _text("failure_reason", nullable=True),
            _text("config_sha256"),
            _text("code_identity"),
        ),
        ("attempt_id",),
        (
            ForeignKey("run_id", "run_specs", "run_id"),
            ForeignKey("resume_id", "run_specs", "resume_id"),
            ForeignKey("config_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "run_attempt_events",
        (
            _text("attempt_id"),
            _choice("phase", ATTEMPT_EVENT_PHASES),
            _text("run_id"),
            _text("resume_id"),
            _int("attempt_number"),
            _choice("engineering_status", ENGINEERING_STATUSES),
            _int("event_time_ns"),
            _text("failure_reason", nullable=True),
            _text("invocation_config_sha256"),
            _text("attempt_config_sha256", nullable=True),
            _text("code_identity"),
        ),
        ("attempt_id", "phase"),
        (
            ForeignKey("run_id", "run_specs", "run_id"),
            ForeignKey("resume_id", "run_specs", "resume_id"),
            ForeignKey("invocation_config_sha256", "artifact_refs", "sha256"),
            ForeignKey("attempt_config_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "evaluations",
        (
            _text("evaluation_id"),
            _text("attempt_id"),
            _text("ledger_identity"),
            _text("model_artifact_sha256", nullable=True),
            _text("engine_version"),
            _text("metric_definition_version"),
            _text("metric_window"),
            _choice("status", EVALUATION_STATUSES),
            _bool("is_invalid"),
            _bool("is_breached"),
            _bool("is_incomplete"),
            _bool("is_no_trade"),
            _bool("is_negative", nullable=True),
            _text("reasons"),
            _text("ledger_rows"),
        ),
        ("evaluation_id",),
        (
            ForeignKey("attempt_id", "run_attempts", "attempt_id"),
            ForeignKey("ledger_identity", "artifact_refs", "sha256"),
            ForeignKey("model_artifact_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "ledger_artifacts",
        (
            _text("ledger_artifact_id"),
            _text("evaluation_id"),
            _choice("table_name", LEDGER_TABLE_NAMES),
            _int("chunk_index"),
            _int("first_row"),
            _int("row_count"),
            _text("artifact_sha256"),
            _text("relative_path"),
        ),
        ("ledger_artifact_id",),
        (
            ForeignKey("evaluation_id", "evaluations", "evaluation_id"),
            ForeignKey("artifact_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "metrics",
        (
            _text("evaluation_id"),
            _text("metric_name"),
            _text("metric_window"),
            _text("aggregation"),
            _real("value", nullable=True),
            _text("unit"),
            _text("definition"),
            _choice("validity", VALIDITY_STATES),
            _text("validity_reason", nullable=True),
        ),
        ("evaluation_id", "metric_name", "metric_window", "aggregation"),
        (ForeignKey("evaluation_id", "evaluations", "evaluation_id"),),
    ),
    TableSpec(
        "resource_samples",
        (
            _text("attempt_id"),
            _int("sample_index"),
            _text("sampled_at"),
            _real("cpu_seconds", nullable=True),
            _int("peak_rss_bytes", nullable=True),
            _int("gpu_memory_bytes", nullable=True),
        ),
        ("attempt_id", "sample_index"),
        (ForeignKey("attempt_id", "run_attempts", "attempt_id"),),
    ),
    TableSpec(
        "checkpoints",
        (
            _text("checkpoint_id"),
            _text("attempt_id"),
            _text("artifact_sha256"),
            _choice("kind", CHECKPOINT_KINDS),
            _int("step"),
        ),
        ("checkpoint_id",),
        (
            ForeignKey("attempt_id", "run_attempts", "attempt_id"),
            ForeignKey("artifact_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "findings",
        (
            _text("finding_id"),
            _text("study_id"),
            _text("claim"),
            _choice("status", FINDING_STATUSES),
            _text("evidence_sha256", nullable=True),
        ),
        ("finding_id",),
        (
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("evidence_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "baseline_promotions",
        (
            _text("promotion_id"),
            _text("source_run_id"),
            _text("artifact_manifest_sha256"),
            _text("validation_evidence_sha256"),
            _choice("status", PROMOTION_STATUSES),
            _text("decided_at"),
        ),
        ("promotion_id",),
        (
            ForeignKey("source_run_id", "run_specs", "run_id"),
            ForeignKey("artifact_manifest_sha256", "artifact_refs", "sha256"),
            ForeignKey("validation_evidence_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "protocol_bindings",
        (_text("protocol_sha256"), _text("study_id"), _text("run_id"), _text("media_type")),
        ("protocol_sha256", "study_id", "run_id"),
        (
            ForeignKey("protocol_sha256", "artifact_refs", "sha256"),
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("run_id", "run_specs", "run_id"),
        ),
    ),
    TableSpec(
        "candidate_label_contracts",
        (
            _text("contract_id"),
            _text("study_id"),
            _text("run_id"),
            _text("dataset_id"),
            _text("protocol_sha256"),
            _choice("operator", ("gt", "gte", "lt", "lte")),
            _real("threshold"),
            _text("input_unit"),
            _text("payload_sha256"),
        ),
        ("contract_id",),
        (
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("run_id", "run_specs", "run_id"),
            ForeignKey("dataset_id", "datasets", "dataset_id"),
            ForeignKey("protocol_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "candidate_horizon_mappings",
        (
            _text("mapping_id"),
            _text("study_id"),
            _text("run_id"),
            _text("dataset_id"),
            _text("protocol_sha256"),
            _text("proposal_id"),
            _text("anchor_at"),
            _text("cutoff_at"),
            _text("bar_grid_sha256"),
            _text("payload_sha256"),
        ),
        ("mapping_id",),
        (
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("run_id", "run_specs", "run_id"),
            ForeignKey("dataset_id", "datasets", "dataset_id"),
            ForeignKey("protocol_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "candidate_horizon_mapping_sets",
        (
            _text("mapping_set_id"),
            _text("study_id"),
            _text("run_id"),
            _text("dataset_id"),
            _text("protocol_sha256"),
            _text("bar_grid_sha256"),
            _text("mapping_ids_json"),
            _text("payload_sha256"),
        ),
        ("mapping_set_id",),
        (
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("run_id", "run_specs", "run_id"),
            ForeignKey("dataset_id", "datasets", "dataset_id"),
            ForeignKey("protocol_sha256", "artifact_refs", "sha256"),
        ),
    ),
    TableSpec(
        "candidate_label_registrations",
        (
            _text("registration_id"),
            _text("study_id"),
            _text("run_id"),
            _text("dataset_id"),
            _text("protocol_sha256"),
            _text("mapping_set_id"),
            _text("contract_id"),
            _text("payload_sha256"),
        ),
        ("registration_id",),
        (
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("run_id", "run_specs", "run_id"),
            ForeignKey("dataset_id", "datasets", "dataset_id"),
            ForeignKey("protocol_sha256", "artifact_refs", "sha256"),
            ForeignKey("mapping_set_id", "candidate_horizon_mapping_sets", "mapping_set_id"),
            ForeignKey("contract_id", "candidate_label_contracts", "contract_id"),
        ),
    ),
    TableSpec(
        "optuna_trials",
        (
            _text("study_id"),
            _int("trial_number"),
            _text("trial_id"),
            _text("dataset_id"),
            _text("study_design_sha256"),
            _text("objective_sha256"),
            _int("sampler_seed"),
            _choice("state", OPTUNA_TRIAL_STATES),
            _text("params_sha256"),
            _real("value", nullable=True),
            _text("failure_reason", nullable=True),
        ),
        ("study_id", "trial_number"),
        (
            ForeignKey("study_id", "study_specs", "study_id"),
            ForeignKey("dataset_id", "datasets", "dataset_id"),
            ForeignKey("params_sha256", "artifact_refs", "sha256"),
        ),
    ),
)

TABLE_BY_NAME: Final[Mapping[str, TableSpec]] = {table.name: table for table in TABLES}
META_TABLE: Final = "registry_meta"


def _sql_literal(value: str) -> str:
    """Quote a constant vocabulary value for a CHECK constraint.

    Args:
        value: Constant from this module; it is never user input.

    Returns:
        A single-quoted SQL literal.
    """
    return "'" + value.replace("'", "''") + "'"


_SQL_TYPES: Final[Mapping[str, str]] = {
    "text": "VARCHAR",
    "int": "BIGINT",
    "real": "DOUBLE",
    "bool": "BOOLEAN",
}


def _column_ddl(column: Column) -> str:
    """Return the DDL fragment for one column.

    Args:
        column: Declared column.

    Returns:
        Column definition with NOT NULL and CHECK clauses where declared.
    """
    parts = [column.name, _SQL_TYPES[column.kind]]
    if not column.nullable:
        parts.append("NOT NULL")
    text = " ".join(parts)
    if column.choices is not None:
        allowed = ", ".join(_sql_literal(choice) for choice in column.choices)
        text += f" CHECK ({column.name} IN ({allowed}))"
    return text


def ddl_statements() -> tuple[str, ...]:
    """Return the CREATE TABLE statements for the registry projection.

    Returns:
        Statements in dependency order; parents precede children.
    """
    statements = [
        f"CREATE TABLE {META_TABLE} (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)",
    ]
    for table in TABLES:
        body = [_column_ddl(column) for column in table.columns]
        body.append("PRIMARY KEY (" + ", ".join(table.primary_key) + ")")
        statements.append(f"CREATE TABLE {table.name} (" + ", ".join(body) + ")")
    return tuple(statements)


def insert_statement(table: TableSpec) -> str:
    """Return a parameterized INSERT for every column of a table.

    Args:
        table: Table to insert into.

    Returns:
        SQL text with one placeholder per column.
    """
    placeholders = ", ".join("?" for _ in table.columns)
    return f"INSERT INTO {table.name} VALUES ({placeholders})"
