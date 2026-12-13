"""Synthetic fixtures for the result registry: a variant plan, committed ledgers and publications.

Everything here is plain data built in the test's temporary directory. The variant
plan uses the synthetic catalog fixture, and the ledgers are written by the
existing episode-ledger writer, so the registry is exercised through the same
outputs the production workers produce.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from artifacts.blobs import BlobStore
from configuration.paths import repository_root
from evaluation.ledger import EpisodeLedgerSpec, write_episode_ledger
from experiments.registry.code_identity import current_code_identity
from experiments.registry.publish import (
    StudyFields,
    attempt_rows,
    attempt_with_evaluation_rows,
    merge_rows,
    plan_rows,
    publish_rows,
)
from experiments.registry.records import RegistryLayout
from training.configuration.variant_registry import (
    EffectiveVariant,
    RunIdentity,
    RunPlan,
    compose_variant,
    load_component_registry,
    plan_comparison_runs,
)

ROOT = repository_root(__file__)
FIXTURES = ROOT / "tests" / "fixtures" / "variant_registry"
STUDY = "fam_one"
# The publishers verify the declared code identity against the source tree, so fixtures declare
# the identity of the tree under test.
CODE = current_code_identity()
WINDOW = "holdout"

SYNTHETIC_SELECTION = {
    "dataset": "continuous",
    "fold": "holdout",
    "fit_scope": "train_only",
    "feature_set": "full_features",
    "observation": "base_obs",
    "action_schema": "discrete_actions",
    "encoder": "enc_a",
    "algorithm": "alg_a",
    "reward": "dsr",
    "execution": "flat_exec",
    "risk": "static_risk",
    "backend": "be_auto",
    "performance_profile": "pf_subproc",
}


def scalar(con: Any, sql: str, params: Sequence[Any] = ()) -> Any:
    """Return the first column of the only row a query returns.

    Args:
        con: Connection to run the query on.
        sql: Constant SQL text.
        params: Bound parameters.

    Returns:
        The single value.

    Raises:
        AssertionError: If the query returns no row.
    """
    cursor = con.execute(sql, list(params)) if params else con.execute(sql)
    row = cursor.fetchone()
    if row is None:
        raise AssertionError(f"query returned no row: {sql}")
    return row[0]


def synthetic_effective() -> tuple[dict[str, Any], RunPlan, dict[str, EffectiveVariant]]:
    """Return the families, plan and effective variants of the synthetic study.

    Arm ``A`` runs variant ``shared`` on seeds 1 and 2; arm ``B`` runs variant ``other``
    on seed 1. The study therefore has three arm-seed pairs and three unique runs.

    Returns:
        The family description, the deduplicated plan and the effective variants.
    """
    catalog = copy.deepcopy(
        yaml.safe_load((FIXTURES / "synthetic_catalog.yaml").read_text(encoding="utf-8"))
    )
    registry = load_component_registry(catalog, root=ROOT)
    shared = compose_variant(
        registry, name="shared", selection=SYNTHETIC_SELECTION, budget=10, seeds=(1, 2)
    )
    other = compose_variant(
        registry,
        name="other",
        selection={**SYNTHETIC_SELECTION, "reward": "pnl"},
        budget=10,
        seeds=(1,),
    )
    effective = {"shared": shared, "other": other}
    family: dict[str, Any] = {
        "id": STUDY,
        "entries": [{"variant": "shared", "label": "A"}, {"variant": "other", "label": "B"}],
    }
    plan = plan_comparison_runs([family], effective)
    return {"families": [family]}, plan, effective


def study_fields() -> dict[str, StudyFields]:
    """Return the study fields used by the synthetic study.

    Returns:
        Study fields keyed by family identifier.
    """
    return {
        STUDY: StudyFields(dataset_id="ds-synthetic", feature_set_id="fs-synthetic", question="q")
    }


def dataset_and_feature_rows() -> dict[str, list[dict[str, Any]]]:
    """Return the dataset and feature-set rows the synthetic study refers to.

    Returns:
        Rows for ``datasets`` and ``feature_sets``.
    """
    return {
        "datasets": [
            {
                "dataset_id": "ds-synthetic",
                "root": "/synthetic/store",
                "source_id": "synthetic",
                "instrument_id": "US100.cash",
                "event_kind": "bar",
                "row_count": 3,
            }
        ],
        "feature_sets": [
            {
                "feature_set_id": "fs-synthetic",
                "digest": "0" * 64,
                "description": "synthetic feature set",
            }
        ],
    }


def spec(*, completed: bool | None = True, n_sessions: int = 2) -> EpisodeLedgerSpec:
    """Return a run-level ledger spec for a synthetic episode.

    Args:
        completed: Declared split completion.
        n_sessions: Session count.

    Returns:
        The spec.
    """
    return EpisodeLedgerSpec(
        initial_balance=100.0,
        periods_per_year=4,
        n_sessions=n_sessions,
        n_breach_sessions=0,
        breach_count=0,
        completed_data_split=completed,
        account_state_trace_complete=True,
    )


def write_scenario(directory: Path, scenario: str) -> Path:
    """Write one synthetic committed ledger and return its directory.

    Scenarios: ``complete`` has one closed winning position; ``no_trade`` has equity
    but no fill.

    Args:
        directory: New ledger directory.
        scenario: Scenario name.

    Returns:
        The ledger directory.

    Raises:
        ValueError: If the scenario is unknown.
    """
    if scenario == "complete":
        equity: list[float | None] = [110.0, 99.0, 108.9]
        trades: list[dict[str, Any]] = [
            _lifecycle("p1", "open"),
            _lifecycle("p1", "close", pnl=8.9, net_pnl=8.9, complete=True),
        ]
    elif scenario == "no_trade":
        equity = [100.0, 100.5, 100.25]
        trades = []
    else:
        raise ValueError(f"unknown scenario {scenario}")
    write_episode_ledger(
        directory,
        spec(),
        equity=equity,
        trades=trades,
        account_state=[
            {
                "session_id": 0,
                "equity": value,
                "session_start_equity": 100.0,
                "cumulative_payouts": 0.0,
            }
            for value in equity
        ],
        breach_events=[],
        chunk_rows=2,
    )
    return directory


def _lifecycle(
    position: str,
    event: str,
    *,
    pnl: float | None = None,
    net_pnl: float | None = None,
    complete: bool | None = None,
) -> dict[str, Any]:
    """Return one position lifecycle row in the ledger writer's input shape.

    Args:
        position: Position identifier.
        event: Event type, ``open`` or ``close``.
        pnl: Realized PnL of the fill.
        net_pnl: Net PnL of the fill.
        complete: Whether the position is finally closed.

    Returns:
        The row mapping.
    """
    return {
        "position_id": position,
        "type": event,
        "pnl": pnl,
        "net_pnl": net_pnl,
        "position_complete": complete,
        "position_net_pnl": net_pnl,
    }


def scenario_for(variant: str, seed: int) -> str:
    """Return the ledger scenario that the synthetic study gives one run.

    Args:
        variant: Variant name.
        seed: Seed.

    Returns:
        Scenario name.
    """
    if variant == "shared" and seed == 1:
        return "complete"
    if variant == "shared":
        return "no_trade"
    return "failed"


def config_bytes(variant: str, seed: int) -> bytes:
    """Return the synthetic resolved configuration bytes of one run.

    Args:
        variant: Variant name.
        seed: Seed.

    Returns:
        YAML bytes.
    """
    return f"variant: {variant}\nseed: {seed}\n".encode()


def publish_study(
    layout: RegistryLayout, work: Path, *, split_workers: bool = True
) -> tuple[RunPlan, dict[str, EffectiveVariant]]:
    """Publish the whole synthetic study: plan, datasets, attempts and evaluations.

    Plan rows, dataset rows and each run's attempt are published as separate
    publications, the way separate stages would publish them. The shared run's first
    attempt is published twice, with identical content, to exercise deduplication.

    Args:
        layout: Registry layout to publish into.
        work: Scratch directory where ledgers are written.
        split_workers: Publish one publication per run instead of one for all runs.

    Returns:
        The plan and the effective variants.
    """
    families, plan, effective = synthetic_effective()
    blobs = BlobStore(layout.blobs)
    publish_rows(
        layout,
        "planner",
        merge_rows(
            dataset_and_feature_rows(),
            plan_rows(families["families"], plan, effective, study_fields()),
        ),
    )
    for run in plan.runs:
        variant = run.variants[0]
        seed = run.identity.seed
        rows = run_rows(blobs, work, run.identity, variant, seed)
        publish_rows(layout, f"worker-{variant}-{seed}", rows)
        if variant == "shared" and seed == 1 and split_workers:
            publish_rows(layout, "retry-shared-1", rows)
    return plan, effective


def run_rows(
    blobs: BlobStore, work: Path, identity: RunIdentity, variant: str, seed: int
) -> Mapping[str, Sequence[Mapping[str, Any]]]:
    """Return the attempt rows one run's worker publishes.

    Args:
        blobs: Blob store for configuration and ledger objects.
        work: Scratch directory for the ledger.
        identity: Run identity.
        variant: Variant name.
        seed: Seed.

    Returns:
        Rows for the run's single attempt.
    """
    scenario = scenario_for(variant, seed)
    if scenario == "failed":
        return attempt_rows(
            blobs,
            identity=identity,
            attempt_number=1,
            engineering_status="failed",
            config_bytes=config_bytes(variant, seed),
            code_identity=CODE,
            failure_reason="worker exited with status 137",
        )
    ledger_dir = write_scenario(work / f"{variant}-{seed}-ledger", scenario)
    return attempt_with_evaluation_rows(
        blobs,
        identity=identity,
        attempt_number=1,
        ledger_dir=ledger_dir,
        window=WINDOW,
        config_bytes=config_bytes(variant, seed),
        code_identity=CODE,
    )


def dataset_only_publication(layout: RegistryLayout, dataset_id: str, producer: str) -> None:
    """Publish one standalone dataset row, for tests that need a new publication.

    Args:
        layout: Registry layout.
        dataset_id: Dataset identity to publish.
        producer: Producer label.
    """
    publish_rows(
        layout,
        producer,
        {
            "datasets": [
                {
                    "dataset_id": dataset_id,
                    "root": f"/synthetic/{dataset_id}",
                    "source_id": "synthetic",
                    "instrument_id": "US100.cash",
                    "event_kind": "bar",
                    "row_count": 1,
                }
            ]
        },
    )
