"""Synthetic contracts for immutable registered candidate-label criteria."""

from __future__ import annotations

import hashlib
import json

import duckdb
import pytest

from artifacts.blobs import BlobStore
from experiments.registry.projection import open_registry
from experiments.registry.publish import (
    publish_candidate_horizon_mapping,
    publish_candidate_horizon_mapping_set,
    publish_candidate_label_contract,
    publish_rows,
    register_protocol_binding,
)
from experiments.registry.queries import (
    resolve_candidate_horizon_mapping,
    resolve_candidate_horizon_mapping_from_set,
    resolve_candidate_label_contract,
)
from experiments.registry.records import RegistryIntegrityError, RegistryLayout

DATASET = "synthetic-dataset"
PROTOCOL = hashlib.sha256(b"protocol fixture").hexdigest()
MAPPING_IDS_JSON = json.dumps([["proposal", "e" * 64]], separators=(",", ":"))
MAPPING_SET_PAYLOAD = {
    "study_id": "study",
    "run_id": "run",
    "dataset_id": DATASET,
    "protocol_sha256": PROTOCOL,
    "bar_grid_sha256": "a" * 64,
    "mapping_ids_json": MAPPING_IDS_JSON,
}
MAPPING_SET_ID = hashlib.sha256(
    json.dumps(MAPPING_SET_PAYLOAD, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


def _publish_mapping_set(layout: RegistryLayout) -> str:
    mapping = publish_candidate_horizon_mapping(
        layout,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        proposal_id="proposal",
        anchor_at="2025-01-02T10:00:00+00:00",
        cutoff_at="2025-01-02T10:07:00+00:00",
        bar_grid_sha256="a" * 64,
    )
    mapping_set_id = publish_candidate_horizon_mapping_set(
        layout,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        bar_grid_sha256="a" * 64,
        proposal_mapping_ids={
            "proposal": mapping.tables["candidate_horizon_mappings"][0]["mapping_id"]
        },
    ).tables["candidate_horizon_mapping_sets"][0]["mapping_set_id"]
    assert isinstance(mapping_set_id, str)
    return mapping_set_id


def _register_context(layout: RegistryLayout) -> None:
    BlobStore(layout.blobs).put_bytes(b"protocol fixture", media_type="application/json")
    publish_rows(
        layout,
        "test-registration",
        {
            "datasets": [
                {
                    "dataset_id": DATASET,
                    "root": "dataset",
                    "source_id": "fixture",
                    "instrument_id": "US100",
                    "event_kind": "quote",
                    "row_count": 1,
                }
            ],
            "feature_sets": [
                {"feature_set_id": "features", "digest": "features", "description": "fixture"}
            ],
            "study_specs": [
                {
                    "study_id": "study",
                    "dataset_id": DATASET,
                    "feature_set_id": "features",
                    "question": "fixture",
                    "expected_arm_seed_pairs": 1,
                    "expected_unique_runs": 1,
                }
            ],
            "run_specs": [
                {
                    "run_id": "run",
                    "design_id": "design",
                    "seed": 1,
                    "resume_id": "resume",
                    "variant_names": '["variant"]',
                    "implementation_digests": "{}",
                }
            ],
            "comparison_memberships": [
                {
                    "study_id": "study",
                    "arm_label": "arm",
                    "seed": 1,
                    "run_id": "run",
                    "variant_name": "variant",
                }
            ],
            "artifact_refs": [
                {
                    "sha256": PROTOCOL,
                    "media_type": "application/json",
                    "size_bytes": len(b"protocol fixture"),
                }
            ],
        },
    )
    register_protocol_binding(
        layout,
        study_id="study",
        run_id="run",
        protocol_sha256=PROTOCOL,
        media_type="application/json",
    )


def test_contract_publication_is_content_addressed_and_explicit(tmp_path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    mapping_set_id = _publish_mapping_set(layout)
    first = publish_candidate_label_contract(
        layout,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        mapping_set_id=mapping_set_id,
        operator="gte",
        threshold=0.25,
    )
    repeated = publish_candidate_label_contract(
        layout,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        mapping_set_id=mapping_set_id,
        operator="gte",
        threshold=0.25,
    )
    changed = publish_candidate_label_contract(
        layout,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        mapping_set_id=mapping_set_id,
        operator="gte",
        threshold=0.5,
    )
    assert first.digest() == repeated.digest()
    assert first.digest() != changed.digest()
    registration = first.tables["candidate_label_registrations"][0]
    assert registration["mapping_set_id"] == mapping_set_id
    assert (
        registration["contract_id"] == first.tables["candidate_label_contracts"][0]["contract_id"]
    )
    assert len(list(layout.publications.glob("*.json"))) == 6
    with pytest.raises(RegistryIntegrityError, match="mapping set"):
        publish_candidate_label_contract(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id="f" * 64,
            operator="gte",
            threshold=0.25,
        )
    with pytest.raises(ValueError, match="finite"):
        publish_candidate_label_contract(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id=mapping_set_id,
            operator="gte",
            threshold=float("inf"),
        )


def test_horizon_mapping_publication_resolves_exact_concrete_mapping(tmp_path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    kwargs = dict(
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        proposal_id="proposal-1",
        anchor_at="2025-01-02T10:00:00+00:00",
        cutoff_at="2025-01-02T10:07:00+00:00",
        bar_grid_sha256="a" * 64,
    )
    publication = publish_candidate_horizon_mapping(layout, **kwargs)
    repeated = publish_candidate_horizon_mapping(layout, **kwargs)
    assert publication.digest() == repeated.digest()
    mapping_id = ""
    for path in layout.publications.glob("*.json"):
        tables = json.loads(path.read_text())["tables"]
        if "candidate_horizon_mappings" in tables:
            mapping_id = tables["candidate_horizon_mappings"][0]["mapping_id"]
    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        resolved = resolve_candidate_horizon_mapping(
            con,
            blobs=BlobStore(layout.blobs),
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            proposal_id="proposal-1",
            mapping_id=mapping_id,
            bar_grid_sha256="a" * 64,
        )
    finally:
        con.close()
    assert resolved["anchor_at"] == kwargs["anchor_at"]
    assert resolved["cutoff_at"] == kwargs["cutoff_at"]
    with pytest.raises(LookupError):
        con = open_registry(layout, BlobStore(layout.blobs))
        try:
            resolve_candidate_horizon_mapping(
                con,
                blobs=BlobStore(layout.blobs),
                study_id="study",
                run_id="run",
                dataset_id=DATASET,
                protocol_sha256=PROTOCOL,
                proposal_id="proposal-1",
                mapping_id=mapping_id,
                bar_grid_sha256="b" * 64,
            )
        finally:
            con.close()


@pytest.mark.parametrize(
    ("anchor_at", "cutoff_at", "error"),
    [
        ("2025-01-02T10:00:00", "2025-01-02T10:07:00+00:00", "timezone-aware"),
        ("2025-01-02T10:08:00+00:00", "2025-01-02T10:07:00+00:00", "precedes"),
    ],
)
def test_horizon_mapping_resolution_rejects_rehashed_invalid_registry_timestamps(
    tmp_path, anchor_at: str, cutoff_at: str, error: str
) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    payload = {
        "study_id": "study",
        "run_id": "run",
        "dataset_id": DATASET,
        "protocol_sha256": PROTOCOL,
        "proposal_id": "proposal-1",
        "anchor_at": anchor_at,
        "cutoff_at": cutoff_at,
        "bar_grid_sha256": "a" * 64,
    }
    publish_candidate_horizon_mapping(
        layout,
        **{
            **payload,
            "anchor_at": "2025-01-02T10:00:00+00:00",
            "cutoff_at": "2025-01-02T10:07:00+00:00",
        },
    )
    con = open_registry(layout, BlobStore(layout.blobs))
    con.close()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    con = duckdb.connect(str(layout.database))
    try:
        con.execute(
            "UPDATE candidate_horizon_mappings SET mapping_id = ?, anchor_at = ?, payload_sha256 = ?",
            (digest, payload["anchor_at"], digest),
        )
    finally:
        con.close()
    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        with pytest.raises(RegistryIntegrityError, match=error):
            resolve_candidate_horizon_mapping(
                con,
                blobs=BlobStore(layout.blobs),
                study_id="study",
                run_id="run",
                dataset_id=DATASET,
                protocol_sha256=PROTOCOL,
                proposal_id="proposal-1",
                mapping_id=digest,
                bar_grid_sha256="a" * 64,
            )
    finally:
        con.close()


def test_horizon_mapping_set_resolves_only_inventory_members(tmp_path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    mapping_ids = {}
    for proposal_id, minute in (("proposal-1", "07"), ("proposal-2", "08")):
        publication = publish_candidate_horizon_mapping(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            proposal_id=proposal_id,
            anchor_at="2025-01-02T10:00:00+00:00",
            cutoff_at=f"2025-01-02T10:{minute}:00+00:00",
            bar_grid_sha256="a" * 64,
        )
        mapping_ids[proposal_id] = publication.tables["candidate_horizon_mappings"][0]["mapping_id"]
    with pytest.raises(ValueError, match="at least one"):
        publish_candidate_horizon_mapping_set(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            bar_grid_sha256="a" * 64,
            proposal_mapping_ids={},
        )
    with pytest.raises(ValueError, match="duplicate mapping"):
        publish_candidate_horizon_mapping_set(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            bar_grid_sha256="a" * 64,
            proposal_mapping_ids={
                "proposal-1": mapping_ids["proposal-1"],
                "proposal-2": mapping_ids["proposal-1"],
            },
        )
    with pytest.raises(ValueError, match="must be strings"):
        publish_candidate_horizon_mapping_set(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            bar_grid_sha256="a" * 64,
            proposal_mapping_ids={1: mapping_ids["proposal-1"]},  # type: ignore[dict-item]
        )
    with pytest.raises(RegistryIntegrityError, match="absent or unbound"):
        publish_candidate_horizon_mapping_set(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            bar_grid_sha256="a" * 64,
            proposal_mapping_ids={"proposal-3": "f" * 64},
        )
    publication = publish_candidate_horizon_mapping_set(
        layout,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        bar_grid_sha256="a" * 64,
        proposal_mapping_ids=mapping_ids,
    )
    mapping_set_id = publication.tables["candidate_horizon_mapping_sets"][0]["mapping_set_id"]
    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        resolved = resolve_candidate_horizon_mapping_from_set(
            con,
            blobs=BlobStore(layout.blobs),
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id=mapping_set_id,
            proposal_id="proposal-2",
            bar_grid_sha256="a" * 64,
        )
        assert resolved["mapping_id"] == mapping_ids["proposal-2"]
        with pytest.raises(LookupError, match="absent"):
            resolve_candidate_horizon_mapping_from_set(
                con,
                blobs=BlobStore(layout.blobs),
                study_id="study",
                run_id="run",
                dataset_id=DATASET,
                protocol_sha256=PROTOCOL,
                mapping_set_id=mapping_set_id,
                proposal_id="proposal-3",
                bar_grid_sha256="a" * 64,
            )
    finally:
        con.close()


def test_horizon_mapping_set_publication_rejects_corrupt_referenced_mapping(tmp_path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    mapping = publish_candidate_horizon_mapping(
        layout,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        proposal_id="proposal-1",
        anchor_at="2025-01-02T10:00:00+00:00",
        cutoff_at="2025-01-02T10:07:00+00:00",
        bar_grid_sha256="a" * 64,
    )
    con = open_registry(layout, BlobStore(layout.blobs))
    con.close()
    con = duckdb.connect(str(layout.database))
    try:
        con.execute("UPDATE candidate_horizon_mappings SET payload_sha256 = ?", ("0" * 64,))
    finally:
        con.close()
    mapping_id = mapping.tables["candidate_horizon_mappings"][0]["mapping_id"]
    with pytest.raises(RegistryIntegrityError, match="digest mismatch"):
        publish_candidate_horizon_mapping_set(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            bar_grid_sha256="a" * 64,
            proposal_mapping_ids={"proposal-1": mapping_id},
        )


@pytest.mark.parametrize(
    ("study_id", "run_id", "dataset_id", "protocol_sha256"),
    [
        ("missing", "run", DATASET, PROTOCOL),
        ("study", "missing", DATASET, PROTOCOL),
        ("study", "run", "other-dataset", PROTOCOL),
        ("study", "run", DATASET, "c" * 64),
    ],
)
def test_invalid_context_is_rejected_before_publication(
    tmp_path, study_id: str, run_id: str, dataset_id: str, protocol_sha256: str
) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    existing = set(layout.publications.glob("*.json"))

    with pytest.raises(ValueError, match="candidate label"):
        publish_candidate_label_contract(
            layout,
            study_id=study_id,
            run_id=run_id,
            dataset_id=dataset_id,
            protocol_sha256=protocol_sha256,
            mapping_set_id=MAPPING_SET_ID,
            operator="gte",
            threshold=0.25,
        )

    assert set(layout.publications.glob("*.json")) == existing


def test_generic_artifact_reference_does_not_authorize_protocol_role(tmp_path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    # Remove the typed binding while keeping the generic artifact reference.
    for path in layout.publications.glob("*.json"):
        publication = json.loads(path.read_text())
        if "protocol_bindings" in publication["tables"]:
            path.unlink()
    with pytest.raises(ValueError, match="candidate label context"):
        publish_candidate_label_contract(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id=MAPPING_SET_ID,
            operator="gte",
            threshold=0.25,
        )


def test_contract_preflight_rechecks_blob_bytes_with_current_projection(tmp_path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    _register_context(layout)
    blob = BlobStore(layout.blobs).path_for(PROTOCOL)
    blob.chmod(0o644)
    blob.write_bytes(b"corrupt protocol bytes")
    publications = set(layout.publications.glob("*.json"))
    with pytest.raises(ValueError, match="protocol blob"):
        publish_candidate_label_contract(
            layout,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id=MAPPING_SET_ID,
            operator="gte",
            threshold=0.25,
        )
    assert set(layout.publications.glob("*.json")) == publications


def _connection(
    contract_id: str,
    *,
    dataset: str = DATASET,
    protocol: str = PROTOCOL,
    member_study: str = "study",
    member_run: str = "run",
    binding: bool = True,
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE candidate_label_contracts(contract_id VARCHAR, study_id VARCHAR, run_id VARCHAR, dataset_id VARCHAR, protocol_sha256 VARCHAR, operator VARCHAR, threshold DOUBLE, input_unit VARCHAR, payload_sha256 VARCHAR)"
    )
    con.execute(
        "CREATE TABLE candidate_horizon_mapping_sets(mapping_set_id VARCHAR, study_id VARCHAR, run_id VARCHAR, dataset_id VARCHAR, protocol_sha256 VARCHAR, bar_grid_sha256 VARCHAR, mapping_ids_json VARCHAR, payload_sha256 VARCHAR)"
    )
    con.execute(
        "CREATE TABLE candidate_label_registrations(registration_id VARCHAR, study_id VARCHAR, run_id VARCHAR, dataset_id VARCHAR, protocol_sha256 VARCHAR, mapping_set_id VARCHAR, contract_id VARCHAR, payload_sha256 VARCHAR)"
    )
    con.execute("CREATE TABLE study_specs(study_id VARCHAR, dataset_id VARCHAR)")
    con.execute("INSERT INTO study_specs VALUES ('study', ?)", [dataset])
    con.execute("CREATE TABLE artifact_refs(sha256 VARCHAR)")
    con.execute("INSERT INTO artifact_refs VALUES (?)", [protocol])
    con.execute("CREATE TABLE comparison_memberships(study_id VARCHAR, run_id VARCHAR)")
    con.execute("INSERT INTO comparison_memberships VALUES (?, ?)", [member_study, member_run])
    con.execute(
        "CREATE TABLE protocol_bindings(protocol_sha256 VARCHAR, study_id VARCHAR, run_id VARCHAR)"
    )
    if binding:
        con.execute("INSERT INTO protocol_bindings VALUES (?, ?, ?)", [protocol, "study", "run"])
    con.execute(
        "INSERT INTO candidate_label_contracts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [contract_id, "study", "run", dataset, protocol, "gte", 0.25, "R", contract_id],
    )
    mapping_payload = {
        **MAPPING_SET_PAYLOAD,
        "dataset_id": dataset,
        "protocol_sha256": protocol,
    }
    mapping_set_id = hashlib.sha256(
        json.dumps(mapping_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    con.execute(
        "INSERT INTO candidate_horizon_mapping_sets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            mapping_set_id,
            "study",
            "run",
            dataset,
            protocol,
            "a" * 64,
            MAPPING_IDS_JSON,
            mapping_set_id,
        ],
    )
    registration_payload = {
        "study_id": "study",
        "run_id": "run",
        "dataset_id": dataset,
        "protocol_sha256": protocol,
        "mapping_set_id": mapping_set_id,
        "contract_id": contract_id,
    }
    registration_id = hashlib.sha256(
        json.dumps(registration_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    con.execute(
        "INSERT INTO candidate_label_registrations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            registration_id,
            "study",
            "run",
            dataset,
            protocol,
            mapping_set_id,
            contract_id,
            registration_id,
        ],
    )
    return con


def test_exact_context_resolution_builds_identity_bound_criterion(tmp_path) -> None:
    payload = {
        "study_id": "study",
        "run_id": "run",
        "dataset_id": DATASET,
        "protocol_sha256": PROTOCOL,
        "operator": "gte",
        "threshold": 0.25,
        "input_unit": "R",
    }
    contract_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    con = _connection(contract_id)
    blobs = BlobStore(tmp_path / "blobs")
    blobs.put_bytes(b"protocol fixture", media_type="application/json")
    record = resolve_candidate_label_contract(
        con,
        blobs=blobs,
        study_id="study",
        run_id="run",
        dataset_id=DATASET,
        protocol_sha256=PROTOCOL,
        mapping_set_id=MAPPING_SET_ID,
        contract_id=contract_id,
    )
    assert record["contract_id"] == contract_id
    assert record["operator"] == "gte"
    assert record["threshold"] == 0.25


def test_resolution_rejects_missing_exact_protocol_binding(tmp_path) -> None:
    payload = {
        "study_id": "study",
        "run_id": "run",
        "dataset_id": DATASET,
        "protocol_sha256": PROTOCOL,
        "operator": "gte",
        "threshold": 0.25,
        "input_unit": "R",
    }
    contract_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    con = _connection(contract_id, binding=False)
    blobs = BlobStore(tmp_path / "blobs")
    blobs.put_bytes(b"protocol fixture", media_type="application/json")
    with pytest.raises(RegistryIntegrityError, match="protocol binding is missing"):
        resolve_candidate_label_contract(
            con,
            blobs=blobs,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id=MAPPING_SET_ID,
            contract_id=contract_id,
        )


@pytest.mark.parametrize("blob_state", ["missing", "corrupt"])
def test_resolution_rejects_missing_or_corrupt_protocol_blob(tmp_path, blob_state: str) -> None:
    payload = {
        "study_id": "study",
        "run_id": "run",
        "dataset_id": DATASET,
        "protocol_sha256": PROTOCOL,
        "operator": "gte",
        "threshold": 0.25,
        "input_unit": "R",
    }
    contract_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    con = _connection(contract_id)
    blobs = BlobStore(tmp_path / "blobs")
    if blob_state == "corrupt":
        blobs.put_bytes(b"protocol fixture", media_type="application/json")
        path = blobs.path_for(PROTOCOL)
        path.chmod(0o644)
        path.write_bytes(b"corrupt protocol bytes")
    with pytest.raises(RegistryIntegrityError, match="protocol blob is missing or corrupt"):
        resolve_candidate_label_contract(
            con,
            blobs=blobs,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id=MAPPING_SET_ID,
            contract_id=contract_id,
        )


@pytest.mark.parametrize(
    "override",
    [
        {"dataset_id": "c" * 64},
        {"protocol_sha256": "d" * 64},
        {"mapping_set_id": "e" * 64},
    ],
)
def test_resolution_rejects_context_mismatch(override: dict[str, str]) -> None:
    payload = {
        "study_id": "study",
        "run_id": "run",
        "dataset_id": DATASET,
        "protocol_sha256": PROTOCOL,
        "operator": "gte",
        "threshold": 0.25,
        "input_unit": "R",
    }
    contract_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    con = _connection(contract_id)
    with pytest.raises(LookupError):
        resolve_candidate_label_contract(
            con,
            study_id="study",
            run_id="run",
            dataset_id=override.get("dataset_id", DATASET),
            protocol_sha256=override.get("protocol_sha256", PROTOCOL),
            mapping_set_id=override.get("mapping_set_id", MAPPING_SET_ID),
            contract_id=contract_id,
        )


def test_resolution_requires_run_membership_and_valid_digests() -> None:
    payload = {
        "study_id": "study",
        "run_id": "run",
        "dataset_id": DATASET,
        "protocol_sha256": PROTOCOL,
        "operator": "gte",
        "threshold": 0.25,
        "input_unit": "R",
    }
    contract_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    con = _connection(contract_id, member_run="other")
    with pytest.raises(LookupError):
        resolve_candidate_label_contract(
            con,
            study_id="study",
            run_id="run",
            dataset_id=DATASET,
            protocol_sha256=PROTOCOL,
            mapping_set_id=MAPPING_SET_ID,
            contract_id=contract_id,
        )
    with pytest.raises(LookupError):
        resolve_candidate_label_contract(
            con,
            study_id="study",
            run_id="run",
            dataset_id="bad",
            protocol_sha256=PROTOCOL,
            mapping_set_id=MAPPING_SET_ID,
            contract_id=contract_id,
        )
