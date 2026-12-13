//! Replays `tests/fixtures/parity/native/decisioning/identity_record_v1.json`, generated from
//! `features.context.trade_setup_candidates.trade_setup_event_identity_record` by
//! `tests/integration/parity/test_native_identity_record_fixture.py`.
//!
//! Every case's ledger record must reproduce the Python reference exactly. An absent identity
//! serializes to the empty mapping, which this port returns as `None`.

use qrl_decisioning::event_identity::{
    trade_setup_event_identity_record, EventIdentity, IdentityRecord, IdentityStatus,
};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/identity_record_v1.json");

fn document() -> Value {
    serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON")
}

fn status(text: &str) -> IdentityStatus {
    match text {
        "identified" => IdentityStatus::Identified,
        "missing_source_event_time" => IdentityStatus::MissingSourceEventTime,
        "conflicting_source_event_times" => IdentityStatus::ConflictingSourceEventTimes,
        other => panic!("unexpected identity status {other}"),
    }
}

fn identity(value: &Value) -> Option<EventIdentity> {
    if value.is_null() {
        return None;
    }
    let source_event_times_ns = value["source_event_times_ns"]
        .as_array()
        .expect("times")
        .iter()
        .map(|pair| {
            (
                pair[0].as_str().expect("name").to_string(),
                pair[1].as_i64().expect("i64 time"),
            )
        })
        .collect();
    Some(EventIdentity {
        candidate_id: value["candidate_id"].as_u64().expect("candidate id") as usize,
        source_event_id: value["source_event_id"].as_str().map(str::to_string),
        source_event_times_ns,
        status: status(value["status"].as_str().expect("status")),
    })
}

/// The reference's dict, as the fixture encodes it, for comparison with the port.
fn expected(record: &Value) -> Option<Value> {
    let fields = record.as_object().expect("record is an object");
    if fields.is_empty() {
        return None;
    }
    Some(record.clone())
}

fn encode(record: &IdentityRecord) -> Value {
    serde_json::json!({
        "trade_setup_event_identity_version": record.version,
        "trade_setup_source_event_id": record.source_event_id,
        "trade_setup_source_event_identity_status": record.status,
        "trade_setup_source_event_times_ns": record
            .source_event_times_ns
            .iter()
            .map(|(field, time_ns)| serde_json::json!({ "field": field, "time_ns": time_ns }))
            .collect::<Vec<_>>(),
    })
}

#[test]
fn fixture_header_matches_the_contract() {
    let document = document();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_identity_record.v1")
    );
    assert_eq!(
        document["version"].as_str(),
        Some(qrl_decisioning::event_identity::EVENT_IDENTITY_VERSION)
    );
    assert_eq!(document["cases"].as_array().map(Vec::len), Some(116));
}

#[test]
fn record_reproduces_every_reference_case() {
    let document = document();
    for case in document["cases"].as_array().expect("cases") {
        let identity = identity(&case["identity"]);
        let record = trade_setup_event_identity_record(identity.as_ref());
        let actual = record.as_ref().map(encode);
        assert_eq!(actual, expected(&case["record"]), "case {case}");
    }
}
