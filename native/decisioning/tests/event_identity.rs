//! Replays `tests/fixtures/parity/native/decisioning/event_identity_v1.json`, generated from `features.context.trade_setup_candidates`
//! by `tests/integration/parity/test_native_event_identity_fixture.py`.
//!
//! Every category's source columns and every fixture row's identities must reproduce the Python
//! reference exactly. Cells: null is missing, "invalid" is non-numeric, "inf" and "-inf" are
//! infinities, a JSON array is a duplicate-column value.

use qrl_decisioning::event_identity::{
    candidate_event_identities, event_time_fields, FeatureCell, FeatureRow,
};
use qrl_decisioning::NO_TRADE_ID;
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/event_identity_v1.json");

fn document() -> Value {
    serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON")
}

fn cell(value: &Value) -> FeatureCell {
    match value {
        Value::Null => FeatureCell::Missing,
        Value::String(text) => match text.as_str() {
            "invalid" => FeatureCell::Invalid,
            "inf" => FeatureCell::Number(f64::INFINITY),
            "-inf" => FeatureCell::Number(f64::NEG_INFINITY),
            other => panic!("unexpected string cell {other}"),
        },
        Value::Number(number) => FeatureCell::Number(number.as_f64().expect("finite number")),
        other => panic!("unexpected cell {other}"),
    }
}

fn row(value: &Value) -> FeatureRow {
    value
        .as_object()
        .expect("row is an object")
        .iter()
        .map(|(column, cells)| {
            let cells = match cells.as_array() {
                Some(items) => items.iter().map(cell).collect(),
                None => vec![cell(cells)],
            };
            (column.clone(), cells)
        })
        .collect()
}

fn candidate_ids(value: &Value) -> Option<Vec<usize>> {
    value.as_array().map(|ids| {
        ids.iter()
            .map(|id| id.as_u64().expect("id") as usize)
            .collect()
    })
}

#[test]
fn fixture_header_matches_the_contract() {
    let document = document();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_event_identity.v1")
    );
    assert_eq!(
        document["event_time_fields"].as_array().map(Vec::len),
        Some(109)
    );
    assert_eq!(document["identities"].as_array().map(Vec::len), Some(170));
}

#[test]
fn event_time_fields_reproduce_every_reference_category() {
    let document = document();
    for entry in document["event_time_fields"].as_array().expect("array") {
        let id = entry["candidate_id"].as_u64().expect("id") as usize;
        if id == NO_TRADE_ID {
            assert!(entry["fields"].is_null());
            assert!(event_time_fields(id).is_err());
            continue;
        }
        let expected: Vec<(String, i64)> = entry["fields"]
            .as_array()
            .expect("fields")
            .iter()
            .map(|pair| {
                (
                    pair[0].as_str().expect("name").to_string(),
                    pair[1].as_i64().expect("scale"),
                )
            })
            .collect();
        assert_eq!(event_time_fields(id), Ok(expected), "category {id}");
    }
}

#[test]
fn identities_reproduce_every_reference_row() {
    let document = document();
    for case in document["identities"].as_array().expect("array") {
        let features = row(&case["row"]);
        let ids = candidate_ids(&case["candidate_ids"]);
        let result = candidate_event_identities(&features, ids.as_deref());
        if case["refused"].as_bool().expect("refused flag") {
            assert!(result.is_err(), "case {case} should be refused");
            continue;
        }
        let found = result.unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        let expected = case["identities"].as_array().expect("identities");
        assert_eq!(found.len(), expected.len(), "case {case}");
        for (got, want) in found.iter().zip(expected) {
            assert_eq!(
                got.candidate_id as u64,
                want["candidate_id"].as_u64().expect("id")
            );
            assert_eq!(
                got.status.as_str(),
                want["status"].as_str().expect("status")
            );
            assert_eq!(
                got.source_event_id.as_deref(),
                want["source_event_id"].as_str(),
                "case {case}"
            );
            let times: Vec<(String, i64)> = want["source_event_times_ns"]
                .as_array()
                .expect("times")
                .iter()
                .map(|pair| {
                    (
                        pair[0].as_str().expect("name").to_string(),
                        pair[1].as_i64().expect("time"),
                    )
                })
                .collect();
            assert_eq!(got.source_event_times_ns, times, "case {case}");
        }
    }
}
