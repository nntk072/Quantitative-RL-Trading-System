//! Replays `tests/fixtures/parity/native/decisioning/setup_currency_v1.json`, generated from
//! `features.context.trade_setup_candidates.trade_setup_event_is_current` by
//! `tests/integration/parity/test_native_setup_currency_fixture.py`.
//!
//! Every case's `(current, reason)` must reproduce the Python reference exactly. Cells use the
//! encoding of `event_identity_v1.json`: null is missing, "invalid" is non-numeric, "inf" and
//! "-inf" are infinities, a JSON array is a duplicate-column value.

use qrl_decisioning::event_identity::{EventIdentity, FeatureCell, FeatureRow, IdentityStatus};
use qrl_decisioning::setup_currency::trade_setup_event_is_current;
use qrl_decisioning::trade_setup::candidate_id;
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/setup_currency_v1.json");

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
                pair[1].as_i64().expect("time"),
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

#[test]
fn fixture_header_matches_the_contract() {
    let document = document();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_setup_currency.v1")
    );
    assert_eq!(document["cases"].as_array().map(Vec::len), Some(721));
}

#[test]
fn currency_reproduces_every_reference_case() {
    let document = document();
    for case in document["cases"].as_array().expect("cases") {
        let identity = identity(&case["identity"]);
        let features = row(&case["row"]);
        let result = trade_setup_event_is_current(identity.as_ref(), &features)
            .unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        let (current, reason) = result.as_pair();
        assert_eq!(Some(current), case["current"].as_bool(), "case {case}");
        assert_eq!(Some(reason), case["reason"].as_str(), "case {case}");
    }
}

#[test]
fn a_source_time_outside_i64_is_refused_as_a_recorded_divergence() {
    // The reference reports source_setup_replaced for this row (see the Python divergence test).
    let candidate = candidate_id("standard_deviation", "M1", 1).expect("catalog entry");
    let identity = EventIdentity {
        candidate_id: candidate,
        source_event_id: Some("source".to_string()),
        source_event_times_ns: vec![
            ("standard_deviation_leg_start_time_ns".to_string(), 1),
            ("standard_deviation_leg_end_time_ns".to_string(), 2),
        ],
        status: IdentityStatus::Identified,
    };
    let features: FeatureRow = [
        (
            "entry_idea_standard_deviation_M1_long",
            vec![FeatureCell::Number(1.0)],
        ),
        (
            "standard_deviation_leg_start_time_ns",
            vec![FeatureCell::Number(1.0e30)],
        ),
        (
            "standard_deviation_leg_end_time_ns",
            vec![FeatureCell::Number(2.0)],
        ),
    ]
    .into_iter()
    .map(|(name, cells)| (name.to_string(), cells))
    .collect();
    assert!(trade_setup_event_is_current(Some(&identity), &features).is_err());
}
