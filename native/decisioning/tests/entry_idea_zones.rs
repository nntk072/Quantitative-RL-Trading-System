//! Replays `tests/fixtures/parity/native/decisioning/entry_idea_zones_v1.json`, generated from `features.context.entry_ideas` by
//! `tests/integration/parity/test_native_entry_idea_zones_fixture.py`.
//!
//! Every case's zones must reproduce the Python reference exactly, and every refused case must be
//! refused. Cells: null is missing, "invalid" is non-numeric, "inf" and "-inf" are infinities, a
//! JSON array is a duplicate-column value.

use std::collections::BTreeMap;

use qrl_decisioning::entry_idea_zones::{zone_contexts, Side};
use qrl_decisioning::event_identity::{FeatureCell, FeatureRow};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/entry_idea_zones_v1.json");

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

fn timeframes(value: &Value) -> BTreeMap<String, Vec<String>> {
    value
        .as_object()
        .expect("timeframes is an object")
        .iter()
        .map(|(idea, frames)| {
            let frames = frames
                .as_array()
                .expect("timeframe list")
                .iter()
                .map(|frame| frame.as_str().expect("timeframe").to_string())
                .collect();
            (idea.clone(), frames)
        })
        .collect()
}

fn side(value: &Value) -> Side {
    match value.as_str() {
        Some("long") => Side::Long,
        Some("short") => Side::Short,
        other => panic!("unexpected side {other:?}"),
    }
}

fn ideas(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("ideas list")
        .iter()
        .map(|idea| idea.as_str().expect("idea").to_string())
        .collect()
}

#[test]
fn fixture_header_matches_the_contract() {
    let document = document();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_entry_idea_zones.v1")
    );
    assert_eq!(document["cases"].as_array().map(Vec::len), Some(270));
}

#[test]
fn zones_reproduce_every_reference_case() {
    let document = document();
    for case in document["cases"].as_array().expect("cases") {
        let features = row(&case["row"]);
        let side = side(&case["side"]);
        let ideas = ideas(&case["ideas"]);
        let ideas: Vec<&str> = ideas.iter().map(String::as_str).collect();
        let timeframes = timeframes(&case["timeframes"]);
        let result = zone_contexts(&features, side, &ideas, &timeframes);
        if case["refused"].as_bool().expect("refused flag") {
            assert!(result.is_err(), "case should be refused: {case}");
            continue;
        }
        let found = result.unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        let expected = case["zones"].as_array().expect("zones");
        assert_eq!(found.len(), expected.len(), "case {case}");
        for (got, want) in found.iter().zip(expected) {
            assert_eq!(Some(got.idea), want["idea"].as_str(), "case {case}");
            assert_eq!(Some(got.family), want["family"].as_str(), "case {case}");
            assert_eq!(
                Some(got.timeframe.as_str()),
                want["timeframe"].as_str(),
                "case {case}"
            );
            assert_eq!(Some(got.side), want["side"].as_str(), "case {case}");
            assert_eq!(Some(got.low), want["low"].as_f64(), "case {case}");
            assert_eq!(Some(got.high), want["high"].as_f64(), "case {case}");
            assert_eq!(
                got.start_time_ns,
                want["start_time_ns"].as_i64(),
                "case {case}"
            );
        }
    }
}

fn po3_row(code: f64, time: f64) -> FeatureRow {
    [
        (
            "po3_ifvg_confirmation_tf_code",
            vec![FeatureCell::Number(code)],
        ),
        ("po3_ifvg_low", vec![FeatureCell::Number(100.0)]),
        ("po3_ifvg_high", vec![FeatureCell::Number(105.0)]),
        ("po3_ifvg_time_ns", vec![FeatureCell::Number(time)]),
    ]
    .into_iter()
    .map(|(name, cells)| (name.to_string(), cells))
    .collect()
}

fn po3_timeframes() -> BTreeMap<String, Vec<String>> {
    BTreeMap::from([("po3".to_string(), vec!["M5".to_string()])])
}

#[test]
fn an_infinite_po3_code_is_refused_only_when_po3_is_evaluated() {
    let features = po3_row(f64::INFINITY, 1.0e18);
    assert!(zone_contexts(&features, Side::Long, &["po3"], &po3_timeframes()).is_err());
    assert!(zone_contexts(
        &features,
        Side::Long,
        &["order_block"],
        &BTreeMap::from([("order_block".to_string(), vec!["M5".to_string()])]),
    )
    .is_ok());
}

#[test]
fn a_po3_time_outside_i64_is_refused_as_a_recorded_divergence() {
    // The reference keeps the integer and returns the zone; see the Python divergence test.
    let features = po3_row(5.0, 1.0e30);
    assert!(zone_contexts(&features, Side::Long, &["po3"], &po3_timeframes()).is_err());
}
