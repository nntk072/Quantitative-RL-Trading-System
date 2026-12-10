//! Differential replay of `tests/fixtures/parity/native/decisioning/candidate_resolution_v1.json`, generated from the reference's
//! `_source_zone` and `_finite(row.get(...))` by `tests/integration/parity/test_native_candidate_resolution_fixture.py`.
//!
//! For every row and every trade-setup candidate the zone and the signal quality must reproduce the reference
//! exactly, and a refused case must be refused. Cells: null is missing, "invalid" is non-numeric, "inf" and
//! "-inf" are infinities, any JSON number is a float.

use std::collections::HashMap;

use qrl_decisioning::candidate_resolution::{select_zone, signal_quality, source_zone};
use qrl_decisioning::entry_idea_zones::ZoneContext;
use qrl_decisioning::event_identity::{FeatureCell, FeatureRow};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/candidate_resolution_v1.json");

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
    let mut out: HashMap<String, Vec<FeatureCell>> = HashMap::new();
    for pair in value.as_array().expect("row is a list of pairs") {
        let name = pair[0].as_str().expect("column name").to_string();
        out.entry(name).or_default().push(cell(&pair[1]));
    }
    out
}

fn pair(value: &Value) -> Option<(f64, f64)> {
    value.as_array().map(|items| {
        (
            items[0].as_f64().expect("low"),
            items[1].as_f64().expect("high"),
        )
    })
}

#[test]
fn fixture_header_and_count_match_the_contract() {
    let document: Value =
        serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON");
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_candidate_resolution.v1")
    );
    assert_eq!(document["cases"].as_array().map(Vec::len), Some(6696));
    assert_eq!(document["rows"].as_array().map(Vec::len), Some(62));
}

#[test]
fn zones_and_signal_qualities_reproduce_every_reference_case() {
    let document: Value =
        serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON");
    let rows: Vec<FeatureRow> = document["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(row)
        .collect();
    let mut refused = 0usize;
    let mut zones = 0usize;
    for case in document["cases"].as_array().expect("cases") {
        let features = &rows[case["row"].as_u64().expect("row index") as usize];
        let idea = case["idea"].as_str().expect("idea");
        let timeframe = case["timeframe"].as_str().expect("timeframe");
        let direction = case["direction"].as_i64().expect("direction");
        let result = source_zone(features, idea, timeframe, direction);
        if case["refused"].as_bool() == Some(true) {
            assert!(result.is_err(), "case should be refused: {case}");
            refused += 1;
            continue;
        }
        let found = result.unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        assert_eq!(found, pair(&case["zone"]), "zone of {case}");
        if found.is_some() {
            zones += 1;
        }
        let signal = signal_quality(features, idea, timeframe, direction)
            .unwrap_or_else(|error| panic!("signal refused: {error}; {case}"));
        assert_eq!(
            signal,
            case["signal_quality"].as_f64(),
            "signal quality of {case}"
        );
    }
    assert_eq!(refused, 90);
    assert!(
        zones >= 100,
        "the fixture must exercise live zones, got {zones}"
    );
}

/// The static name of a zone label, as `ZoneContext` stores it.
fn static_name(text: &str) -> &'static str {
    [
        "po3",
        "order_block",
        "fvg_retest",
        "fvg",
        "ifvg",
        "ob",
        "bull",
        "bear",
    ]
    .into_iter()
    .find(|known| *known == text)
    .expect("a known zone label")
}

#[test]
fn select_zone_reproduces_every_reference_selection() {
    let document: Value =
        serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON");
    let mut selected = 0usize;
    for case in document["select_cases"].as_array().expect("select cases") {
        let zones: Vec<ZoneContext> = case["zones"]
            .as_array()
            .expect("zones")
            .iter()
            .map(|zone| ZoneContext {
                idea: static_name(zone["idea"].as_str().expect("idea")),
                family: static_name(zone["family"].as_str().expect("family")),
                timeframe: zone["timeframe"]
                    .as_str()
                    .expect("timeframe")
                    .to_ascii_uppercase(),
                side: static_name(zone["side"].as_str().expect("side")),
                low: zone["low"].as_f64().expect("low"),
                high: zone["high"].as_f64().expect("high"),
                start_time_ns: zone["start_time_ns"].as_i64(),
            })
            .collect();
        let found = select_zone(
            &zones,
            case["idea"].as_str().expect("idea"),
            case["timeframe"].as_str().expect("timeframe"),
        );
        assert_eq!(found, pair(&case["expected"]), "selection of {case}");
        if found.is_some() {
            selected += 1;
        }
    }
    assert!(
        selected >= 80,
        "the fixture must select zones, got {selected}"
    );
}
