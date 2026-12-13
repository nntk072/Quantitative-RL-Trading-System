//! Differential replay of `tests/fixtures/parity/native/decisioning/candidate_distance_v1.json`, generated from the reference's
//! `_geometry_distances` and `TradingEnv._min_sl_distance` by
//! `tests/integration/parity/test_native_candidate_distance_fixture.py`.
//!
//! For every case the protective distance bounds of a candidate at its entry price must reproduce the reference
//! exactly, and a refused case must be refused. Floats: a JSON number, or "nan", "inf", "-inf"; null is None.

use qrl_decisioning::candidate_resolution::{geometry_distances, DistanceEnv};
use qrl_decisioning::event_identity::FeatureCell;
use qrl_decisioning::protective_menus::{MenuRow, SetupRef, StrategySnapshot};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/candidate_distance_v1.json");

fn float(value: &Value) -> f64 {
    match value {
        Value::Number(number) => number.as_f64().expect("finite number"),
        Value::String(text) => match text.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            other => panic!("unexpected float text {other}"),
        },
        other => panic!("unexpected float {other}"),
    }
}

fn optional_float(value: &Value) -> Option<f64> {
    (!value.is_null()).then(|| float(value))
}

fn cell(value: &Value) -> FeatureCell {
    match value {
        Value::Null => FeatureCell::Missing,
        Value::String(text) => match text.as_str() {
            "invalid" => FeatureCell::Invalid,
            "inf" => FeatureCell::Number(f64::INFINITY),
            "-inf" => FeatureCell::Number(f64::NEG_INFINITY),
            "nan" => FeatureCell::Missing,
            other => panic!("unexpected string cell {other}"),
        },
        Value::Number(number) => FeatureCell::Number(number.as_f64().expect("finite number")),
        other => panic!("unexpected cell {other}"),
    }
}

fn menu_row(value: &Value) -> MenuRow {
    let columns = value["columns"]
        .as_array()
        .expect("columns")
        .iter()
        .map(|pair| (pair[0].as_str().expect("name").to_string(), cell(&pair[1])))
        .collect();
    MenuRow::new(columns, value["decision_ns"].as_i64()).expect("no duplicate columns")
}

fn strategy(value: &Value) -> StrategySnapshot {
    let sl_candidates = value["sl_candidates"]
        .as_array()
        .expect("candidates")
        .iter()
        .map(|pair| (pair[0].as_str().expect("name").to_string(), float(&pair[1])))
        .collect();
    let sl_reference = if value["sl_reference_defined"].as_bool() == Some(true) {
        optional_float(&value["sl_reference"])
    } else {
        None
    };
    StrategySnapshot {
        sl_candidates,
        sl_reference,
        entry_reference: None,
        manipulation_filter: value["manipulation_filter"].as_str().map(str::to_string),
    }
}

fn env(value: &Value) -> DistanceEnv {
    let rr = value["rr_bounds"].as_array().expect("rr bounds");
    DistanceEnv {
        min_sl_points: float(&value["min_sl_points"]),
        min_sl_atr_mult: float(&value["min_sl_atr_mult"]),
        max_tp_distance: float(&value["max_tp_distance"]),
        rr_bounds: (float(&rr[0]), float(&rr[1])),
        htf: value["htf"]
            .as_array()
            .expect("htf")
            .iter()
            .map(|tf| tf.as_str().expect("timeframe").to_string())
            .collect(),
        buffer_pts: float(&value["sl_buffer_pts"]),
        point_size: float(&value["point_size"]),
    }
}

#[test]
fn fixture_header_and_count_match_the_contract() {
    let document: Value =
        serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON");
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_candidate_distance.v1")
    );
    assert_eq!(document["cases"].as_array().map(Vec::len), Some(240));
}

#[test]
fn protective_bounds_reproduce_every_reference_case() {
    let document: Value =
        serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON");
    let mut bounded = 0usize;
    for case in document["cases"].as_array().expect("cases") {
        let row = menu_row(case);
        let snapshot = strategy(&case["strategy"]);
        let environment = env(&case["env"]);
        let setup = SetupRef {
            idea: case["idea"].as_str().expect("idea").to_string(),
            setup_timeframe: case["timeframe"].as_str().expect("timeframe").to_string(),
        };
        let direction = case["direction"].as_i64().expect("direction");
        let entry = float(&case["entry_price"]);
        let atr = float(&case["atr"]);
        let result =
            geometry_distances(&snapshot, &row, &environment, &setup, direction, entry, atr);
        let expected = &case["expected"];
        if expected.as_str() == Some("refused") {
            assert!(result.is_err(), "case should be refused: {case}");
            continue;
        }
        let found = result.unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        match expected.as_array() {
            None => assert_eq!(found, None, "bounds of {case}"),
            Some(bounds) => {
                let want = [
                    float(&bounds[0]),
                    float(&bounds[1]),
                    float(&bounds[2]),
                    float(&bounds[3]),
                ];
                assert_eq!(found, Some(want), "bounds of {case}");
                bounded += 1;
            }
        }
    }
    assert!(
        bounded >= 80,
        "the fixture must exercise bounds, got {bounded}"
    );
}
