//! Replays `tests/fixtures/parity/native/decisioning/entry_levels_v1.json`, generated from `trading.orders.entries` by
//! `tests/integration/parity/test_native_entry_levels_fixture.py`.
//!
//! Every select_index and dynamic_tp case must reproduce the Python index, target and rejection
//! flag exactly. Infinite inputs are encoded as the strings "inf" and "-inf".

use qrl_decisioning::entry_levels::{dynamic_tp, select_index, TpResolution};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/entry_levels_v1.json");

fn document() -> Value {
    serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON")
}

fn number(value: &Value) -> f64 {
    match value.as_str() {
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("unexpected string number {other}"),
        None => value.as_f64().expect("fixture value is a number"),
    }
}

fn optional_number(value: &Value) -> Option<f64> {
    if value.is_null() {
        None
    } else {
        Some(number(value))
    }
}

#[test]
fn fixture_header_matches_the_contract() {
    let document = document();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_entry_levels.v1")
    );
    assert_eq!(document["select_index"].as_array().map(Vec::len), Some(465));
    assert_eq!(document["dynamic_tp"].as_array().map(Vec::len), Some(566));
}

#[test]
fn select_index_reproduces_every_reference_index() {
    let document = document();
    for case in document["select_index"].as_array().expect("array") {
        let fraction = number(&case["fraction"]);
        let n = case["n"].as_u64().expect("n is an integer") as usize;
        let expected = case["index"].as_u64().expect("index is an integer") as usize;
        assert_eq!(
            select_index(fraction, n),
            Ok(expected),
            "fraction {fraction} over {n} candidates"
        );
    }
}

#[test]
fn dynamic_tp_reproduces_every_reference_target_and_rejection() {
    let document = document();
    for case in document["dynamic_tp"].as_array().expect("array") {
        let direction = case["direction"].as_i64().expect("direction is an integer");
        let entry = number(&case["entry_price"]);
        let sl = number(&case["sl_price"]);
        let reward = number(&case["reward_fraction"]);
        let cap = optional_number(&case["max_tp_distance"]);
        let rejected = case["rejected"].as_bool().expect("rejected is a flag");
        let got = dynamic_tp(direction, entry, sl, reward, cap)
            .unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        let want = if rejected {
            TpResolution::Rejected
        } else if case["target"].is_null() {
            TpResolution::NoTarget
        } else {
            TpResolution::Target(number(&case["target"]))
        };
        assert_eq!(got, want, "case {case}");
    }
}
