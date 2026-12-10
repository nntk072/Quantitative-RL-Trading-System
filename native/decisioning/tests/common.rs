//! Shared access to the cross-language fixture. The fixture is generated from the Python
//! reference by `tests/integration/parity/test_native_decisioning_fixture.py`; these helpers only
//! read it and never repair it.

// Each test binary includes this module and uses a different subset of the helpers.
#![allow(dead_code)]

use serde_json::Value;

pub const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/decisioning_schema_v1.json");

pub fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON")
}

pub fn number(value: &Value) -> f64 {
    value.as_f64().expect("fixture value is a number")
}

pub fn text(value: &Value) -> &str {
    value.as_str().expect("fixture value is a string")
}

pub fn array(value: &Value) -> &Vec<Value> {
    value.as_array().expect("fixture value is an array")
}

pub fn flag(value: &Value, name: &str) -> bool {
    value
        .get(name)
        .and_then(Value::as_bool)
        .unwrap_or_else(|| panic!("fixture flag {name} is missing"))
}

/// A scalar that may be stored as text. Non-finite values are text because JSON has no NaN.
pub fn scalar(value: &Value) -> f64 {
    match value {
        Value::String(token) => token
            .parse::<f64>()
            .expect("fixture text scalar is a float literal"),
        other => number(other),
    }
}

pub fn f32_vec(value: &Value) -> Vec<f32> {
    array(value)
        .iter()
        .map(|item| scalar(item) as f32)
        .collect()
}

pub fn f64_vec(value: &Value) -> Vec<f64> {
    array(value).iter().map(number).collect()
}

pub fn names(value: &Value) -> Vec<String> {
    array(value)
        .iter()
        .map(|item| text(item).to_owned())
        .collect()
}
