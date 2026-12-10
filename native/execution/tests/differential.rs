//! Differential test (NATIVE-EXECUTION): the native engine reproduces the Python oracle's ledger
//! on every committed fixture tape. A divergence is reported with its case, entry index and both
//! entries; no divergence is tolerated or hidden.

mod common;

use common::{entry_json, fixture, parse_config, parse_step};
use qrl_execution::tape::{replay, TapeItem};
use qrl_execution::ExecutionEngine;
use serde_json::Value;

fn run(case: &Value) -> Vec<Value> {
    let name = case["name"].as_str().unwrap_or("?");
    let config = parse_config(&case["config"]);
    let items: Vec<TapeItem> = case["steps"]
        .as_array()
        .expect("steps is an array")
        .iter()
        .map(parse_step)
        .collect();
    let mut engine = ExecutionEngine::new(config).expect("fixture config is valid");
    replay(&mut engine, &items)
        .unwrap_or_else(|error| panic!("case {name} failed to replay: {error}"));
    engine.ledger().iter().map(entry_json).collect()
}

#[test]
fn native_ledger_equals_python_reference_on_every_fixture_case() {
    let document = fixture();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_execution_differential.v1")
    );
    assert_eq!(
        document["semantics_version"].as_str(),
        Some(qrl_execution::EXECUTION_SEMANTICS_VERSION)
    );
    let cases = document["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty(), "the fixture holds at least one case");

    let mut divergences = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?").to_owned();
        let native = run(case);
        let expected = case["expected_ledger"]
            .as_array()
            .expect("expected_ledger is an array");
        if native.len() != expected.len() {
            divergences.push(format!(
                "{name}: ledger length native {} vs reference {}",
                native.len(),
                expected.len()
            ));
        }
        for (index, (got, want)) in native.iter().zip(expected.iter()).enumerate() {
            if got != want {
                divergences.push(format!(
                    "{name}: entry {index}\n  native:    {got}\n  reference: {want}"
                ));
            }
        }
    }
    assert!(
        divergences.is_empty(),
        "native and reference ledgers diverge:\n{}",
        divergences.join("\n")
    );
}

#[test]
fn every_fixture_case_finishes_flat() {
    for case in fixture()["cases"].as_array().expect("cases is an array") {
        let config = parse_config(&case["config"]);
        let items: Vec<TapeItem> = case["steps"]
            .as_array()
            .expect("steps is an array")
            .iter()
            .map(parse_step)
            .collect();
        let mut engine = ExecutionEngine::new(config).expect("fixture config is valid");
        replay(&mut engine, &items).expect("fixture tape replays");
        assert_eq!(engine.account().position().lots(), 0);
        assert!(engine.is_finished());
    }
}
