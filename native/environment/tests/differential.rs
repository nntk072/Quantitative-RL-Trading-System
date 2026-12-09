//! Differential test (NATIVE-ENVIRONMENT): the native environment reproduces the Python reference on
//! every committed fixture case: reset and step observations, rewards, equity marks, refusals,
//! truncation and the final ledger. Divergences are collected and reported with their case and
//! step; none is tolerated or hidden. Tolerances: the Python observation is float32, so the
//! observation floats are compared at a relative 1e-6; rewards and integers exactly or at 1e-12.

mod common;

use std::sync::Arc;

use common::{
    entry_json, fixture, float, int, parse_actions, parse_dataset, parse_day_ids, parse_spec,
};
use qrl_environment::{Dataset, EnvError, Observation, TradingEnvironment, Transition};
use serde_json::Value;

const OBSERVATION_TOLERANCE: f64 = 1e-6;
const REWARD_TOLERANCE: f64 = 1e-12;

/// Relative tolerance with a tiny absolute floor. The Python observation is float32, whose rounding
/// is relative to the value, so a fixed absolute tolerance would hide errors in small coordinates.
fn close(native: f64, expected: f64, tolerance: f64) -> bool {
    (native - expected).abs() <= tolerance * expected.abs() + 1e-15
}

fn compare_floats(
    label: &str,
    native: &[f64],
    expected: &Value,
    tolerance: f64,
    out: &mut Vec<String>,
) {
    let expected: Vec<f64> = expected
        .as_array()
        .expect("expected coordinates are an array")
        .iter()
        .map(|value| value.as_f64().expect("expected coordinate is a number"))
        .collect();
    if native.len() != expected.len() {
        out.push(format!(
            "{label}: length native {} vs reference {}",
            native.len(),
            expected.len()
        ));
        return;
    }
    for (index, (got, want)) in native.iter().zip(expected.iter()).enumerate() {
        if !close(*got, *want, tolerance) {
            out.push(format!(
                "{label}[{index}]: native {got} vs reference {want}"
            ));
        }
    }
}

fn compare_observation(
    prefix: &str,
    native: &Observation,
    expected: &Value,
    out: &mut Vec<String>,
) {
    if native.decision_index as i64 != int(expected, "decision_index") {
        out.push(format!("{prefix}: decision index differs"));
    }
    compare_floats(
        &format!("{prefix}.seq"),
        &native.seq,
        &expected["seq"],
        OBSERVATION_TOLERANCE,
        out,
    );
    compare_floats(
        &format!("{prefix}.seq_mask"),
        &native.seq_mask,
        &expected["seq_mask"],
        0.0,
        out,
    );
    compare_floats(
        &format!("{prefix}.account"),
        &native.account,
        &expected["account"],
        OBSERVATION_TOLERANCE,
        out,
    );
}

fn compare_transition(prefix: &str, native: &Transition, expected: &Value, out: &mut Vec<String>) {
    if native.equity_cents != int(expected, "equity_cents") {
        out.push(format!(
            "{prefix}: equity native {} vs reference {}",
            native.equity_cents,
            int(expected, "equity_cents")
        ));
    }
    if native.truncated != expected["truncated"].as_bool().unwrap_or(false) {
        out.push(format!("{prefix}: truncated flag differs"));
    }
    if native.terminated != expected["terminated"].as_bool().unwrap_or(true) {
        out.push(format!("{prefix}: terminated flag differs"));
    }
    let native_breach = native.breach.map(|reason| reason.name());
    if native_breach != expected["breach"].as_str() {
        out.push(format!(
            "{prefix}: breach native {native_breach:?} vs reference {:?}",
            expected["breach"]
        ));
    }
    if let Some(parts) = expected["reward_parts"].as_array() {
        let want: Vec<(String, f64)> = parts
            .iter()
            .map(|pair| {
                (
                    pair[0].as_str().unwrap_or_default().to_owned(),
                    pair[1].as_f64().unwrap_or(f64::NAN),
                )
            })
            .collect();
        let got: Vec<(String, f64)> = native
            .reward_parts
            .iter()
            .map(|(name, value)| ((*name).to_owned(), *value))
            .collect();
        if got.len() != want.len()
            || got
                .iter()
                .zip(want.iter())
                .any(|((gn, gv), (wn, wv))| gn != wn || !close(*gv, *wv, REWARD_TOLERANCE))
        {
            out.push(format!(
                "{prefix}: reward parts native {got:?} vs reference {want:?}"
            ));
        }
    }
    if !close(native.reward, float(expected, "reward"), REWARD_TOLERANCE) {
        out.push(format!(
            "{prefix}: reward native {} vs reference {}",
            native.reward,
            float(expected, "reward")
        ));
    }
    compare_observation(
        &format!("{prefix}.observation"),
        &native.observation,
        &expected["observation"],
        out,
    );
}

fn run_case(case: &Value, out: &mut Vec<String>) {
    let name = case["name"].as_str().unwrap_or("?").to_owned();
    let spec = parse_spec(&case["spec"]);
    let (bars, features, sessions) = parse_dataset(case);
    let width = spec.feature_width;
    let dataset = Dataset::new(bars, features, width, sessions).expect("fixture dataset is valid");
    let dataset = Arc::new(match parse_day_ids(case) {
        Some(days) => dataset
            .with_day_ids(days)
            .expect("fixture day ids cover every bar"),
        None => dataset,
    });
    let mut env = TradingEnvironment::new(spec, dataset).expect("fixture spec is valid");
    let expected = &case["expected"];

    let reset = env
        .reset(case["seed"].as_u64().expect("seed"))
        .expect("reset succeeds");
    compare_observation(
        &format!("{name}.reset"),
        &reset,
        &expected["reset_observation"],
        out,
    );

    let actions = parse_actions(case);
    let records = expected["records"].as_array().expect("records is an array");
    assert_eq!(
        actions.len(),
        records.len(),
        "{name}: one record per action"
    );
    for (index, (action, record)) in actions.iter().zip(records.iter()).enumerate() {
        let label = format!("{name}.step{index}");
        let before = env.decision_index();
        match (env.step(*action), record["status"].as_str()) {
            (Ok(transition), Some("ok")) => {
                compare_transition(&label, &transition, record, out);
            }
            (Err(error), Some("refused")) => {
                if env.decision_index() != before {
                    out.push(format!("{label}: a refused step moved the decision index"));
                }
                let _: &EnvError = &error;
            }
            (Ok(_), _) => out.push(format!(
                "{label}: native accepted a step the reference refused"
            )),
            (Err(error), _) => out.push(format!(
                "{label}: native refused ({error}) a step the reference accepted"
            )),
        }
    }

    if env.decision_index() as i64 != int(expected, "final_decision_index") {
        out.push(format!("{name}: final decision index differs"));
    }
    if env.equity_cents() != int(expected, "final_equity_cents") {
        out.push(format!("{name}: final equity differs"));
    }
    let native_ledger: Vec<Value> = env.ledger().iter().map(entry_json).collect();
    let reference = expected["expected_ledger"]
        .as_array()
        .expect("ledger is an array");
    if native_ledger.len() != reference.len() {
        out.push(format!(
            "{name}: ledger length native {} vs reference {}",
            native_ledger.len(),
            reference.len()
        ));
    }
    for (index, (got, want)) in native_ledger.iter().zip(reference.iter()).enumerate() {
        if got != want {
            out.push(format!(
                "{name}: ledger entry {index}\n  native:    {got}\n  reference: {want}"
            ));
        }
    }
}

#[test]
fn native_environment_reproduces_the_python_reference_on_every_fixture_case() {
    let document = fixture();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_environment_differential.v1")
    );
    assert_eq!(
        document["semantics_version"].as_str(),
        Some(qrl_environment::ENVIRONMENT_SEMANTICS_VERSION)
    );
    let cases = document["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty(), "the fixture holds at least one case");
    let mut divergences = Vec::new();
    for case in cases {
        run_case(case, &mut divergences);
    }
    assert!(
        divergences.is_empty(),
        "native and reference environments diverge:\n{}",
        divergences.join("\n")
    );
}
