//! Structural reads replay (NATIVE-ENVIRONMENT, D-45): `tests/fixtures/parity/native/environment/structure_reads_v1.json` (the real PO3 and
//! distribution `sl_reference` and `target_candidates`) must match `structure_reads`.

use qrl_environment::structure_reads::{
    distribution_sl_reference, po3_sl_reference, target_candidates,
};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/environment/structure_reads_v1.json");

fn level(value: &Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

fn same(got: f64, want: &Value) -> bool {
    match want {
        Value::String(text) if text == "nan" => got.is_nan(),
        other => other.as_f64().is_some_and(|value| value == got),
    }
}

#[test]
fn structural_reads_match_the_real_strategies_on_every_case() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 1600, "800 seeded rows, both directions");
    for (index, case) in cases.iter().enumerate() {
        let direction = case["direction"].as_i64().expect("direction") as i8;
        let levels = &case["levels"];
        let l = |name: &str| level(&levels[name]);
        let want = &case["expected"];
        let po3_ref = po3_sl_reference(
            direction,
            l("po3_manipulation_low"),
            l("po3_manipulation_high"),
        );
        match (&want["po3_sl_reference"], po3_ref) {
            (Value::Null, None) => {}
            (expected, Some(got)) => {
                assert!(same(got, expected), "case {index}: po3 stop reference")
            }
            (expected, None) => panic!("case {index}: po3 stop reference absent, want {expected}"),
        }
        let dist_ref =
            distribution_sl_reference(direction, l("sweep_low_level"), l("sweep_high_level"));
        match (&want["distribution_sl_reference"], dist_ref) {
            (Value::Null, None) => {}
            (expected, Some(got)) => assert!(
                same(got, expected),
                "case {index}: distribution stop reference"
            ),
            (expected, None) => {
                panic!("case {index}: distribution stop reference absent, want {expected}")
            }
        }
        let targets = target_candidates(
            direction,
            l("sweep_high_level"),
            l("sweep_low_level"),
            l("prev_day_high"),
            l("prev_day_low"),
        );
        for (name, got) in targets {
            let expected = &want["po3_targets"][name];
            assert!(same(got, expected), "case {index}: po3 target {name}");
            assert!(
                same(got, &want["distribution_targets"][name]),
                "case {index}: distribution target {name}"
            );
        }
    }
}
