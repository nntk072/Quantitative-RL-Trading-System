//! PO3/IFVG non-legacy context direction replay (NATIVE-ENVIRONMENT, D-47): every case of `tests/fixtures/parity/native/environment/po3_modes_v1.json`
//! (the real `context_direction` in each non-legacy mode) must match `po3_context_direction`.

use qrl_environment::po3_direction::{po3_context_direction, Po3Flags, Po3Mode, Po3ModeInputs};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/environment/po3_modes_v1.json");

#[test]
fn po3_mode_context_directions_match_the_real_strategy_on_every_case() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(
        cases.len(),
        15000,
        "5000 seeded rows in each of three modes"
    );
    let mut nonzero = 0usize;
    for (index, case) in cases.iter().enumerate() {
        let mode = match case["mode"].as_str().expect("mode") {
            "confirmed_first_eligible" => Po3Mode::ConfirmedFirstEligible,
            "confirmed_retest" => Po3Mode::ConfirmedRetest,
            "preconfirmation_exploratory" => Po3Mode::PreconfirmationExploratory,
            other => panic!("unknown mode {other}"),
        };
        let inputs_json = &case["inputs"];
        let b = |name: &str| inputs_json[name].as_bool().expect("bool");
        let distribution = match &inputs_json["distribution_direction"] {
            Value::String(text) if text == "nan" => f64::NAN,
            value => value.as_f64().expect("number"),
        };
        let inputs = Po3ModeInputs {
            ifvg_confirmed: b("ifvg_confirmed"),
            distribution_direction: distribution,
            after_ifvg: b("after_ifvg"),
            ifvg_retest_bull: b("ifvg_retest_bull"),
            ifvg_retest_bear: b("ifvg_retest_bear"),
            age_ok_bull: b("age_ok_bull"),
            age_ok_bear: b("age_ok_bear"),
            fvg_retest_bull: b("fvg_retest_bull"),
            fvg_retest_bear: b("fvg_retest_bear"),
        };
        let got = po3_context_direction(mode, Po3Flags::default(), inputs, false);
        let want = case["expected_direction"].as_i64().expect("direction");
        assert_eq!(
            i64::from(got),
            want,
            "case {index}: {mode:?} context direction"
        );
        if want != 0 {
            nonzero += 1;
        }
    }
    assert!(nonzero > 1000, "non-flat directions are covered: {nonzero}");
}
