//! PO3/IFVG evidence replay (NATIVE-ENVIRONMENT, D-43): every case of `tests/fixtures/parity/native/environment/po3_evidence_v1.json`, produced by
//! the real `build_entry_evidence` for `PO3IFVGStrategy`, must match `po3_evidence`.

use qrl_environment::baseline_evidence::BaselineInputs;
use qrl_environment::po3_direction::{po3_evidence, Po3Flags, Po3Mode, Po3ModeInputs};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/environment/po3_evidence_v1.json");

#[test]
fn po3_evidence_matches_the_real_build_entry_evidence_on_every_case() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(
        cases.len(),
        9000,
        "1500 seeded rows, both price-retest settings, three candidate states"
    );
    for (index, case) in cases.iter().enumerate() {
        let po3 = &case["po3_flags"];
        let p = |name: &str| po3[name].as_bool().expect("bool");
        let flags = Po3Flags {
            dist_after_ifvg: p("dist_after_ifvg"),
            dist_long: p("dist_long"),
            dist_short: p("dist_short"),
            ifvg_bull_active: p("ifvg_bull_active"),
            ifvg_bear_active: p("ifvg_bear_active"),
            ob_bull_retest: p("ob_bull_retest"),
            ob_bear_retest: p("ob_bear_retest"),
            sd_long: p("sd_long"),
            sd_short: p("sd_short"),
            fvg_retest_bull: p("fvg_retest_bull"),
            ifvg_retest_bull: p("ifvg_retest_bull"),
            fvg_retest_bear: p("fvg_retest_bear"),
            ifvg_retest_bear: p("ifvg_retest_bear"),
            fvg_bull_active: p("fvg_bull_active"),
            fvg_bear_active: p("fvg_bear_active"),
        };
        let inputs_json = &case["inputs"];
        let f = |name: &str| inputs_json[name].as_bool().expect("bool");
        let inputs = BaselineInputs {
            bull_retest: f("bull_retest"),
            bear_retest: f("bear_retest"),
            sweep_low: f("sweep_low"),
            sweep_high: f("sweep_high"),
            swing_low_event: f("swing_low_event"),
            swing_high_event: f("swing_high_event"),
            idea_long: f("idea_long"),
            idea_short: f("idea_short"),
            ideas_active_long: f("ideas_active_long"),
            ideas_active_short: f("ideas_active_short"),
        };
        let require = case["require_price_retest"].as_bool().expect("bool");
        let candidate = case["candidate"].as_i64().map(|direction| direction as i8);
        let got = po3_evidence(
            flags,
            Po3Mode::Legacy,
            Po3ModeInputs::default(),
            inputs,
            require,
            candidate,
        );
        let want = &case["expected"];
        assert_eq!(
            got.evidence_detected,
            want["evidence_detected"].as_bool().unwrap(),
            "case {index}: detected"
        );
        assert_eq!(
            got.invalidated,
            want["invalidated"].as_bool().unwrap(),
            "case {index}: invalidated"
        );
        assert_eq!(
            got.arm_condition,
            want["arm_condition"].as_bool().unwrap(),
            "case {index}: arm"
        );
        assert_eq!(
            got.retest_confirmed,
            want["retest_confirmed"].as_bool().unwrap(),
            "case {index}: retest"
        );
        assert_eq!(
            got.direction,
            want["direction"].as_i64().unwrap(),
            "case {index}: direction"
        );
    }
}
