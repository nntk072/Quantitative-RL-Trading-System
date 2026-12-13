//! Distribution strategy evidence replay (NATIVE-ENVIRONMENT, D-44): every case of
//! `tests/fixtures/parity/native/environment/distribution_evidence_v1.json` (the real `DistributionStrategy` in each entry mode) must match
//! `distribution_evidence` on the same resolved row.

use qrl_environment::baseline_evidence::BaselineInputs;
use qrl_environment::distribution::{
    distribution_evidence, DistributionConfig, DistributionMode, DistributionRow,
};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/environment/distribution_evidence_v1.json");

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

#[test]
fn distribution_evidence_matches_the_real_build_entry_evidence_on_every_case() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(
        cases.len(),
        5400,
        "600 seeded rows, three entry modes, three candidate states"
    );
    for (index, case) in cases.iter().enumerate() {
        let row_json = &case["row"];
        let n = |name: &str| number(&row_json[name]);
        let row = DistributionRow {
            po3_distribution: n("po3_distribution"),
            po3_distribution_direction: n("po3_distribution_direction"),
            htf_day_bias: n("htf_day_bias"),
            po3_distribution_after_ifvg: n("po3_distribution_after_ifvg"),
            po3_ifvg_confirmed: n("po3_ifvg_confirmed"),
            ifvg_bull_confirmed: n("ifvg_bull_confirmed"),
            ifvg_bear_confirmed: n("ifvg_bear_confirmed"),
            ifvg_retest_bull: n("ifvg_retest_bull"),
            ifvg_retest_bear: n("ifvg_retest_bear"),
            ifvg_bull_age: n("ifvg_bull_age"),
            ifvg_bear_age: n("ifvg_bear_age"),
        };
        let mode = match case["mode"].as_str().expect("mode") {
            "legacy" => DistributionMode::Legacy,
            "confirmed_first_eligible" => DistributionMode::ConfirmedFirstEligible,
            "confirmed_retest" => DistributionMode::ConfirmedRetest,
            other => panic!("unknown mode {other}"),
        };
        let config = DistributionConfig {
            mode,
            candidate_max_age_bars: 5,
        };
        let flag = |name: &str| case["inputs"][name].as_bool().expect("bool");
        let inputs = BaselineInputs {
            bull_retest: flag("bull_retest"),
            bear_retest: flag("bear_retest"),
            sweep_low: flag("sweep_low"),
            sweep_high: flag("sweep_high"),
            swing_low_event: flag("swing_low_event"),
            swing_high_event: flag("swing_high_event"),
            idea_long: flag("idea_long"),
            idea_short: flag("idea_short"),
            ideas_active_long: flag("ideas_active_long"),
            ideas_active_short: flag("ideas_active_short"),
        };
        let candidate = case["candidate"].as_i64().map(|direction| direction as i8);
        let got = distribution_evidence(&row, config, inputs, candidate);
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
