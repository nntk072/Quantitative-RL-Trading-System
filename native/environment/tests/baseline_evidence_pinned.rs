//! Baseline entry evidence replay (NATIVE-ENVIRONMENT, D-39, D-40): every case of
//! `tests/fixtures/parity/native/environment/baseline_evidence_v1.json`, produced by the real `build_entry_evidence` for the baseline strategy,
//! must match `baseline_flags`. The idea-active inputs are the caller's per-side entry-idea result.

use qrl_environment::baseline_evidence::{baseline_flags, BaselineInputs};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/environment/baseline_evidence_v1.json");

#[test]
fn baseline_evidence_matches_the_real_build_entry_evidence_on_every_case() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(
        cases.len(),
        1368,
        "768 flag combinations against three candidate states, then 600 idea-bearing samples"
    );
    let mut idea_active = 0usize;
    for (index, case) in cases.iter().enumerate() {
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
        if inputs.ideas_active_long || inputs.ideas_active_short {
            idea_active += 1;
        }
        let candidate = case["candidate"].as_i64().map(|direction| direction as i8);
        let got = baseline_flags(inputs, true, candidate);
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
    assert!(
        idea_active > 500,
        "idea-active cases are covered: {idea_active}"
    );
}

#[test]
fn native_entry_idea_context_matches_python_on_every_case() {
    use qrl_decisioning::entry_ideas::entry_idea_context;
    use qrl_decisioning::event_identity::{FeatureCell, FeatureRow};

    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    let mut active = 0usize;
    for (index, case) in cases.iter().enumerate() {
        let row: FeatureRow = case["row"]
            .as_object()
            .expect("row")
            .iter()
            .map(|(name, value)| {
                (
                    name.clone(),
                    vec![FeatureCell::Number(value.as_f64().expect("number"))],
                )
            })
            .collect();
        let long = entry_idea_context(&row, 1).expect("long idea context");
        let short = entry_idea_context(&row, -1).expect("short idea context");
        let want_long = case["inputs"]["ideas_active_long"].as_bool().expect("bool");
        let want_short = case["inputs"]["ideas_active_short"]
            .as_bool()
            .expect("bool");
        assert_eq!(
            !long.ideas.is_empty(),
            want_long,
            "case {index}: long ideas active"
        );
        assert_eq!(
            !short.ideas.is_empty(),
            want_short,
            "case {index}: short ideas active"
        );
        if want_long || want_short {
            active += 1;
        }
    }
    assert!(active > 500, "idea-active cases are covered: {active}");
}
